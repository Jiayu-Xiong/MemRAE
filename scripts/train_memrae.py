"""Block-recurrent training script for MemRAE with bounded TBPTT and masked L1+LPIPS (Eqs. 5-15)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memrae import (
    DINOv3Encoder,
    MemRAE,
    MemRAEBackbone,
    MemRAEConfig,
    prepare_valid_images,
    prime_block_predictions,
    BlockPredictionCache,
    tiny_config,
    valid_image_loss,
)


def load_pretrained_backbone(backbone: MemRAEBackbone, ckpt_path: str | Path) -> None:
    """Load backbone/decoder weights from either a standalone backbone or a full MemRAE checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_sd = ckpt.get("ema_model", ckpt.get("ema_state", ckpt.get("model", ckpt)))
    if not isinstance(raw_sd, dict):
        raise ValueError(f"Expected state_dict mapping in {ckpt_path}, got {type(raw_sd)}")

    cleaned = {k.removeprefix("module."): v for k, v in raw_sd.items()}
    if any(k.startswith("backbone.") for k in cleaned):
        backbone_sd = {k.removeprefix("backbone."): v for k, v in cleaned.items() if k.startswith("backbone.")}
    else:
        backbone_sd = cleaned

    target_keys = set(backbone.state_dict().keys())
    matched = target_keys & set(backbone_sd.keys())
    if not any(k.startswith("decoder.") for k in matched):
        raise RuntimeError(f"Checkpoint {ckpt_path} contains no matching decoder.* weights")
    unexpected = sorted(set(backbone_sd.keys()) - target_keys)
    if unexpected:
        raise RuntimeError(f"Unexpected backbone keys in {ckpt_path}: {unexpected[:5]}")
    res = backbone.load_state_dict(backbone_sd, strict=False)
    missing_decoder = [k for k in res.missing_keys if k.startswith("decoder.")]
    if missing_decoder:
        raise RuntimeError(f"Incomplete decoder weights in {ckpt_path}; missing: {missing_decoder[:5]}")


def build_perceptual_loss(device: torch.device, disable_lpips: bool = False):
    if disable_lpips:
        return None
    import lpips

    perc = lpips.LPIPS(net="vgg", verbose=False).to(device)
    perc.eval().requires_grad_(False)
    return perc


def masked_l1_only(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    pred, truth, weight = prepare_valid_images(prediction, target, mask)
    l1_per_image = ((pred - truth).abs() * weight).sum((1, 2, 3)) / (weight.sum((1, 2, 3)) * 3).clamp_min(1.0)
    return l1_per_image.mean()


def train_episode_tbptt(
    model: MemRAE,
    encoder: DINOv3Encoder,
    optimizer: torch.optim.Optimizer,
    perceptual,
    episodes: list[dict[str, torch.Tensor]],
    *,
    block_size: int,
    tbptt_blocks: int = 2,
    full_sequence: bool = False,
    beta_perc: float = 1.0,
) -> dict[str, float]:
    """Run block-recurrent training with bounded TBPTT or full-sequence gradients (no detach)."""
    device = next(model.parameters()).device
    b = len(episodes)
    t_len = episodes[0]["rgb"].shape[0]
    if t_len % block_size != 0:
        raise ValueError("Episode length must be a multiple of block_size")
    if not full_sequence and tbptt_blocks < 1:
        raise ValueError("tbptt_blocks must be >= 1 unless full_sequence=True")

    obs_feats = []
    with torch.no_grad():
        for ep in episodes:
            obs_feats.append(encoder(ep["rgb"].to(device)[:, None]).squeeze(1))

    states = [model.initial_state(1, device, episodes[i]["rgb"].dtype, episodes[i]["c2w"][0:1].to(device)) for i in range(b)]
    provider = BlockPredictionCache(model.backbone.decode)
    n_blocks = t_len // block_size
    window_losses: list[torch.Tensor] = []
    scalar_losses: list[float] = []

    optimizer.zero_grad(set_to_none=True)
    for blk in range(n_blocks):
        if not full_sequence and blk > 0 and blk % tbptt_blocks == 0:
            states = [model.detach_for_tbptt(s) for s in states]

        start = blk * block_size
        block_poses = torch.stack([episodes[i]["c2w"][start : start + block_size].to(device) for i in range(b)], 0)
        block_Ks = torch.stack([episodes[i]["K"][start : start + block_size].to(device) for i in range(b)], 0)
        prime_block_predictions(
            provider,
            states,
            block_poses,
            block_Ks,
            admission_interval=model.options.admission_interval,
        )

        for offset in range(block_size):
            t = start + offset
            feats_t = torch.stack([obs_feats[i][t : t + 1] for i in range(b)], 0)
            rgb_t = torch.cat([episodes[i]["rgb"][t : t + 1].to(device) for i in range(b)], 0)
            c2w_t = torch.cat([episodes[i]["c2w"][t : t + 1].to(device) for i in range(b)], 0)
            K_t = torch.cat([episodes[i]["K"][t : t + 1].to(device) for i in range(b)], 0)
            is_boundary = offset == block_size - 1
            states, _ = model.observe_batch(
                feats_t,
                rgb_t,
                c2w_t,
                K_t,
                states,
                update_neck=is_boundary,
                decoder_provider=provider,
            )

        if full_sequence and blk < n_blocks - 1:
            continue

        for i in range(b):
            q_c2w = episodes[i]["query_c2w"].to(device)
            q_K = episodes[i]["query_K"].to(device)
            q_rgb = episodes[i]["query_rgb"].to(device)
            q_mask = episodes[i].get("query_mask")
            if q_mask is not None:
                q_mask = q_mask.to(device)
            pred = model.query(states[i], q_c2w[None], q_K[None])[0]
            if perceptual is not None:
                loss_dict = valid_image_loss(pred, q_rgb, perceptual, q_mask, beta=beta_perc)
                window_losses.append(loss_dict["render"])
            else:
                window_losses.append(masked_l1_only(pred, q_rgb, q_mask))

        is_window_end = full_sequence or ((blk + 1) % tbptt_blocks == 0) or (blk == n_blocks - 1)
        if is_window_end:
            win_loss = torch.stack(window_losses).mean()
            scale = 1.0 if full_sequence else (len(window_losses) / float(n_blocks * b))
            (win_loss * scale).backward()
            scalar_losses.append(float(win_loss.detach().item()))
            window_losses.clear()

    provider.reset()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return {
        "loss": float(sum(scalar_losses) / max(1, len(scalar_losses))),
        "bank_patches": float(len(states[0].bank)),
    }


def make_synthetic_episode(cfg: MemRAEConfig, steps: int = 8) -> dict[str, torch.Tensor]:
    h, w = cfg.backbone.height, cfg.backbone.width_pixels
    c2w = torch.eye(4).unsqueeze(0).repeat(steps, 1, 1)
    c2w[:, 0, 3] = torch.linspace(0.0, 0.3, steps)
    K = torch.tensor([[w, 0.0, w / 2.0], [0.0, w, h / 2.0], [0.0, 0.0, 1.0]]).unsqueeze(0).repeat(steps, 1, 1)
    return {
        "rgb": torch.rand(steps, 3, h, w),
        "c2w": c2w,
        "K": K,
        "query_rgb": torch.rand(2, 3, h, w),
        "query_c2w": c2w[:2],
        "query_K": K[:2],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="MemRAE block-recurrent training")
    p.add_argument("--config", type=str, default="configs/memrae_16l.yaml")
    p.add_argument("--dinov3-weights", type=str, default=None)
    p.add_argument("--dataset-pt", type=str, default=None, help="Path to posed training episodes (.pt)")
    p.add_argument("--pretrained-decoder", type=str, default=None, help="Optional pretrained backbone/decoder checkpoint")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--tbptt-blocks", type=int, default=2)
    p.add_argument("--full-sequence", action="store_true", help="Propagate gradients across all blocks without TBPTT detaches")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--no-lpips", action="store_true", help="Disable VGG LPIPS (automatically disabled in --synthetic mode)")
    p.add_argument("--output-dir", type=str, default="outputs/memrae")
    p.add_argument("--synthetic", action="store_true", help="Run synthetic training smoke test")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    if args.synthetic:
        cfg = tiny_config()
        encoder = DINOv3Encoder(
            weights=None,
            hidden_size=cfg.backbone.feature_dim,
            num_hidden_layers=cfg.backbone.dinov3_layers,
            num_attention_heads=cfg.backbone.dinov3_heads,
            last_layers=cfg.backbone.dinov3_last_layers,
            patch_size=cfg.backbone.patch_size,
        ).to(device)
        perceptual = None
        episodes_pool = None
    else:
        if args.dataset_pt is None:
            raise ValueError("Provide --dataset-pt for training or pass --synthetic for a smoke test")
        cfg = MemRAEConfig.from_yaml(args.config)
        encoder = DINOv3Encoder(weights=args.dinov3_weights, last_layers=cfg.backbone.dinov3_last_layers).to(device)
        perceptual = build_perceptual_loss(device, disable_lpips=args.no_lpips)
        episodes_pool = torch.load(args.dataset_pt, map_location="cpu", weights_only=True)

    backbone = MemRAEBackbone(cfg.backbone).to(device)
    if args.pretrained_decoder is not None:
        load_pretrained_backbone(backbone, args.pretrained_decoder)
    model = MemRAE(backbone, cfg.memory).to(device)
    model.train()
    opt = torch.optim.AdamW([p_ for p_ in model.parameters() if p_.requires_grad], lr=args.lr)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.steps + 1):
        if episodes_pool is None:
            episodes = [make_synthetic_episode(cfg, steps=cfg.memory.block_size * 3)]
        else:
            episodes = [episodes_pool[(step - 1) % len(episodes_pool)]]
        stats = train_episode_tbptt(
            model,
            encoder,
            opt,
            perceptual,
            episodes,
            block_size=cfg.memory.block_size,
            tbptt_blocks=args.tbptt_blocks,
            full_sequence=args.full_sequence,
        )
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(json.dumps({"step": step, **stats}))

    torch.save({"model": model.state_dict(), "config": cfg.to_dict()}, out_dir / "memrae_final.pt")


if __name__ == "__main__":
    main()
