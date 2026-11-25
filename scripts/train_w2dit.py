"""Flow-matching training script for W -> SD3.5 DiT generative decoding with EMA and cached W_t."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memrae import (
    DINOv3Encoder,
    MemRAE,
    MemRAEBackbone,
    MemRAEConfig,
    StreamingBlockRunner,
    WDiTDecoder,
    ray_maps,
    rescale_intrinsics,
    scale_sd3_latents,
)


class ModelEMA:
    """Exponential moving average over trainable DiT weights."""

    def __init__(self, module: torch.nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.state = {k: v.detach().float().cpu().clone() for k, v in module.state_dict().items()}

    @torch.no_grad()
    def update(self, module: torch.nn.Module) -> None:
        for k, v in module.state_dict().items():
            cur = v.detach().float().cpu()
            if v.is_floating_point():
                self.state[k].mul_(self.decay).add_(cur, alpha=1.0 - self.decay)
            else:
                self.state[k].copy_(cur)


@torch.no_grad()
def prepare_episode_cache(
    episodes: list[dict[str, torch.Tensor]],
    runner: StreamingBlockRunner,
    fe_cfg: MemRAEConfig,
    vae,
    device: torch.device,
) -> list[dict[str, torch.Tensor]]:
    """Precompute frozen W_t, scaled SD3.5 target latents, and rescaled 34x60 Pluecker rays once per episode."""
    src_hw = (fe_cfg.backbone.height, fe_cfg.backbone.width_pixels)
    cached = []
    for ep in episodes:
        n_obs = int(len(ep["rgb"]))
        if n_obs < runner.block_size or n_obs % runner.block_size != 0:
            raise ValueError(
                f"Episode length ({n_obs}) must be a positive multiple of block_size ({runner.block_size})"
            )
        runner.reset()
        for t in range(n_obs):
            runner.ingest(ep["rgb"][t : t + 1], ep["c2w"][t : t + 1], ep["K"][t : t + 1])
        if not runner.ready:
            raise RuntimeError("StreamingBlockRunner did not complete a block update at episode end")
        w = runner.state.w.detach().cpu()
        anchor = runner.state.anchor.detach().cpu()

        if "target_latent_scaled" in ep:
            target_z = ep["target_latent_scaled"].float()
        elif "query_rgb" in ep and vae is not None:
            q_rgb = ep["query_rgb"].to(device).float() * 2.0 - 1.0
            raw_z = vae.encode(q_rgb).latent_dist.mean
            target_z = scale_sd3_latents(raw_z).detach().float().cpu()
        else:
            raise ValueError("Episode must provide either 'target_latent_scaled' or 'query_rgb' (with SD3.5 VAE)")

        dst_hw = (target_z.shape[-2], target_z.shape[-1])
        K_lat = rescale_intrinsics(ep["target_K"].float(), src_hw=src_hw, dst_hw=dst_hw)
        rays = ray_maps(
            ep["target_c2w"][None].float(),
            K_lat[None].float(),
            anchor.float(),
            dst_hw[0],
            dst_hw[1],
        )[0].permute(0, 3, 1, 2).contiguous()

        cached.append({"w": w, "target_z": target_z, "target_rays": rays})
    return cached


def main() -> None:
    p = argparse.ArgumentParser(description="Train single-stream SD3.5 DiT conditioned on frozen W_t")
    p.add_argument("--config", type=str, default="configs/w2dit_sd35.yaml")
    p.add_argument("--memrae-checkpoint", type=str, required=True)
    p.add_argument("--dinov3-weights", type=str, required=True)
    p.add_argument("--sd3-path", type=str, required=True)
    p.add_argument("--dataset-pt", type=str, required=True, help="Path to posed episodes (.pt)")
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--output-dir", type=str, default="outputs/w2dit_sd35")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    train_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    fe_cfg = MemRAEConfig.from_yaml(train_cfg["frontend_config"])
    device = torch.device(args.device)

    encoder = DINOv3Encoder(weights=args.dinov3_weights, last_layers=fe_cfg.backbone.dinov3_last_layers).to(device)
    backbone = MemRAEBackbone(fe_cfg.backbone).to(device)
    frontend = MemRAE(backbone, fe_cfg.memory).to(device)
    ckpt = torch.load(args.memrae_checkpoint, map_location="cpu", weights_only=False)
    frontend.load_state_dict(ckpt.get("ema_model", ckpt.get("model", ckpt)), strict=True)
    frontend.eval().requires_grad_(False)
    runner = StreamingBlockRunner(frontend, encoder, block_size=fe_cfg.memory.block_size)

    raw_episodes = torch.load(args.dataset_pt, map_location="cpu", weights_only=True)
    vae = None
    if any("target_latent_scaled" not in ep for ep in raw_episodes):
        from diffusers import AutoencoderKL

        vae = AutoencoderKL.from_pretrained(args.sd3_path, subfolder="vae", torch_dtype=torch.float32, local_files_only=True).to(device)
        vae.eval().requires_grad_(False)

    cached_episodes = prepare_episode_cache(raw_episodes, runner, fe_cfg, vae, device)
    del vae, runner, frontend, backbone, encoder

    dit = WDiTDecoder(
        sd3_path=args.sd3_path,
        grad_checkpoint=bool(train_cfg.get("grad_checkpoint", True)),
        w_dim=fe_cfg.backbone.width,
    ).to(device)
    opt_cfg = train_cfg["optimizer"]
    ema = ModelEMA(dit, decay=float(opt_cfg.get("ema_decay", 0.999)))
    groups = [
        {"params": [v for n, v in dit.named_parameters() if v.requires_grad and n.startswith("transformer.")], "lr": float(opt_cfg["transformer_lr"])},
        {"params": [v for n, v in dit.named_parameters() if v.requires_grad and not n.startswith("transformer.")], "lr": float(opt_cfg["adapter_lr"])},
    ]
    opt = torch.optim.AdamW(groups, betas=tuple(opt_cfg["betas"]), weight_decay=float(opt_cfg["weight_decay"]))
    warmup = int(opt_cfg["warmup_steps"])

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for step in range(1, args.steps + 1):
        ep = cached_episodes[(step - 1) % len(cached_episodes)]
        w = ep["w"].to(device)
        target_z = ep["target_z"].to(device)
        target_rays = ep["target_rays"].to(device)

        scale = min(1.0, step / max(1, warmup))
        for g, base_lr in zip(opt.param_groups, (float(opt_cfg["transformer_lr"]), float(opt_cfg["adapter_lr"]))):
            g["lr"] = base_lr * scale

        opt.zero_grad(set_to_none=True)
        loss, metrics = dit.flow_matching_loss(target_z, target_rays, w)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dit.parameters(), 1.0)
        opt.step()
        ema.update(dit)
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(json.dumps({"step": step, **metrics}))

    torch.save({"model": dit.state_dict(), "ema_model": ema.state, "step": args.steps}, out_dir / "w2dit_final.pt")


if __name__ == "__main__":
    main()
