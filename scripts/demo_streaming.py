"""Streaming inference CLI demo for MemRAE (supports --synthetic smoke mode)."""
from __future__ import annotations

import argparse
from dataclasses import replace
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
    StreamingBlockRunner,
    tiny_config,
)


def load_sequence_dir(sequence_dir: Path, height: int, width: int):
    """Load posed frames from a directory containing cameras.pt/json and RGB tensors/images."""
    cam_pt = sequence_dir / "cameras.pt"
    if not cam_pt.is_file():
        raise FileNotFoundError(f"Expected {cam_pt} with keys 'rgb', 'c2w', 'K'")
    blob = torch.load(cam_pt, map_location="cpu", weights_only=True)
    rgb = blob["rgb"].float()
    if rgb.max() > 1.0:
        rgb = rgb / 255.0
    c2w = blob["c2w"].float()
    K = blob["K"].float()
    if rgb.shape[-2:] != (height, width):
        raise ValueError(f"Expected frame resolution {(height, width)}, got {tuple(rgb.shape[-2:])}")
    return rgb, c2w, K


def run_demo(args: argparse.Namespace) -> None:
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
    else:
        cfg = MemRAEConfig.from_yaml(args.config)
        encoder = DINOv3Encoder(
            weights=args.dinov3_weights,
            attention_backend=cfg.backbone.attention_backend,
            last_layers=cfg.backbone.dinov3_last_layers,
        ).to(device)

    if args.capacity is not None:
        cfg = MemRAEConfig(backbone=cfg.backbone, memory=replace(cfg.memory, capacity=int(args.capacity)))
    if args.admission_interval is not None:
        cfg = MemRAEConfig(backbone=cfg.backbone, memory=replace(cfg.memory, admission_interval=int(args.admission_interval)))

    backbone = MemRAEBackbone(cfg.backbone).to(device)
    model = MemRAE(backbone, cfg.memory).to(device)
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state = ckpt.get("ema_model", ckpt.get("ema_state", ckpt.get("model", ckpt)))
        model.load_state_dict(state, strict=True)

    runner = StreamingBlockRunner(
        model,
        encoder,
        block_size=cfg.memory.block_size,
        use_short_state=not args.disable_short_state,
        use_long_bank=not args.disable_long_bank,
    )

    if args.synthetic:
        t_steps = cfg.memory.block_size * 2
        rgb = torch.rand(t_steps, 3, cfg.backbone.height, cfg.backbone.width_pixels)
        c2w = torch.eye(4).unsqueeze(0).repeat(t_steps, 1, 1)
        c2w[:, 0, 3] = torch.linspace(0.0, 0.5, t_steps)
        K = torch.tensor([[cfg.backbone.width_pixels, 0.0, cfg.backbone.width_pixels / 2.0],
                          [0.0, cfg.backbone.width_pixels, cfg.backbone.height / 2.0],
                          [0.0, 0.0, 1.0]]).unsqueeze(0).repeat(t_steps, 1, 1)
    else:
        rgb, c2w, K = load_sequence_dir(Path(args.sequence_dir), cfg.backbone.height, cfg.backbone.width_pixels)

    if len(rgb) < runner.block_size or len(rgb) % runner.block_size != 0:
        raise ValueError(
            f"Sequence length ({len(rgb)}) must be a positive multiple of block_size ({runner.block_size})"
        )

    rendered = None
    for t in range(len(rgb)):
        is_boundary = runner.ingest(rgb[t : t + 1], c2w[t : t + 1], K[t : t + 1])
        if is_boundary:
            rendered = runner.query(c2w[0:1, None], K[0:1, None])

    summary = {
        "frames_ingested": int(runner.state.step),
        "bank_patches": int(len(runner.state.bank)),
        "capacity": int(cfg.memory.capacity),
        "working_latent_shape": list(runner.state.w.shape),
        "rendered_shape": list(rendered.shape) if rendered is not None else None,
        "use_short_state": not args.disable_short_state,
        "use_long_bank": not args.disable_long_bank,
    }
    print(json.dumps(summary, indent=2))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MemRAE streaming inference demo")
    p.add_argument("--config", type=str, default="configs/memrae_16l.yaml")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--dinov3-weights", type=str, default=None)
    p.add_argument("--sequence-dir", type=str, default=None)
    p.add_argument("--capacity", type=int, default=None)
    p.add_argument("--admission-interval", type=int, default=None)
    p.add_argument("--disable-short-state", action="store_true")
    p.add_argument("--disable-long-bank", action="store_true")
    p.add_argument("--synthetic", action="store_true", help="Run a self-contained synthetic smoke test")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


if __name__ == "__main__":
    run_demo(parse_args())
