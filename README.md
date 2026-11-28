# MemRAE

Official open-source implementation of **"Short–Long Memory Cooperation for Streaming Scene Reconstruction"**.

- **Repository:** <https://github.com/Jiayu-Xiong/MemRAE>

## Overview

MemRAE separates continual scene integration from persistent historical storage through cooperating short- and long-term 3D scene memory:

- **Short-term working latent ($W_t \in \mathbb{R}^{1024 \times 768}$):** Directly renderable by the decoder at horizon-independent query latency.
- **Long-term geometric patch bank ($\mathcal{M}_t$, $|\mathcal{M}_t| \le C_M$):** Retains DINOv3 patch features, source camera geometry, and source RGB strictly for bounded source-view utility refresh.
- **Causal cooperation:** Pre-update rendering residuals evaluated every $\Delta_{\mathrm{adm}}$ observations (`admission_interval = 8` on the 16-layer model, augmented with geometric ray-coverage novelty) guide patch admission; compatibility-gated merging, isolated-viewpoint guards, and utility eviction enforce capacity; recalled historical patches join recent frames at block boundaries ($B=16$) to update $W_t$. Novel-view queries decode $W_t$ alone without accessing or mutating $\mathcal{M}_t$.
- **Generative decoding ($W \rightarrow \text{SD3.5 DiT}$):** Single-stream SD3.5-Medium DiT conditioned on frozen $W_t$ and rescaled target Plücker rays via shifted rectified flow (`FLOW_SHIFT = 1.5`).

## Repository Layout

```text
MemRAE/
├── configs/
│   ├── memrae_16l.yaml          # Canonical 16-layer 3DRAE-aligned defaults (admission_interval=8, coverage novelty)
│   ├── memrae_6l.yaml           # Unified 6-layer benchmark defaults (12-layer neck)
│   ├── memrae_6l_large.yaml     # Unified 6-layer large-neck variant (36-layer neck)
│   └── w2dit_sd35.yaml          # W -> SD3.5 DiT flow-matching & EMA defaults
├── memrae/
│   ├── backbone.py              # DINOv3Encoder, LatentFuseNeck, LatentImageDecoder, MemRAEBackbone
│   ├── config.py                # BackboneConfig, MemoryConfig, MemRAEConfig, tiny_config
│   ├── dit_decoder.py           # Single-stream SD3.5 DiT conditioned on W_t + Pluecker rays
│   ├── geometry.py              # Causal warmup camera normalization, intrinsics rescaling & Pluecker rays
│   ├── losses.py                # Valid-pixel L1 + area-weighted 5-layer VGG LPIPS
│   ├── memory.py                # MemRAE dual-memory module, coverage novelty, TBPTT detach & switches (a_s, a_l)
│   ├── metrics.py               # Standard 480x270 PSNR / SSIM / LPIPS evaluation
│   ├── records.py               # Sparse PatchRecords container
│   ├── streaming.py             # BlockPredictionCache, prime_block_predictions & StreamingBlockRunner
│   ├── tokens.py                # Ray-block synthesis & batched Neck context encoding
│   └── layers/                  # Pure-PyTorch 2D-RoPE ViT blocks & PatchEmbed
├── scripts/
│   ├── demo_streaming.py        # Streaming inference & path-switch CLI demo
│   ├── train_memrae.py          # Bounded-TBPTT MemRAE training entry point
│   └── train_w2dit.py           # Shifted flow-matching W -> SD3.5 DiT training with EMA & cached W_t
├── tests/
│   └── test_memrae_contracts.py # Contract tests (SE(3) invariance, causal warmup, admission interval, checkpoints, TBPTT, DiT)
├── LICENSE                      # Apache-2.0
└── pyproject.toml
```

## Camera & Latent Conventions

- **Posed streams (`[T, 4, 4]` OpenCV camera-to-world):** `StreamingBlockRunner` anchors relative Plücker rays directly at the initial camera $A = T_1$ (`Eq. 3`). For multi-dataset evaluation where trajectory translation scale varies, `causal_warmup_normalize(front_c2w, min_frames=16)` normalizes translations using only the initial $\le 16$-frame causal prefix—never inspecting future or query poses.
- **Image & latent grids:** Input frames use $480 \times 272$ ($17 \times 30 = 510$ patches of size $16 \times 16$), cropped to $480 \times 270$ for valid-pixel loss and metric scoring. For `WDiTDecoder`, SD3.5 VAE latent means are scaled via `(z - 0.0609) * 1.5305` (`scale_sd3_latents`) and target intrinsics are rescaled from $480 \times 272$ to the $60 \times 34$ latent grid via `rescale_intrinsics`.

## Installation

```bash
pip install -e .
# Optional dependencies for LPIPS training loss, SD3.5 DiT decoding, and tests:
pip install -e ".[lpips,dit,dev]"
```

## Quick Start

Run a self-contained synthetic streaming smoke test (no external weights or dataset required):

```bash
python scripts/demo_streaming.py --synthetic
```

Run streaming inference with a trained checkpoint and local DINOv3 weights:

```bash
python scripts/demo_streaming.py \
  --config configs/memrae_16l.yaml \
  --checkpoint /path/to/memrae_16l.pt \
  --dinov3-weights /path/to/dinov3-vitl16 \
  --sequence-dir /path/to/posed_frames
```

Inference-time path switches (`a_s`, `a_l`) can be toggled via `--disable-short-state` and `--disable-long-bank`, and bank capacity or admission interval can be overridden via `--capacity 4080` or `--admission-interval 8`.

## Training

Run block-recurrent training with bounded TBPTT (default) or full-sequence backpropagation (`--full-sequence`, no detach across blocks):

```bash
python scripts/train_memrae.py \
  --config configs/memrae_16l.yaml \
  --dinov3-weights /path/to/dinov3-vitl16 \
  --dataset-pt /path/to/episodes.pt \
  --full-sequence
```

## Contract Tests

```bash
pytest tests/test_memrae_contracts.py
```

## Citation

```bibtex
@article{xiong2026memrae,
  title   = {Short--Long Memory Cooperation for Streaming Scene Reconstruction},
  author  = {Xiong, Jiayu and Zhang, Qi},
  journal = {arXiv preprint},
  year    = {2026}
}
```
