<div align="center">

# MemRAE

### Short–Long Memory Cooperation for Streaming Scene Reconstruction

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

[Why MemRAE?](#why-memrae) · [Overview](#overview) · [Configurations](#model-configurations) · [Installation](#installation) · [Checkpoints](#pretrained-checkpoints) · [Quick Start](#quick-start) · [Training](#training) · [Python API](#python-api) · [Citation](#citation)

</div>

---

Official PyTorch implementation of **Short–Long Memory Cooperation for Streaming Scene Reconstruction**.

MemRAE decouples continual scene integration from persistent long-horizon storage by pairing a fixed-size, directly renderable **short-term working latent** ($W_t$) with a capacity-bounded **long-term geometric patch bank** ($\mathcal{M}_t$), enabling causal streaming 3D reconstruction with horizon-independent novel-view query latency.

## Why MemRAE?

Streaming 3D scene reconstruction has traditionally forced a sharp trade-off between two paradigms:

| Paradigm | Long-Horizon Retention | Novel-View Query Cost | Failure Mode |
| :--- | :--- | :--- | :--- |
| **Purely compressed state** (fixed recurrent latent only) | Limited — older geometry is gradually overwritten | Constant ($O(1)$) | Drift & forgetting on long trajectories and viewpoint revisits |
| **Purely query-time retrieval** (raw frame / patch bank queried per view) | High — retains past observations | Scales with history / retrieval overhead per query | Growing memory footprint & query latency as streams lengthen |
| **MemRAE (Short–Long Cooperation)** | **High** — persistent bounded bank $\mathcal{M}_t$ recalls past geometry on demand | **Constant ($O(1)$)** — novel views decode $W_t$ read-only | **New frontier: higher fidelity than compressed-only, higher query efficiency than retrieval-at-query** |

**When MemRAE is irreplaceable:** Any long-horizon online 3D setting that simultaneously demands **persistent memory across distant revisits / loop closures** and **strict, horizon-independent query latency** (e.g., interactive streaming rendering, real-time spatial exploration, or embodied perception under fixed compute and memory budgets). By absorbing recalled historical evidence into $W_t$ at block boundaries while keeping novel-view rendering strictly read-only on $W_t$, MemRAE occupies a distinct operating regime that neither purely compressed states nor query-time retrieval pipelines can match alone.

## Overview

- **Short-term working latent ($W_t \in \mathbb{R}^{1024 \times 768}$):** Fixed-budget recurrent scene representation rendered directly by the decoder at constant query latency, independent of stream length.
- **Long-term geometric patch bank ($\mathcal{M}_t$, $|\mathcal{M}_t| \le C_M$):** Stores sparse DINOv3 patch features, anchor-relative camera geometry, and source-view RGB strictly for bounded source-view utility refresh (held-out query RGB never enters the bank).
- **Causal block-boundary cooperation:** Every $\Delta_{\mathrm{adm}}$ frames, pre-update rendering residuals (augmented with geometric ray-coverage novelty on the 16-layer configuration) gate patch admission; compatibility-gated merging, isolated-viewpoint protection, and low-utility eviction enforce the memory cap. At block boundaries ($B = 16$), recalled historical patches and recent frames jointly update $W_{t-1} \rightarrow W_t$. Novel-view queries decode $W_t$ read-only without touching $\mathcal{M}_t$.
- **Optional generative decoding ($W \rightarrow \text{SD3.5 DiT}$):** Single-stream SD3.5-Medium DiT conditioned solely on frozen $W_t$ and rescaled target Plücker rays via shifted rectified flow (`FLOW_SHIFT = 1.5`).

```text
  Posed Stream (I_t, T_t, K_t)
             │
             ▼
     Frozen DINOv3 ViT-L/16
             │
             ├──► Pre-update residual + ray-coverage novelty (every Δ_adm steps)
             │            │
             │            ▼
             │    Long-Term Patch Bank M_t  (admit / merge / refresh / evict, |M_t| ≤ C_M)
             │            │
             │     recalled patches (K_rec)
             │            ▼
             └──► Recent Buffer (S_t) ──► Block-Boundary Neck (B = 16) ──► Working Latent W_t
                                                                                   │
                                                 ┌─────────────────────────────────┴─────────────────────────────────┐
                                                 ▼                                                                   ▼
                                    LatentImageDecoder (read-only)                                   WDiTDecoder (SD3.5 DiT, optional)
                                     Novel-View RGB (480 × 270)                                      Generative Novel-View Sampling
```

## Model Configurations

| Config File | Role | Neck / Decoder Depth | Latent Grid | Bank Cap ($C_M$) | Recall ($K_{\text{rec}}$) | $\Delta_{\text{adm}}$ | Coverage Novelty |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [`configs/memrae_16l.yaml`](configs/memrae_16l.yaml) | Canonical 16-layer MemRAE | 12 / 16 | $1024 \times 768$ | 16,320 | 2,040 | 8 | Enabled |
| [`configs/memrae_6l.yaml`](configs/memrae_6l.yaml) | Compact 6-layer MemRAE | 12 / 6 | $1024 \times 768$ | 16,320 | 2,040 | 1 | Disabled |
| [`configs/memrae_6l_large.yaml`](configs/memrae_6l_large.yaml) | Deep-neck 6-layer MemRAE | 36 / 6 | $1024 \times 768$ | 16,320 | 2,040 | 1 | Disabled |
| [`configs/w2dit_sd35.yaml`](configs/w2dit_sd35.yaml) | $W \rightarrow \text{SD3.5 DiT}$ decoder | SD3.5-Medium | $16 \times 34 \times 60$ | — | — | — | — |

## Installation

Requires Python $\ge 3.10$ and PyTorch $\ge 2.4$.

```bash
git clone https://github.com/Jiayu-Xiong/MemRAE.git
cd MemRAE

# Core package (streaming inference & MemRAE architecture)
pip install -e .

# Optional extras: LPIPS perceptual training loss, SD3.5 DiT decoder, and pytest
pip install -e ".[lpips,dit,dev]"
```

**External pretrained weights (not bundled in this repository):**
- **Frozen visual encoder:** Local HuggingFace-format DINOv3 ViT-L/16 directory passed via `--dinov3-weights` (the last 7 LayerNormed hidden states are summed).
- **Generative decoder (optional):** Local Stable Diffusion 3.5 Medium directory (with `transformer/` and `vae/`) passed via `--sd3-path`.

## Pretrained Checkpoints

EMA checkpoints will be linked below once mirrored:

| Checkpoint | Config | Description | Size | SHA-256 (prefix) | Download |
| :--- | :--- | :--- | ---: | :--- | :---: |
| `memrae_16l_pretrained_6k_ema.pt` | `configs/memrae_16l.yaml` | 16L MemRAE (pretrained backbone init, 6k EMA) | 780.1 MiB | `a285d6d3adc09364` | *Coming soon* |
| `memrae_16l_randneck_3k_ema.pt` | `configs/memrae_16l.yaml` | 16L MemRAE (random neck init, 3k EMA) | 780.1 MiB | `09ab5755adc00a66` | *Coming soon* |
| `memrae_16l_randneck_4k_ema.pt` | `configs/memrae_16l.yaml` | 16L MemRAE (random neck init, 4k EMA) | 780.1 MiB | `84d06e1a7bc97214` | *Coming soon* |
| `memrae_w2dit_sd35_12k_ema.pt` | `configs/w2dit_sd35.yaml` | $W \rightarrow \text{SD3.5 DiT}$ (12k EMA) | 5,616.9 MiB | `a322a5c9c502c4bb` | *Coming soon* |

> **Loading note:** MemRAE checkpoints store EMA weights under `"ema_model"` (handled automatically by `scripts/demo_streaming.py` and `scripts/train_memrae.py`). The DiT EMA checkpoint stores weights under `"state"` and should be loaded with `torch.load(..., map_location="cpu", weights_only=False)["state"]` into `WDiTDecoder`.

## Quick Start

### 1. Synthetic Smoke Test (No Weights or Data Required)

Verify the installation and streaming pipeline end-to-end on CPU or GPU:

```bash
python scripts/demo_streaming.py --synthetic
```

### 2. Streaming Inference on a Posed Sequence

Prepare a directory containing `cameras.pt` with the following tensor dictionary:

| Key | Shape | Dtype / Range | Convention |
| :--- | :--- | :--- | :--- |
| `rgb` | `[T, 3, 272, 480]` | `float32` in `[0, 1]` (or `[0, 255]`) | $T$ must be a positive multiple of `block_size` ($B = 16$) |
| `c2w` | `[T, 4, 4]` | `float32` | OpenCV camera-to-world extrinsics |
| `K` | `[T, 3, 3]` | `float32` | Pixel intrinsics for $480 \times 272$ frames |

Run streaming reconstruction and novel-view rendering:

```bash
python scripts/demo_streaming.py \
  --config configs/memrae_16l.yaml \
  --checkpoint /path/to/memrae_16l_pretrained_6k_ema.pt \
  --dinov3-weights /path/to/dinov3-vitl16 \
  --sequence-dir /path/to/posed_sequence
```

**Inference-time controls:**
- `--disable-short-state` / `--disable-long-bank`: toggle the short-term state ($a_s$) and long-term bank ($a_l$) path switches without retraining.
- `--capacity 4080`: override long-term patch bank capacity $C_M$ at inference time.
- `--admission-interval 8`: override residual admission evaluation stride $\Delta_{\mathrm{adm}}$.

## Training

### MemRAE Dual-Memory Training

`scripts/train_memrae.py` expects a `--dataset-pt` file containing a list of episode dicts, each with keys `rgb [T, 3, 272, 480]`, `c2w [T, 4, 4]`, `K [T, 3, 3]`, `query_rgb [V, 3, 272, 480]`, `query_c2w [V, 4, 4]`, `query_K [V, 3, 3]`, and optional `query_mask [V, 1, 272, 480]`.

```bash
# Synthetic training smoke test (no external weights or dataset required)
python scripts/train_memrae.py --synthetic --steps 5

# Bounded TBPTT training (default: detach recurrent state every --tbptt-blocks blocks)
python scripts/train_memrae.py \
  --config configs/memrae_16l.yaml \
  --dinov3-weights /path/to/dinov3-vitl16 \
  --dataset-pt /path/to/episodes.pt \
  --tbptt-blocks 2 \
  --steps 6000 \
  --output-dir outputs/memrae_tbptt

# Full-sequence backpropagation across all blocks (no TBPTT detaches)
python scripts/train_memrae.py \
  --config configs/memrae_16l.yaml \
  --dinov3-weights /path/to/dinov3-vitl16 \
  --dataset-pt /path/to/episodes.pt \
  --pretrained-decoder /path/to/backbone_init.pt \
  --full-sequence \
  --steps 4000 \
  --output-dir outputs/memrae_fullseq
```

### Generative $W \rightarrow \text{SD3.5 DiT}$ Training

```bash
python scripts/train_w2dit.py \
  --config configs/w2dit_sd35.yaml \
  --memrae-checkpoint /path/to/memrae_16l_pretrained_6k_ema.pt \
  --dinov3-weights /path/to/dinov3-vitl16 \
  --sd3-path /path/to/stable-diffusion-3.5-medium \
  --dataset-pt /path/to/episodes.pt \
  --steps 12000 \
  --output-dir outputs/w2dit_sd35
```

## Python API

```python
import torch
from memrae import (
    DINOv3Encoder,
    MemRAE,
    MemRAEBackbone,
    MemRAEConfig,
    StreamingBlockRunner,
)

device = torch.device("cuda")
cfg = MemRAEConfig.from_yaml("configs/memrae_16l.yaml")

encoder = DINOv3Encoder(weights="/path/to/dinov3-vitl16").to(device)
model = MemRAE(MemRAEBackbone(cfg.backbone), cfg.memory).to(device).eval()

ckpt = torch.load("/path/to/memrae_16l_pretrained_6k_ema.pt", map_location="cpu", weights_only=False)
model.load_state_dict(ckpt.get("ema_model", ckpt), strict=True)

runner = StreamingBlockRunner(model, encoder, block_size=cfg.memory.block_size)
for t in range(num_frames):
    # rgb_t: [1, 3, 272, 480], c2w_t: [1, 4, 4], K_t: [1, 3, 3]
    is_boundary = runner.ingest(rgb_t.to(device), c2w_t.to(device), K_t.to(device))
    if is_boundary:
        # Read-only novel-view rendering from W_t alone (query_c2w: [1, V, 4, 4], query_K: [1, V, 3, 3])
        novel_rgb = runner.query(query_c2w.to(device), query_K.to(device))
```

## Camera & Latent Conventions

- **Anchor-relative geometry:** `StreamingBlockRunner` anchors relative Plücker rays $[d \,\|\, o \times d]$ at the initial observation $A = T_1$ (SE(3)-invariant). For cross-dataset streams with varying trajectory scale, `causal_warmup_normalize(front_c2w, min_frames=16)` computes translation scale strictly from the initial $\le 16$-frame prefix without inspecting future or query cameras.
- **Image & metric grids:** Inputs are $480 \times 272$ ($17 \times 30 = 510$ patches of size $16 \times 16$) and cropped to $480 \times 270$ for valid-pixel L1/LPIPS loss and PSNR/SSIM/LPIPS evaluation.
- **SD3.5 latent space:** `WDiTDecoder` scales VAE latent means via `(z - 0.0609) * 1.5305` (`scale_sd3_latents`) and rescales target intrinsics from $480 \times 272$ to the $60 \times 34$ latent grid via `rescale_intrinsics`.

## Repository Layout

```text
MemRAE/
├── configs/
│   ├── memrae_16l.yaml            # Canonical 16-layer MemRAE defaults
│   ├── memrae_6l.yaml             # Compact 6-layer MemRAE defaults (12-layer neck)
│   ├── memrae_6l_large.yaml       # Deep-neck 6-layer MemRAE defaults (36-layer neck)
│   └── w2dit_sd35.yaml            # W -> SD3.5 DiT flow-matching & EMA defaults
├── memrae/
│   ├── backbone.py                # DINOv3Encoder, LatentFuseNeck, LatentImageDecoder, MemRAEBackbone
│   ├── config.py                  # BackboneConfig, MemoryConfig, MemRAEConfig, tiny_config
│   ├── dit_decoder.py             # Single-stream SD3.5 DiT conditioned on W_t + Pluecker rays
│   ├── geometry.py                # Causal warmup normalization, intrinsics rescaling & Pluecker rays
│   ├── losses.py                  # Valid-pixel L1 + area-weighted 5-layer VGG LPIPS
│   ├── memory.py                  # Dual-memory cooperation, coverage novelty, TBPTT & switches (a_s, a_l)
│   ├── metrics.py                 # 480x270 PSNR / SSIM / LPIPS evaluation helpers
│   ├── records.py                 # Sparse PatchRecords container
│   ├── streaming.py               # BlockPredictionCache, prime_block_predictions & StreamingBlockRunner
│   ├── tokens.py                  # Sparse ray-block synthesis & batched Neck context encoding
│   └── layers/                    # Pure-PyTorch 2D-RoPE ViT blocks & PatchEmbed
├── scripts/
│   ├── demo_streaming.py          # Streaming inference & path-switch CLI
│   ├── train_memrae.py            # Bounded-TBPTT / full-sequence MemRAE training CLI
│   └── train_w2dit.py             # Shifted flow-matching W -> SD3.5 DiT training CLI
├── tests/
│   └── test_memrae_contracts.py   # Geometry, causality, memory, TBPTT, full-seq & DiT contract tests
├── LICENSE                        # Apache-2.0
└── pyproject.toml
```

## Contract Tests

Run the self-contained CPU/GPU contract suite (verifies SE(3) ray invariance, causal warmup normalization, admission stride & bank capacity bounds, read-only queries, checkpoint key round-trips, TBPTT & full-sequence gradient flow, path switches, and shifted rectified flow):

```bash
pytest -v tests/test_memrae_contracts.py
```

## Acknowledgements

The ViT building blocks in `memrae/layers/` are adapted from [DINO](https://github.com/facebookresearch/dino) and [timm](https://github.com/huggingface/pytorch-image-models). The optional generative decoder builds on [Diffusers](https://github.com/huggingface/diffusers) and Stable Diffusion 3.5 Medium.

## Citation

```bibtex
@article{xiong2026memrae,
  title   = {Short--Long Memory Cooperation for Streaming Scene Reconstruction},
  author  = {Xiong, Jiayu and Zhang, Qi},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

Released under the [Apache-2.0 License](LICENSE).
