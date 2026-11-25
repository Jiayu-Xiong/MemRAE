"""Patch record construction, Pluecker ray-block synthesis, and Neck encoding."""
from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F

from .config import BackboneConfig
from .records import PatchRecords


@dataclass(frozen=True)
class TokenContext:
    """Lightweight geometry/feature slice passed into checkpointed Neck updates."""

    features: torch.Tensor
    cameras: torch.Tensor
    intrinsics: torch.Tensor
    xy: torch.Tensor
    gain: torch.Tensor

    def __len__(self) -> int:
        return self.features.shape[0]


def compact_metadata(record: PatchRecords) -> TokenContext:
    return TokenContext(
        record.features.new_empty((0, record.features.shape[-1])),
        record.cameras,
        record.intrinsics,
        record.xy,
        record.gain.new_empty(0),
    )


def empty_patches(
    config: BackboneConfig,
    device: torch.device,
    dtype: torch.dtype,
    camera_dtype: torch.dtype = torch.float32,
) -> PatchRecords:
    z = lambda *s, dt=dtype: torch.empty(*s, device=device, dtype=dt)
    p = config.patch_size
    return PatchRecords(
        z(0, config.feature_dim),
        z(0, 4, 4, dt=camera_dtype),
        z(0, 3, 3, dt=camera_dtype),
        z(0, 2, dt=torch.long),
        z(0, dt=torch.long),
        z(0, dt=torch.long),
        z(0, 3, p, p, dt=torch.uint8),
        z(0, 1, p, p, dt=torch.bool),
        z(0),
        z(0, dt=torch.float32),
    )


def from_frame(
    features: torch.Tensor,
    rgb: torch.Tensor,
    c2w: torch.Tensor,
    K: torch.Tensor,
    frame_id: int,
    valid_mask: torch.Tensor | None = None,
) -> PatchRecords:
    """Convert one observed [1, 3, H, W] frame and DINO features into PatchRecords."""
    if features.ndim != 4 or features.shape[:2] != (1, 1) or rgb.shape[:2] != (1, 3):
        raise ValueError("Expected features [1, 1, N, d_e] and rgb [1, 3, H, W]")
    h, w = rgb.shape[-2:]
    n = features.shape[2]
    p = int(round((h * w / n) ** 0.5))
    if h % p or w % p or (h // p) * (w // p) != n:
        raise ValueError("DINO patch grid does not match image resolution")

    yy, xx = torch.meshgrid(
        torch.arange(h // p, device=rgb.device),
        torch.arange(w // p, device=rgb.device),
        indexing="ij",
    )
    xy = torch.stack((yy, xx), -1).reshape(n, 2)
    pixels = rgb.detach().unfold(2, p, p).unfold(3, p, p).permute(0, 2, 3, 1, 4, 5).reshape(n, 3, p, p)

    if valid_mask is None:
        valid_mask = torch.ones(1, 1, h, w, dtype=torch.bool, device=rgb.device)
        if h == 272 and w == 480:
            valid_mask[:, :, -2:] = False
    if valid_mask.shape != (1, 1, h, w):
        raise ValueError("valid_mask must have shape [1, 1, H, W]")

    valid = valid_mask.bool().unfold(2, p, p).unfold(3, p, p).permute(0, 2, 3, 1, 4, 5).reshape(n, 1, p, p)
    frame = torch.as_tensor(frame_id, device=rgb.device, dtype=torch.long).reshape(1).expand(n)
    return PatchRecords(
        features[0, 0].detach(),
        c2w.detach().expand(n, -1, -1),
        K.detach().expand(n, -1, -1),
        xy,
        frame,
        torch.arange(n, device=rgb.device),
        pixels.clamp(0, 1).mul(255).round().to(torch.uint8),
        valid,
        torch.ones(n, device=rgb.device, dtype=features.dtype),
        torch.zeros(n, device=rgb.device, dtype=torch.float32),
    )


def ray_blocks(patches: PatchRecords | TokenContext, anchor: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Compute [M, 6, p, p] anchor-relative Pluecker ray blocks for sparse patches."""
    m = len(patches)
    p = patch_size
    if anchor.ndim != 3 or anchor.shape[1:] != (4, 4):
        raise ValueError("Expected anchor [1, 4, 4] or [M, 4, 4]")
    cams = patches.cameras.float()
    intr = patches.intrinsics.float()
    if anchor.shape[0] == 1:
        relative = torch.linalg.solve(anchor[0].float(), cams)
    elif anchor.shape[0] == m:
        relative = torch.linalg.solve(anchor.float(), cams)
    else:
        raise ValueError("Anchor count must be 1 or equal to patch count")

    offsets = torch.arange(p, device=cams.device, dtype=torch.float32) + 0.5
    vv = patches.xy[:, 0, None, None] * p + offsets[None, :, None].expand(m, p, p)
    uu = patches.xy[:, 1, None, None] * p + offsets[None, None, :].expand(m, p, p)
    pix = torch.stack((uu, vv, torch.ones_like(uu)), -1)
    dirs = torch.einsum("mij,mhwj->mhwi", torch.linalg.inv(intr), pix)
    dirs = F.normalize(dirs, dim=-1, eps=1e-8)
    dirs = torch.einsum("mij,mhwj->mhwi", relative[:, :3, :3], dirs)
    origins = relative[:, :3, 3, None, None].permute(0, 2, 3, 1).expand_as(dirs)
    moment = torch.cross(origins, dirs, dim=-1)
    return torch.cat((dirs, moment), -1).permute(0, 3, 1, 2)


def encode_patches(backbone, patches: PatchRecords | TokenContext, anchor: torch.Tensor, initial: torch.Tensor) -> torch.Tensor:
    """Update working latent W_{t-1} -> W_t from a single context set (Eq. 10)."""
    return encode_patches_batch(backbone, (patches,), anchor, initial)


def encode_patches_batch(
    backbone,
    patch_sets,
    anchors: torch.Tensor,
    initial: torch.Tensor,
    *,
    checkpoint_blocks: bool | None = None,
) -> torch.Tensor:
    """Update B working latents in one batched Neck pass (Eq. 10)."""
    patch_sets = tuple(patch_sets)
    if not patch_sets or any(p is None or not len(p) for p in patch_sets):
        raise ValueError("Each batch member requires nonempty observed patches")
    b = len(patch_sets)
    if anchors.ndim != 3 or anchors.shape[0] != b:
        raise ValueError("anchors must have shape [B, 4, 4]")
    cfg, neck = backbone.config, backbone.neck
    m = len(patch_sets[0])
    if any(len(p) != m for p in patch_sets):
        raise ValueError("Batched Neck update requires equal context lengths")
    if initial.shape != (b, cfg.latent_tokens, cfg.width):
        raise ValueError("initial working latent has incorrect shape")

    patches = TokenContext(*(torch.cat([getattr(r, f) for r in patch_sets], 0) for f in ("features", "cameras", "intrinsics", "xy", "gain")))
    if bool(
        (patches.xy < 0).any()
        | (patches.xy[:, 0] >= cfg.height // cfg.patch_size).any()
        | (patches.xy[:, 1] >= cfg.width_pixels // cfg.patch_size).any()
    ):
        raise ValueError("Source patch position outside original image grid")

    rays = ray_blocks(patches, anchors.repeat_interleave(m, dim=0), cfg.patch_size)
    visible = torch.ones(len(patches), 1, cfg.patch_size, cfg.patch_size, device=rays.device, dtype=rays.dtype)
    pose = neck.pose_img_embed(torch.cat((rays, visible), 1)).reshape(b, m, cfg.width)
    appearance = neck.mv_norm(neck.project(patches.features)).reshape(b, m, cfg.width)
    gain = patches.gain.reshape(b, m, 1)
    context = pose + appearance * gain + backbone.role_embeddings[2]
    latent = initial + backbone.role_embeddings[0]
    xy = patches.xy.reshape(b, m, 2)
    zeros = torch.zeros(b, cfg.latent_tokens, 2, dtype=xy.dtype, device=xy.device)
    positions = torch.cat((zeros, xy), 1)
    result = backbone._blocks(neck.blocks, torch.cat((latent, context), 1), positions, checkpoint_blocks=checkpoint_blocks)
    return neck.latent_norm(result[:, : cfg.latent_tokens])
