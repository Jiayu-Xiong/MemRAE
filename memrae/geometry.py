"""Causal anchor-relative camera transforms, intrinsics rescaling, and Pluecker rays."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def causal_warmup_normalize(
    front_c2w: torch.Tensor,
    min_frames: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, float, int]:
    """Causally normalize trajectory poses using only the initial warmup prefix (<= min_frames).

    Query poses are never inspected when computing anchor or translation scale.
    Returns ``(normalized_front_c2w, anchor_c2w, scale, warmup_frames)``.
    """
    if front_c2w.ndim != 3 or front_c2w.shape[1:] != (4, 4) or not torch.isfinite(front_c2w).all():
        raise ValueError(f"Expected finite front_c2w [T, 4, 4], got {tuple(front_c2w.shape)}")
    front = front_c2w.float()
    anchor = front[0].clone()
    relative = torch.linalg.solve(anchor, front)
    dist = torch.linalg.vector_norm(front[:, :3, 3] - front[0, :3, 3], dim=-1)
    moving = (dist > 1e-8).nonzero().flatten()
    if not len(moving):
        raise ValueError("Trajectory has zero camera translation")
    warmup = max(8, int(moving[0].item()) + 1)
    if warmup > min_frames or warmup > len(front):
        raise ValueError(f"Causal warmup ({warmup}) exceeds min_frames ({min_frames}) or clip length ({len(front)})")
    scale = float(dist[:warmup].amax().item())
    if not (scale > 0.0):
        raise ValueError("Non-positive camera translation scale")
    relative[:, :3, 3] /= scale
    return relative.to(front_c2w.dtype), anchor.to(front_c2w.dtype), scale, warmup


def apply_canonical(poses: torch.Tensor, anchor: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Transform arbitrary poses [..., 4, 4] into the causal ``(anchor, scale)`` frame."""
    if scale <= 0.0:
        raise ValueError("scale must be positive")
    rel = torch.linalg.solve(anchor.float(), poses.float())
    rel[..., :3, 3] /= float(scale)
    return rel.to(poses.dtype)


def rescale_intrinsics(
    K: torch.Tensor,
    src_hw: tuple[int, int] = (272, 480),
    dst_hw: tuple[int, int] = (34, 60),
) -> torch.Tensor:
    """Rescale pixel intrinsics [..., 3, 3] from ``src_hw`` to ``dst_hw`` (e.g. DiT 34x60 grid)."""
    src_h, src_w = src_hw
    dst_h, dst_w = dst_hw
    out = K.float().clone()
    out[..., 0, :] *= float(dst_w) / float(src_w)
    out[..., 1, :] *= float(dst_h) / float(src_h)
    return out.to(K.dtype)


def relative_cameras(anchor: torch.Tensor, c2w: torch.Tensor) -> torch.Tensor:
    """Return anchor^{-1} @ c2w for anchor [B, 4, 4] and cameras [B, V, 4, 4]."""
    return torch.linalg.solve(anchor[:, None].float(), c2w.float())


def ray_maps(
    c2w: torch.Tensor,
    K: torch.Tensor,
    anchor: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    """Compute [B, V, H, W, 6] Pluecker rays [d || o x d] in the anchor frame (Eq. 3)."""
    with torch.autocast(device_type=c2w.device.type, enabled=False):
        relative = relative_cameras(anchor, c2w)
        K_f = K.float()
        u = torch.arange(width, device=K.device, dtype=K_f.dtype) + 0.5
        v = torch.arange(height, device=K.device, dtype=K_f.dtype) + 0.5
        uu, vv = torch.meshgrid(u, v, indexing="xy")
        pixels = torch.stack((uu, vv, torch.ones_like(uu)), -1).reshape(height, width, 3)
        camera_dirs = torch.einsum("bvij,hwj->bvhwi", torch.linalg.inv(K_f), pixels)
        camera_dirs = F.normalize(camera_dirs, dim=-1, eps=1e-8)
        directions = torch.einsum("bvij,bvhwj->bvhwi", relative[..., :3, :3], camera_dirs)
        origins = relative[..., :3, 3][:, :, None, None, :].expand_as(directions)
        return torch.cat((directions, torch.cross(origins, directions, dim=-1)), -1)
