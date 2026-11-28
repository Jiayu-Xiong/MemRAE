"""Valid-pixel L1 and area-weighted 5-layer VGG LPIPS objective (Eq. 15)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def prepare_valid_images(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Crop padded 272-row frames to 270 rows and neutralize invalid regions with 0.5."""
    if prediction.shape != target.shape or prediction.ndim < 3 or prediction.shape[-3] != 3:
        raise ValueError("prediction and target must share shape [..., 3, H, W]")
    h, w = prediction.shape[-2:]
    expected = (*prediction.shape[:-3], 1, h, w)
    weight = torch.ones(expected, device=prediction.device, dtype=torch.float32) if mask is None else mask.detach().float()
    if tuple(weight.shape) != expected:
        raise ValueError("mask must match [..., 1, H, W]")

    valid_h = 270 if h == 272 else h
    weight = weight[..., :valid_h, :].reshape(-1, 1, valid_h, w)
    prediction = prediction[..., :valid_h, :].reshape(-1, 3, valid_h, w).float()
    target = target[..., :valid_h, :].reshape(-1, 3, valid_h, w).float()
    valid = weight > 0
    return (
        torch.where(valid, prediction, prediction.new_tensor(0.5)),
        torch.where(valid, target, target.new_tensor(0.5)),
        weight,
    )


def valid_image_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    perceptual,
    mask: torch.Tensor | None = None,
    *,
    beta: float = 1.0,
    reduction: str = "mean",
) -> dict[str, torch.Tensor]:
    """Compute valid-area weighted L1 + perceptual loss (Eq. 15)."""
    pred, truth, weight = prepare_valid_images(prediction, target, mask)
    l1_per_image = ((pred - truth).abs() * weight).sum((1, 2, 3)) / (weight.sum((1, 2, 3)) * 3).clamp_min(1.0)
    linear_layers = getattr(perceptual, "lins", getattr(perceptual, "linear", None))
    if linear_layers is None:
        raise AttributeError("Expected LPIPS module exposing `.lins` (lpips) or `.linear`")
    with torch.autocast(device_type=pred.device.type, enabled=False):
        pred_features = perceptual.net(perceptual.scaling_layer(pred * 2.0 - 1.0))
        target_features = perceptual.net(perceptual.scaling_layer(truth * 2.0 - 1.0))
        lpips_per_image = pred.new_zeros(pred.shape[0])
        for linear, left, right in zip(linear_layers, pred_features, target_features):
            left = left.float() / (torch.linalg.vector_norm(left.float(), dim=1, keepdim=True) + 1e-10)
            right = right.float() / (torch.linalg.vector_norm(right.float(), dim=1, keepdim=True) + 1e-10)
            dist = linear((left - right).square())
            resized = F.interpolate(weight, size=dist.shape[-2:], mode="area")
            lpips_per_image = lpips_per_image + (dist * resized).sum((1, 2, 3)) / resized.sum((1, 2, 3)).clamp_min(1e-8)

    total = l1_per_image + float(beta) * lpips_per_image
    if reduction == "mean":
        return {"render": total.mean(), "l1": l1_per_image.mean(), "lpips": lpips_per_image.mean()}
    if reduction == "none":
        return {"render": total, "l1": l1_per_image, "lpips": lpips_per_image}
    raise ValueError("reduction must be 'mean' or 'none'")
