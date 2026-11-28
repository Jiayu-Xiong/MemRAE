"""Standard PSNR, SSIM, and optional LPIPS evaluation on 480x270 content crops."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def crop_pair(prediction: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if prediction.shape != target.shape or prediction.ndim != 4 or prediction.shape[1] != 3:
        raise ValueError("Expected matching [N, 3, H, W] tensors")
    valid_h = 270 if prediction.shape[2] == 272 else prediction.shape[2]
    return prediction[:, :, :valid_h, :].float(), target[:, :, :valid_h, :].float()


def compute_psnr(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    x, y = crop_pair(prediction, target)
    mse = (x.double() - y.double()).square().mean((1, 2, 3))
    return -10.0 * torch.log10(mse)


def compute_ssim(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    x, y = crop_pair(prediction, target)
    x, y = x.double(), y.double()
    axis = torch.arange(-5, 6, device=x.device, dtype=x.dtype)
    g = torch.exp(-axis.square() / (2 * 1.5**2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :]).expand(3, 1, 11, 11).contiguous()
    filt = lambda t: F.conv2d(t, kernel, groups=3)
    ux, uy = filt(x), filt(y)
    vx, vy = filt(x * x) - ux * ux, filt(y * y) - uy * uy
    cov = filt(x * y) - ux * uy
    vals = ((2 * ux * uy + 0.01**2) * (2 * cov + 0.03**2)) / ((ux * ux + uy * uy + 0.01**2) * (vx + vy + 0.03**2))
    return vals.mean((1, 2, 3))


@torch.no_grad()
def compute_metrics(prediction: torch.Tensor, target: torch.Tensor, perceptual=None) -> dict[str, float]:
    psnr = float(compute_psnr(prediction, target).mean().item())
    ssim = float(compute_ssim(prediction, target).mean().item())
    out = {"psnr": psnr, "ssim": ssim}
    if perceptual is not None:
        x, y = crop_pair(prediction, target)
        with torch.autocast(device_type=x.device.type, enabled=False):
            lpips = float(perceptual(x * 2.0 - 1.0, y * 2.0 - 1.0).mean().item())
        out["lpips"] = lpips
    return out
