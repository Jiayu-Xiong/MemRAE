"""Single-stream SD3.5-Medium generative decoder conditioned on working latent W_t."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

LATENT_SHAPE = (16, 34, 60)
RAY_CHANNELS = 6
VIEW_TOKENS = 510
FLOW_SHIFT = 1.5
SD3_VAE_SHIFT = 0.0609
SD3_VAE_SCALE = 1.5305


def scale_sd3_latents(raw_vae_latents: torch.Tensor) -> torch.Tensor:
    """Convert raw SD3.5 VAE latent means to the scaled flow-matching space."""
    return (raw_vae_latents - SD3_VAE_SHIFT) * SD3_VAE_SCALE


def unscale_sd3_latents(scaled_latents: torch.Tensor) -> torch.Tensor:
    """Convert sampled flow-matching latents back to SD3.5 VAE decode space."""
    return scaled_latents / SD3_VAE_SCALE + SD3_VAE_SHIFT


class WDiTDecoder(nn.Module):
    """SD3.5-Medium DiT conditioned solely on frozen working latent W_t and target Pluecker rays."""

    def __init__(
        self,
        sd3_path: str | None = None,
        *,
        transformer: nn.Module | None = None,
        grad_checkpoint: bool = True,
        w_dim: int = 768,
    ) -> None:
        super().__init__()
        if transformer is None:
            if sd3_path is None:
                raise ValueError("Provide either sd3_path (local SD3.5 directory) or a transformer instance")
            from diffusers import SD3Transformer2DModel

            transformer = SD3Transformer2DModel.from_pretrained(
                str(sd3_path), subfolder="transformer", torch_dtype=torch.float32, local_files_only=True
            )
        self.transformer = transformer
        cfg = self.transformer.config
        self.inner = int(getattr(cfg, "num_attention_heads", 24)) * int(getattr(cfg, "attention_head_dim", 64))
        self.grad_checkpoint = bool(grad_checkpoint)
        self.w_dim = int(w_dim)

        if hasattr(self.transformer, "context_embedder"):
            del self.transformer.context_embedder
        if hasattr(self.transformer.time_text_embed, "text_embedder"):
            del self.transformer.time_text_embed.text_embedder
        self._strip_context_parameters()

        self.w_proj = nn.Sequential(
            nn.LayerNorm(self.w_dim),
            nn.Linear(self.w_dim, self.inner),
            nn.GELU(),
            nn.Linear(self.inner, self.inner),
        )
        self.target_role_embed = nn.Parameter(torch.zeros(self.inner))
        self.w_role_embed = nn.Parameter(torch.zeros(self.inner))
        self.ray_embed = nn.Sequential(nn.Conv2d(RAY_CHANNELS, self.inner, kernel_size=2, stride=2))
        nn.init.zeros_(self.ray_embed[0].weight)
        nn.init.zeros_(self.ray_embed[0].bias)
        self.ray_token_norm = nn.LayerNorm(self.inner)
        generator = torch.Generator(device="cpu").manual_seed(20261122)
        self.register_buffer("residual_noise", torch.randn((1, *LATENT_SHAPE), generator=generator))

    def _strip_context_parameters(self) -> None:
        for block in self.transformer.transformer_blocks:
            for name in ("norm1_context", "norm2_context", "ff_context"):
                if hasattr(block, name):
                    delattr(block, name)
            attn = getattr(block, "attn", None)
            if attn is not None:
                for name in ("add_q_proj", "add_k_proj", "add_v_proj", "to_add_out", "norm_added_q", "norm_added_k"):
                    if hasattr(attn, name):
                        delattr(attn, name)

    @staticmethod
    def _self_attention(attn, x: torch.Tensor) -> torch.Tensor:
        return attn(hidden_states=x, encoder_hidden_states=None)

    @classmethod
    def _image_block(cls, block, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        if getattr(block, "use_dual_attention", False):
            norm, gate, shift, scale, ff_gate, norm2, gate2 = block.norm1(x, emb=temb)
        else:
            norm, gate, shift, scale, ff_gate = block.norm1(x, emb=temb)
        x = x + gate.unsqueeze(1) * cls._self_attention(block.attn, norm)
        if getattr(block, "use_dual_attention", False) and block.attn2 is not None:
            x = x + gate2.unsqueeze(1) * cls._self_attention(block.attn2, norm2)
        norm = block.norm2(x) * (1.0 + scale[:, None]) + shift[:, None]
        return x + ff_gate.unsqueeze(1) * block.ff(norm)

    def forward(self, z: torch.Tensor, rays: torch.Tensor, sigma: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Predict flow velocity v_theta(z_t, sigma, W_t, rays)."""
        b, _, h, w_lat = z.shape
        if tuple(z.shape[1:]) != LATENT_SHAPE or tuple(rays.shape) != (b, RAY_CHANNELS, h, w_lat):
            raise ValueError("Expected z [B, 16, 34, 60] and rays [B, 6, 34, 60]")
        if sigma.ndim != 1 or sigma.shape[0] != b:
            raise ValueError("Expected sigma [B]")
        if w.ndim != 3 or w.shape[-1] != self.w_dim or w.shape[0] not in (1, b):
            raise ValueError(f"Expected W [B, N, {self.w_dim}] or [1, N, {self.w_dim}]")

        model_dtype = next(self.parameters()).dtype
        context = self.w_proj(w.to(next(self.w_proj.parameters()).dtype))
        if context.shape[0] == 1 and b != 1:
            context = context.expand(b, -1, -1)
        context = context.to(model_dtype)
        t = (sigma.float() * 1000.0).to(model_dtype)

        with torch.autocast(device_type=z.device.type, dtype=torch.bfloat16, enabled=z.is_cuda, cache_enabled=False):
            hidden = self.transformer.pos_embed(z.float().to(model_dtype)).view(b, VIEW_TOKENS, self.inner)
            ray_tokens = self.ray_embed(rays.to(next(self.ray_embed.parameters()).dtype)).flatten(2).transpose(1, 2)
            hidden = hidden + self.ray_token_norm(ray_tokens).to(model_dtype) + self.target_role_embed
            hidden = torch.cat((hidden, context + self.w_role_embed), dim=1)
            time_embed = self.transformer.time_text_embed
            temb = time_embed.timestep_embedder(time_embed.time_proj(t))
            for block in self.transformer.transformer_blocks:
                if self.training and self.grad_checkpoint and torch.is_grad_enabled():
                    hidden = checkpoint(lambda h_, blk=block: self._image_block(blk, h_, temb), hidden, use_reentrant=False)
                else:
                    hidden = self._image_block(block, hidden, temb)
            hidden = self.transformer.proj_out(self.transformer.norm_out(hidden[:, :VIEW_TOKENS], temb))
            patch = int(self.transformer.config.patch_size)
            gh, gw = h // patch, w_lat // patch
            out_ch = int(getattr(self.transformer, "out_channels", getattr(self.transformer.config, "out_channels", 16)))
            hidden = hidden.reshape(b, gh, gw, patch, patch, out_ch)
            return torch.einsum("nhwpqc->nchpwq", hidden).reshape(b, out_ch, gh * patch, gw * patch).float()

    def flow_matching_loss(
        self,
        target_latent: torch.Tensor,
        rays: torch.Tensor,
        w: torch.Tensor,
        *,
        fixed_noise_seed: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Shifted logit-normal rectified-flow objective with low-noise x0 L1 auxiliary term."""
        device = target_latent.device
        z = target_latent.float()
        gen = None if fixed_noise_seed is None else torch.Generator(device=device).manual_seed(int(fixed_noise_seed))
        normal = torch.randn((len(z),), device=device, generator=gen)
        u = torch.sigmoid(normal)
        sigma = FLOW_SHIFT * u / (1.0 + (FLOW_SHIFT - 1.0) * u)
        eps = torch.randn(z.shape, device=device, generator=gen)
        sig = sigma[:, None, None, None]
        noisy = (1.0 - sig) * z + sig * eps
        velocity = self(noisy, rays, sigma, w)
        flow = F.mse_loss(velocity, eps - z)
        x0 = noisy - sig * velocity
        mask = (sigma <= 0.85).float()
        x0_l1 = ((x0 - z).abs().mean((1, 2, 3)) * mask).sum() / mask.sum().clamp_min(1.0)
        loss = flow + 0.1 * x0_l1
        return loss, {"flow_mse": float(flow.detach().item()), "x0_l1": float(x0_l1.detach().item())}

    @torch.no_grad()
    def predict_clean(self, w: torch.Tensor, rays: torch.Tensor) -> torch.Tensor:
        """Deterministic one-NFE estimate from the fixed ``residual_noise`` buffer."""
        was_training = self.training
        try:
            self.eval()
            z = self.residual_noise.float().to(rays.device).expand(rays.shape[0], -1, -1, -1)
            sigma = torch.ones((rays.shape[0],), device=rays.device, dtype=torch.float32)
            return z - self(z, rays, sigma, w)
        finally:
            self.train(was_training)

    @torch.no_grad()
    def sample(
        self,
        w: torch.Tensor,
        rays: torch.Tensor,
        *,
        steps: int = 20,
        seed: int = 0,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Shifted rectified-flow Euler integration (FLOW_SHIFT = 1.5) from sigma=1 -> 0."""
        if steps < 1:
            raise ValueError("steps must be positive")
        was_training = self.training
        try:
            self.eval()
            if noise is None:
                gen = torch.Generator(device=rays.device).manual_seed(int(seed))
                z = torch.randn((rays.shape[0], *LATENT_SHAPE), device=rays.device, dtype=torch.float32, generator=gen)
            else:
                z = noise.float().clone().to(rays.device)
            u = torch.linspace(1.0, 0.0, steps + 1, device=rays.device)
            sigmas = (FLOW_SHIFT * u) / (1.0 + (FLOW_SHIFT - 1.0) * u)
            for s_cur, s_next in zip(sigmas[:-1], sigmas[1:]):
                v = self(z, rays, s_cur.expand(rays.shape[0]).float(), w)
                z = z + (s_next - s_cur) * v
            return z
        finally:
            self.train(was_training)
