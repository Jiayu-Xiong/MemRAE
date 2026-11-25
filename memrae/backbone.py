"""Frozen DINOv3 encoder, LatentFuseNeck, LatentImageDecoder, and MemRAEBackbone."""
from __future__ import annotations

from contextlib import nullcontext
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .config import BackboneConfig
from .geometry import ray_maps
from .layers import Block, PatchEmbed, PositionGetter, RotaryPositionEmbedding2D


class DINOv3Encoder(nn.Module):
    """Frozen DINOv3 ViT-L/16 encoder summing the last 7 LayerNormed hidden states."""

    def __init__(
        self,
        weights: str | None = None,
        *,
        attention_backend: str = "sdpa",
        hidden_size: int = 1024,
        num_hidden_layers: int = 24,
        num_attention_heads: int = 16,
        last_layers: int = 7,
        patch_size: int = 16,
    ) -> None:
        super().__init__()
        from transformers import DINOv3ViTConfig, DINOv3ViTModel

        if weights is not None:
            self.model = DINOv3ViTModel.from_pretrained(
                str(weights), local_files_only=True, attn_implementation=attention_backend
            )
        else:
            cfg = DINOv3ViTConfig(
                hidden_size=hidden_size,
                intermediate_size=4 * hidden_size,
                num_hidden_layers=num_hidden_layers,
                num_attention_heads=num_attention_heads,
                patch_size=patch_size,
                num_register_tokens=4,
            )
            cfg._attn_implementation = attention_backend
            self.model = DINOv3ViTModel(cfg)
        self.last_layers = int(last_layers)
        if self.last_layers <= 0 or self.model.config.num_hidden_layers < self.last_layers:
            raise ValueError("last_layers must be positive and <= num_hidden_layers")
        self.model.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.eval()

    def train(self, mode: bool = True) -> "DINOv3Encoder":
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        b, v, c, h, w = images.shape
        if c != 3 or h % self.model.config.patch_size or w % self.model.config.patch_size:
            raise ValueError("DINOv3Encoder expects [B, V, 3, H, W] with patch-aligned H, W")
        pixels = (images.reshape(b * v, c, h, w) - self.mean) / self.std
        states = self.model(pixel_values=pixels, output_hidden_states=True).hidden_states
        start = 1 + self.model.config.num_register_tokens
        norm = getattr(self.model, "norm", None) or self.model.layernorm
        features = sum(norm(state)[:, start:] for state in states[-self.last_layers :])
        return features.reshape(b, v, features.shape[1], features.shape[2])


class LatentFuseNeck(nn.Module):
    """Transformer neck that updates the working latent W_t from context tokens."""

    def __init__(
        self,
        latent_token_num: int = 1024,
        hidden_size_input: int = 1024,
        hidden_size: int = 768,
        patch_size: int = 16,
        depth: int = 12,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        rope_freq: float = 100.0,
        init_values: float = 0.01,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.patch_size = patch_size
        self.project = nn.Linear(hidden_size_input, hidden_size, bias=True)
        self.mv_norm = nn.LayerNorm(hidden_size)
        self.latent_token_num = latent_token_num
        self.latent_tokens = nn.Parameter(torch.randn(1, latent_token_num, hidden_size))
        nn.init.trunc_normal_(self.latent_tokens, std=0.02)
        self.pose_img_embed = PatchEmbed(patch_size=patch_size, in_channels=7, hidden_size=hidden_size)
        self.rope = RotaryPositionEmbedding2D(frequency=rope_freq)
        self.position_getter = PositionGetter()
        self.blocks = nn.ModuleList(
            [
                Block(dim=hidden_size, num_heads=num_heads, rope=self.rope, mlp_ratio=mlp_ratio, init_values=init_values)
                for _ in range(depth)
            ]
        )
        self.latent_norm = nn.LayerNorm(hidden_size, elementwise_affine=not normalize)


class LatentImageDecoder(nn.Module):
    """Decoder that renders novel views directly from the working latent W_t and Pluecker rays."""

    def __init__(
        self,
        hidden_size_input: int = 768,
        hidden_size: int = 768,
        patch_size: int = 16,
        depth: int = 16,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        rope_freq: float = 100.0,
        init_values: float = 0.01,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.decoder_embed = nn.Linear(hidden_size_input, hidden_size, bias=True)
        self.rope = RotaryPositionEmbedding2D(frequency=rope_freq)
        self.position_getter = PositionGetter()
        self.blocks = nn.ModuleList(
            [
                Block(dim=hidden_size, num_heads=num_heads, rope=self.rope, mlp_ratio=mlp_ratio, init_values=init_values)
                for _ in range(depth)
            ]
        )
        self.ray_embed = PatchEmbed(patch_size=patch_size, in_channels=6, hidden_size=hidden_size)
        self.decoder_norm = nn.LayerNorm(hidden_size)
        self.decoder_pred = nn.Linear(hidden_size, patch_size**2 * 3, bias=True)
        self.decoder_act = nn.Sigmoid()

    def _prepare_rope(self, batch_size: int, views: int, height: int, width: int, patches: int, latents: int, device):
        pos_views = self.position_getter(
            batch_size * views, height // self.patch_size, width // self.patch_size, device=device
        ).view(batch_size * views, patches, 2)
        pos_latents = torch.zeros(batch_size * views, latents, 2, dtype=pos_views.dtype, device=device)
        return pos_views, pos_latents

    def unpatchify(self, patchified_pixel_values: torch.Tensor, original_image_size: tuple[int, int]) -> torch.Tensor:
        p = self.patch_size
        h, w = original_image_size
        gh, gw = h // p, w // p
        b = patchified_pixel_values.shape[0]
        x = patchified_pixel_values.reshape(b, gh, gw, p, p, 3)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(b, 3, h, w)


class MemRAEBackbone(nn.Module):
    """Couples the LatentFuseNeck and LatentImageDecoder with checkpoint-compatible keys."""

    def __init__(self, config: BackboneConfig) -> None:
        super().__init__()
        self.config = config
        self.neck = LatentFuseNeck(
            latent_token_num=config.latent_tokens,
            hidden_size_input=config.feature_dim,
            hidden_size=config.width,
            patch_size=config.patch_size,
            depth=config.neck_depth,
            num_heads=config.heads,
        )
        self.decoder = LatentImageDecoder(
            hidden_size_input=config.width,
            hidden_size=config.width,
            patch_size=config.patch_size,
            depth=config.decoder_depth,
            num_heads=config.heads,
        )
        self.role_embeddings = nn.Parameter(torch.empty(3, config.width))
        nn.init.normal_(self.role_embeddings, std=0.02)

    def _blocks(self, blocks, tokens: torch.Tensor, positions: torch.Tensor, *, checkpoint_blocks: bool | None = None):
        def run(block, x, pos):
            ctx = nullcontext()
            if self.config.attention_backend != "sdpa":
                from torch.nn.attention import SDPBackend, sdpa_kernel

                backend = {
                    "math": SDPBackend.MATH,
                    "flash": SDPBackend.FLASH_ATTENTION,
                    "efficient": SDPBackend.EFFICIENT_ATTENTION,
                }[self.config.attention_backend]
                ctx = sdpa_kernel(backend)
            with ctx:
                return block(x, pos)

        use_ckpt = self.config.checkpoint_blocks if checkpoint_blocks is None else checkpoint_blocks
        for block in blocks:
            if use_ckpt and self.training and torch.is_grad_enabled():
                tokens = checkpoint(lambda x, p, blk=block: run(blk, x, p), tokens, positions, use_reentrant=False)
            else:
                tokens = run(block, tokens, positions)
        return tokens

    def decode(self, latent: torch.Tensor, target_c2w: torch.Tensor, K: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        chunk = self.config.query_chunk_size
        if chunk and target_c2w.shape[1] > chunk:
            return torch.cat(
                [
                    self._decode_batch(latent, target_c2w[:, i : i + chunk], K[:, i : i + chunk], anchor)
                    for i in range(0, target_c2w.shape[1], chunk)
                ],
                dim=1,
            )
        return self._decode_batch(latent, target_c2w, K, anchor)

    def _decode_batch(self, latent: torch.Tensor, target_c2w: torch.Tensor, K: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        cfg, dec = self.config, self.decoder
        b, q = target_c2w.shape[:2]
        n = latent.shape[1]
        rays = ray_maps(target_c2w, K, anchor, cfg.height, cfg.width_pixels)
        ray_tokens = dec.ray_embed(rays.reshape(b * q, cfg.height, cfg.width_pixels, 6).permute(0, 3, 1, 2))
        pos_ray, pos_latent = dec._prepare_rope(b, q, cfg.height, cfg.width_pixels, ray_tokens.shape[1], n, latent.device)
        latent_q = dec.decoder_embed(latent)[:, None].expand(-1, q, -1, -1).reshape(b * q, n, cfg.width)
        tokens = self._blocks(dec.blocks, torch.cat((latent_q, ray_tokens), 1), torch.cat((pos_latent, pos_ray), 1))
        pixels = dec.decoder_act(dec.decoder_pred(dec.decoder_norm(tokens[:, n:])))
        return dec.unpatchify(pixels, (cfg.height, cfg.width_pixels)).reshape(b, q, 3, cfg.height, cfg.width_pixels)

    def freeze_decoder(self) -> None:
        self.decoder.requires_grad_(False)
        self.decoder.eval()
