"""Contract tests verifying MemRAE geometry, causal normalization, admission intervals, checkpoints, TBPTT, and DiT."""
from __future__ import annotations

from pathlib import Path
import sys
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memrae import (
    MemRAE,
    MemRAEBackbone,
    WDiTDecoder,
    apply_canonical,
    causal_warmup_normalize,
    compute_metrics,
    compute_psnr,
    compute_ssim,
    ray_maps,
    rescale_intrinsics,
    scale_sd3_latents,
    tiny_config,
    unscale_sd3_latents,
    valid_image_loss,
)


def _random_se3(batch: int, views: int) -> torch.Tensor:
    q = torch.linspace(0.0, 1.0, views).view(1, views, 1).expand(batch, views, 3) + 0.05 * torch.randn(batch, views, 3)
    m = torch.eye(4).view(1, 1, 4, 4).repeat(batch, views, 1, 1)
    m[..., :3, 3] = q
    return m


def _default_K(batch: int, views: int, h: int, w: int) -> torch.Tensor:
    k = torch.tensor([[w, 0.0, w / 2.0], [0.0, w, h / 2.0], [0.0, 0.0, 1.0]])
    return k.view(1, 1, 3, 3).repeat(batch, views, 1, 1)


def test_plucker_ray_rigid_invariance_and_causal_normalization() -> None:
    c2w = _random_se3(1, 20)
    K = _default_K(1, 20, 32, 48)
    anchor = c2w[:, 0]
    r1 = ray_maps(c2w[:, :4], K[:, :4], anchor, 32, 48)

    angle = torch.tensor(0.7)
    g = torch.eye(4)
    g[0, 0], g[0, 1] = torch.cos(angle), -torch.sin(angle)
    g[1, 0], g[1, 1] = torch.sin(angle), torch.cos(angle)
    g[:3, 3] = torch.tensor([1.5, -0.4, 2.2])
    r2 = ray_maps((g @ c2w)[:, :4], K[:, :4], g @ anchor, 32, 48)
    assert torch.allclose(r1, r2, atol=1e-5)

    # Future poses after min_frames=16 must never alter causal warmup normalization.
    c2w_future_modified = c2w[0].clone()
    c2w_future_modified[16:, :3, 3] *= 100.0
    norm_a, anc_a, scale_a, warm_a = causal_warmup_normalize(c2w[0], min_frames=16)
    norm_b, anc_b, scale_b, warm_b = causal_warmup_normalize(c2w_future_modified, min_frames=16)
    assert warm_a == warm_b and scale_a == scale_b
    assert torch.equal(anc_a, anc_b)
    assert torch.allclose(norm_a[:16], norm_b[:16], atol=1e-6)
    q_norm = apply_canonical(c2w[0, :2], anc_a, scale_a)
    assert q_norm.shape == (2, 4, 4)

    k_scaled = rescale_intrinsics(_default_K(1, 1, 272, 480)[0], src_hw=(272, 480), dst_hw=(34, 60))
    assert torch.allclose(k_scaled[0, 0, 0], torch.tensor(60.0))
    assert torch.allclose(k_scaled[0, 0, 2], torch.tensor(30.0))
    assert torch.allclose(k_scaled[0, 1, 2], torch.tensor(17.0))


def test_admission_interval_capacity_causality_and_readonly_query() -> None:
    cfg = tiny_config(capacity=18, max_writes=6, block_size=4, admission_interval=2, use_coverage_novelty=True)
    backbone = MemRAEBackbone(cfg.backbone)
    model = MemRAE(backbone, cfg.memory)
    model.eval()

    # Verify 16L coverage state_dict keys and strict load round-trip.
    sd = model.state_dict()
    for required_key in ("coverage_mlp.0.weight", "coverage_mlp.2.weight", "coverage_alpha", "coverage_keep"):
        assert required_key in sd
    clone_16l = MemRAE(MemRAEBackbone(cfg.backbone), cfg.memory)
    clone_16l.load_state_dict(sd, strict=True)

    # Verify 6L non-coverage state_dict contract and strict load round-trip.
    cfg_6l = tiny_config(use_coverage_novelty=False, admission_interval=1)
    model_6l = MemRAE(MemRAEBackbone(cfg_6l.backbone), cfg_6l.memory)
    assert "coverage_alpha" not in model_6l.state_dict()
    MemRAE(MemRAEBackbone(cfg_6l.backbone), cfg_6l.memory).load_state_dict(model_6l.state_dict(), strict=True)

    h, w = cfg.backbone.height, cfg.backbone.width_pixels
    n_patches = cfg.backbone.patches
    c2w = _random_se3(1, 12)
    K = _default_K(1, 12, h, w)
    state = model.initial_state(1, torch.device("cpu"), torch.float32, c2w[:, 0])

    for t in range(12):
        feat = torch.randn(1, 1, n_patches, cfg.backbone.feature_dim)
        rgb = torch.rand(1, 3, h, w)
        state, info = model.observe(feat, rgb, c2w[:, t], K[:, t], state)
        if t % 2 == 1:
            assert info["writes"] == 0
        assert len(state.bank) <= cfg.memory.capacity
        if len(state.bank):
            assert int(state.bank.frame_ids.max().item()) <= t

    w_before = state.w.clone()
    bank_feat_before = state.bank.features.clone()
    bank_val_before = state.bank.values.clone()
    out = model.query(state, c2w[:, :2], K[:, :2])
    assert out.shape == (1, 2, 3, h, w)
    assert torch.equal(state.w, w_before)
    assert torch.equal(state.bank.features, bank_feat_before)
    assert torch.equal(state.bank.values, bank_val_before)


def test_path_switches_tbptt_and_straight_through_gradients() -> None:
    cfg = tiny_config(capacity=24, max_writes=6, block_size=4, admission_interval=2, use_coverage_novelty=True)
    backbone = MemRAEBackbone(cfg.backbone)
    model = MemRAE(backbone, cfg.memory)
    model.train()

    h, w = cfg.backbone.height, cfg.backbone.width_pixels
    n_patches = cfg.backbone.patches
    c2w = _random_se3(1, 8)
    K = _default_K(1, 8, h, w)
    state = model.initial_state(1, torch.device("cpu"), torch.float32, c2w[:, 0])

    for t in range(8):
        if t == 4:
            state = model.detach_for_tbptt(state)
        feat = torch.randn(1, 1, n_patches, cfg.backbone.feature_dim)
        rgb = torch.rand(1, 3, h, w)
        state, _ = model.observe(feat, rgb, c2w[:, t], K[:, t], state, use_short_state=True, use_long_bank=True)

    pred = model.query(state, c2w[:, :1], K[:, :1])
    pred.square().mean().backward()
    assert model.write_score[0].weight.grad is not None
    assert model.coverage_alpha.grad is not None

    # Full-sequence propagation across multiple blocks without TBPTT detaches.
    model.zero_grad(set_to_none=True)
    state_fs = model.initial_state(1, torch.device("cpu"), torch.float32, c2w[:, 0])
    for t in range(8):
        feat = torch.randn(1, 1, n_patches, cfg.backbone.feature_dim)
        rgb = torch.rand(1, 3, h, w)
        state_fs, _ = model.observe(feat, rgb, c2w[:, t], K[:, t], state_fs, use_short_state=True, use_long_bank=True)
    model.query(state_fs, c2w[:, :1], K[:, :1]).square().mean().backward()
    assert model.write_score[0].weight.grad is not None
    assert model.recall_score[0].weight.grad is not None
    assert model.backbone.neck.latent_tokens.grad is not None

    model.eval()
    for a_s, a_l in [(True, False), (False, True), (False, False)]:
        s_sw = model.initial_state(1, torch.device("cpu"), torch.float32, c2w[:, 0])
        for t in range(4):
            feat = torch.randn(1, 1, n_patches, cfg.backbone.feature_dim)
            rgb = torch.rand(1, 3, h, w)
            s_sw, _ = model.observe(feat, rgb, c2w[:, t], K[:, t], s_sw, use_short_state=a_s, use_long_bank=a_l)
        out = model.query(s_sw, c2w[:, :1], K[:, :1])
        assert out.shape == (1, 1, 3, h, w)


class _TinySD3Attn(nn.Module):
    def __init__(self, inner: int) -> None:
        super().__init__()
        self.proj = nn.Linear(inner, inner)

    def forward(self, hidden_states: torch.Tensor, encoder_hidden_states=None) -> torch.Tensor:
        return self.proj(hidden_states)


class _TinySD3Norm1(nn.Module):
    def __init__(self, inner: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(inner)
        self.gate = nn.Linear(inner, inner * 4)

    def forward(self, x: torch.Tensor, emb: torch.Tensor):
        g1, shift, scale, fg = self.gate(emb).chunk(4, dim=-1)
        return self.norm(x), g1, shift, scale, fg


class _TinySD3Block(nn.Module):
    def __init__(self, inner: int) -> None:
        super().__init__()
        self.use_dual_attention = False
        self.norm1 = _TinySD3Norm1(inner)
        self.attn = _TinySD3Attn(inner)
        self.norm2 = nn.LayerNorm(inner)
        self.ff = nn.Linear(inner, inner)


class _TinySD3NormOut(nn.Module):
    def __init__(self, inner: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(inner)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


class _TinySD3TimeEmbed(nn.Module):
    def __init__(self, inner: int) -> None:
        super().__init__()
        self.lin = nn.Linear(1, inner)

    def time_proj(self, t: torch.Tensor) -> torch.Tensor:
        return t[:, None].float()

    def timestep_embedder(self, t_emb: torch.Tensor) -> torch.Tensor:
        return self.lin(t_emb)


class _TinySD3Transformer(nn.Module):
    def __init__(self, heads: int = 2, head_dim: int = 16) -> None:
        super().__init__()
        inner = heads * head_dim
        self.config = type("Cfg", (), {"num_attention_heads": heads, "attention_head_dim": head_dim, "patch_size": 2, "out_channels": 16})()
        self.pos_embed = nn.Conv2d(16, inner, kernel_size=2, stride=2)
        self.time_text_embed = _TinySD3TimeEmbed(inner)
        self.transformer_blocks = nn.ModuleList([_TinySD3Block(inner)])
        self.norm_out = _TinySD3NormOut(inner)
        self.proj_out = nn.Linear(inner, 2 * 2 * 16)


def test_wdit_shifted_flow_and_vae_scaling() -> None:
    raw = torch.randn(2, 16, 34, 60)
    assert torch.allclose(unscale_sd3_latents(scale_sd3_latents(raw)), raw, atol=1e-6)

    dit = WDiTDecoder(transformer=_TinySD3Transformer(), grad_checkpoint=False, w_dim=64)
    w = torch.randn(1, 16, 64)
    rays = torch.randn(2, 6, 34, 60)
    loss, stats = dit.flow_matching_loss(raw, rays, w, fixed_noise_seed=7)
    loss.backward()
    assert "flow_mse" in stats and "x0_l1" in stats
    clean = dit.predict_clean(w, rays[:1])
    sampled = dit.sample(w, rays[:1], steps=3, seed=42)
    assert clean.shape == (1, 16, 34, 60)
    assert sampled.shape == (1, 16, 34, 60)


class _TinyLPIPS(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scaling_layer = nn.Identity()
        self.lins = nn.ModuleList([nn.Conv2d(3, 1, kernel_size=1, bias=False) for _ in range(5)])
        for lin in self.lins:
            nn.init.constant_(lin.weight, 1.0 / 3.0)

    def net(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(x for _ in range(5))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = x.new_zeros(x.shape[0])
        for lin, a, b in zip(self.lins, self.net(self.scaling_layer(x)), self.net(self.scaling_layer(y))):
            a = a / (torch.linalg.vector_norm(a, dim=1, keepdim=True) + 1e-10)
            b = b / (torch.linalg.vector_norm(b, dim=1, keepdim=True) + 1e-10)
            out = out + lin((a - b).square()).mean((1, 2, 3))
        return out


def test_metrics_and_valid_image_loss() -> None:
    torch.manual_seed(0)
    target = torch.rand(2, 3, 272, 480)
    pred = (target + 0.05 * torch.randn_like(target)).clamp(0.0, 1.0)
    perc = _TinyLPIPS().eval()

    # Padding rows [270:272] must not affect 480x270 metrics or loss.
    pred_pad = pred.clone()
    pred_pad[:, :, 270:, :] = 1.0 - pred_pad[:, :, 270:, :]
    assert torch.allclose(compute_psnr(pred, target), compute_psnr(pred_pad, target))
    assert torch.allclose(compute_ssim(pred, target), compute_ssim(pred_pad, target))
    assert torch.allclose(compute_ssim(target, target), torch.ones(2, dtype=torch.float64), atol=1e-12)

    m = compute_metrics(pred, target, perceptual=perc)
    loss_dict = valid_image_loss(pred, target, perc)
    assert abs(m["lpips"] - float(loss_dict["lpips"].item())) < 1e-6
