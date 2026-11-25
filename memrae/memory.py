"""Dual-memory cooperation module implementing MemRAE (Eqs. 5-18)."""
from __future__ import annotations

from dataclasses import dataclass, replace
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import MemoryConfig
from .records import PatchRecords
from .tokens import compact_metadata, empty_patches, encode_patches, encode_patches_batch, from_frame


def should_admit(step: int, admission_interval: int) -> bool:
    """Return True when observation ``step`` (0-indexed) evaluates long-term admission."""
    if type(admission_interval) is not int or admission_interval < 1:
        raise ValueError("admission_interval must be a positive integer")
    if step < 0:
        raise ValueError("step must be non-negative")
    return (step % admission_interval) == 0


@dataclass(frozen=True)
class MemRAEState:
    """Bounded recurrent state Z_t = (W_t, M_t, S_t, H_t) plus anchor and step."""

    w: torch.Tensor
    anchor: torch.Tensor
    bank: PatchRecords
    recent: tuple[PatchRecords, ...]
    step: int
    surprise_history: torch.Tensor


class MemRAE(nn.Module):
    """Short-long memory cooperation for streaming 3D scene reconstruction."""

    def __init__(self, backbone, config: MemoryConfig | None = None, *, allow_decoder_grad: bool = False) -> None:
        super().__init__()
        self.backbone = backbone
        self.config = backbone.config
        self.options = config or MemoryConfig()
        self.options.validate(self.config)
        self.allow_decoder_grad = bool(allow_decoder_grad)
        self.capacity_override: int | None = None
        self._coverage_geom_cache: dict[tuple, tuple] = {}

        f, d, h = self.config.feature_dim, self.config.width, self.options.score_width
        scorer = lambda n: nn.Sequential(nn.Linear(n, h), nn.GELU(), nn.Linear(h, 1))
        self.write_score = scorer(f + d + 1)
        self.recall_score = scorer(f + 16)
        self.merge_score = scorer(2 * f + 16)
        self.merge_feature = nn.Sequential(nn.Linear(2 * f + 16, h), nn.GELU(), nn.Linear(h, f))
        self.redundancy_key = nn.Linear(f, h, bias=False)
        self.redundancy_w = nn.Linear(d, h, bias=False)

        for head in (self.write_score, self.merge_score):
            nn.init.zeros_(head[-1].weight)
            nn.init.constant_(head[-1].bias, 2.0)
        nn.init.normal_(self.merge_feature[-1].weight, std=0.001)
        nn.init.zeros_(self.merge_feature[-1].bias)

        if self.options.use_coverage_novelty:
            self.coverage_mlp = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, 1))
            nn.init.zeros_(self.coverage_mlp[-1].weight)
            nn.init.zeros_(self.coverage_mlp[-1].bias)
            self.coverage_alpha = nn.Parameter(torch.tensor(2.0))
            self.register_buffer("coverage_keep", torch.tensor(0.25))

        if not self.allow_decoder_grad:
            self.backbone.freeze_decoder()

    def train(self, mode: bool = True) -> "MemRAE":
        nn.Module.train(self, mode)
        for p in self.parameters():
            p.requires_grad_(bool(mode))
        if self.backbone.neck is not None:
            self.backbone.neck.train(mode)
            for p in self.backbone.neck.parameters():
                p.requires_grad_(bool(mode))
        if self.backbone.decoder is not None:
            self.backbone.decoder.train(mode and self.allow_decoder_grad)
            for p in self.backbone.decoder.parameters():
                p.requires_grad_(bool(mode and self.allow_decoder_grad))
        if mode and not self.allow_decoder_grad:
            self.backbone.freeze_decoder()
        return self

    def _active_capacity(self) -> int:
        return int(self.capacity_override) if self.capacity_override is not None else int(self.options.capacity)

    def initial_state(self, batch: int, device: torch.device, dtype: torch.dtype, anchor: torch.Tensor) -> MemRAEState:
        if batch != 1:
            raise ValueError("MemRAEState tracks one stream per state (batch=1)")
        w = self.backbone.neck.latent_tokens.to(device=device, dtype=dtype).clone()
        return MemRAEState(
            w=w,
            anchor=anchor.detach().clone(),
            bank=empty_patches(self.config, device, dtype),
            recent=(),
            step=0,
            surprise_history=torch.empty(0, device=device),
        )

    def _gain(self, logits: torch.Tensor) -> torch.Tensor:
        soft = torch.sigmoid(logits.float() / self.options.temperature)
        return torch.ones_like(soft) + (soft - soft.detach()) if self.training else torch.ones_like(soft)

    def _ids(self, p: PatchRecords) -> torch.Tensor:
        return p.frame_ids * self.config.patches + p.patch_ids

    @torch.no_grad()
    def _compute_coverage_novelty(
        self,
        candidate: PatchRecords,
        bank: PatchRecords,
        anchor: torch.Tensor,
        *,
        causal_only: bool = False,
    ) -> torch.Tensor:
        """Compute per-patch [N] geometric ray-coverage novelty in [0, 1] relative to bank."""
        n = len(candidate)
        if len(bank) == 0 or n == 0:
            return torch.ones((n,), device=candidate.features.device, dtype=torch.float32)

        size = self.config.patch_size
        anc = anchor[0].float()
        device_type = candidate.features.device.type

        def _identity(t: torch.Tensor) -> tuple:
            try:
                version = int(t._version)
            except RuntimeError:
                version = -1
            return (str(t.device), int(t.data_ptr()), version, tuple(t.shape), str(t.dtype))

        def _unproject(K: torch.Tensor, pix: torch.Tensor) -> torch.Tensor:
            standard = (
                K.shape[-2:] == (3, 3)
                and bool((K[..., 0, 1].abs() < 1e-6).all())
                and bool((K[..., 1, 0].abs() < 1e-6).all())
                and bool((K[..., 2, :2].abs().amax() < 1e-6))
                and bool(((K[..., 2, 2] - 1.0).abs() < 1e-6).all())
                and bool((K[..., 0, 0] > 0).all())
                and bool((K[..., 1, 1] > 0).all())
            )
            if standard:
                fx, fy = K[..., 0, 0], K[..., 1, 1]
                cx, cy = K[..., 0, 2], K[..., 1, 2]
                return torch.stack(((pix[..., 0] - cx) / fx, (pix[..., 1] - cy) / fy, torch.ones_like(pix[..., 0])), dim=-1)
            return torch.linalg.solve(K, pix.unsqueeze(-1)).squeeze(-1)

        with torch.autocast(device_type=device_type, enabled=False):
            inv_anc = torch.linalg.inv(anc)
            c_xy = candidate.xy.float()
            c_pix = torch.stack(((c_xy[:, 1] + 0.5) * size, (c_xy[:, 0] + 0.5) * size, torch.ones_like(c_xy[:, 0])), 1)
            c_dir = _unproject(candidate.intrinsics.float(), c_pix)
            if causal_only:
                c_rel = torch.matmul(inv_anc.unsqueeze(0), candidate.cameras.float())
                c_dir = F.normalize(torch.einsum("nij,nj->ni", c_rel[:, :3, :3], F.normalize(c_dir, dim=-1)), dim=-1)
                c_ori = c_rel[:, :3, 3]
            else:
                c_rel = torch.matmul(inv_anc, candidate.cameras[0].float())
                c_dir = F.normalize(torch.einsum("ij,nj->ni", c_rel[:3, :3], F.normalize(c_dir, dim=-1)), dim=-1)
                c_ori = c_rel[:3, 3]

        cache_key = (_identity(bank.cameras), _identity(bank.intrinsics), _identity(bank.xy), _identity(anchor), int(size))
        versioned = all(key[2] >= 0 for key in cache_key[:-1])
        cached = self._coverage_geom_cache.get(cache_key) if versioned else None
        if cached is None:
            with torch.autocast(device_type=device_type, enabled=False):
                b_rel = torch.matmul(inv_anc.unsqueeze(0), bank.cameras.float())
                b_xy = bank.xy.float()
                b_pix = torch.stack(((b_xy[:, 1] + 0.5) * size, (b_xy[:, 0] + 0.5) * size, torch.ones_like(b_xy[:, 0])), 1)
                b_dir = _unproject(bank.intrinsics.float(), b_pix)
                b_dir = F.normalize(torch.einsum("mij,mj->mi", b_rel[:, :3, :3], F.normalize(b_dir, dim=-1)), dim=-1)
                b_ori = b_rel[:, :3, 3]
            if len(self._coverage_geom_cache) >= 4:
                self._coverage_geom_cache.pop(next(iter(self._coverage_geom_cache)))
            self._coverage_geom_cache[cache_key] = (b_ori, b_dir, bank.cameras, bank.intrinsics, bank.xy, anchor)
        else:
            b_ori, b_dir = cached[:2]

        if causal_only:
            dist_sq = (b_ori.unsqueeze(0) - c_ori.unsqueeze(1)).square().sum(dim=-1)
            pos_sim = torch.exp(-dist_sq)
        else:
            dist_sq = (b_ori - c_ori.unsqueeze(0)).square().sum(dim=-1)
            pos_sim = torch.exp(-dist_sq).unsqueeze(0)
        with torch.autocast(device_type=device_type, enabled=False):
            ang_sim = torch.matmul(c_dir.float(), b_dir.float().T).clamp(min=0.0, max=1.0)
        sim = ang_sim * pos_sim
        if causal_only:
            sim = sim.masked_fill(bank.frame_ids.unsqueeze(0) >= candidate.frame_ids.unsqueeze(1), 0.0)
        return (1.0 - sim.amax(dim=1)).clamp(0.0, 1.0)

    @torch.no_grad()
    def _coverage_guards(self, bank: PatchRecords, available: int) -> torch.Tensor:
        """Preserve high-utility patches from isolated viewpoints under replacement pressure."""
        empty = torch.empty(0, dtype=torch.long, device=bank.features.device)
        if available <= 0 or not len(bank):
            return empty
        _, groups = torch.unique(bank.frame_ids, sorted=True, return_inverse=True)
        n = int(groups.max()) + 1
        values = bank.values.detach().float()
        maxima = values.new_full((n,), -float("inf"))
        maxima.scatter_reduce_(0, groups, values, reduce="amax", include_self=True)
        ids = torch.arange(len(bank), device=groups.device)
        representatives = torch.full((n,), len(bank), dtype=torch.long, device=groups.device)
        representatives.scatter_reduce_(
            0, groups, torch.where(values == maxima[groups], ids, len(bank)), reduce="amin", include_self=True
        )
        with torch.autocast(device_type=bank.features.device.type, enabled=False):
            cams = bank.cameras[representatives].float()
            origins, forward = cams[:, :3, 3], F.normalize(cams[:, :3, 2], dim=-1)
            sim = torch.exp(-torch.cdist(origins, origins).square()) * (forward @ forward.T).clamp(0, 1).square()
            sim.fill_diagonal_(0)
            uniqueness = 1.0 - sim.amax(1)
        unique = (uniqueness > 0.35).nonzero().flatten()
        if not len(unique):
            return empty
        max_budget = max(1, available // 2)
        priority = uniqueness[unique] + 0.01 * torch.sigmoid(maxima[unique])
        ordered_unique = unique[priority.argsort(descending=True)[:max_budget]]
        if available <= 2 or max_budget <= len(ordered_unique):
            return representatives[ordered_unique[:max_budget]]
        per_view = max(1, max_budget // len(ordered_unique))
        selected = []
        for g_idx in ordered_unique.tolist():
            member_ids = (groups == g_idx).nonzero().flatten()
            top_local = member_ids[values[member_ids].argsort(descending=True)[:per_view]]
            selected.append(top_local)
        return torch.cat(selected, dim=0)[:max_budget]

    def detach_for_tbptt(self, state: MemRAEState) -> MemRAEState:
        """Truncate recurrent autograd history across TBPTT boundaries while reattaching write gains."""
        bank = state.bank
        feat = bank.features.detach()
        recent_detached = tuple(replace(r, features=r.features.detach(), gain=torch.ones_like(r.gain.detach())) for r in state.recent)
        if not self.training or not torch.is_grad_enabled() or len(bank) == 0:
            return replace(
                state,
                w=state.w.detach(),
                bank=replace(bank, features=feat, gain=torch.ones_like(bank.gain.detach())),
                recent=recent_detached,
            )
        w_mean = state.w.detach().mean(1).expand(len(bank), -1)
        val = bank.values.detach()[:, None].to(feat)
        base_in = torch.cat((feat, w_mean, val), dim=1).to(self.write_score[0].weight.dtype)
        logits = self.write_score(base_in).flatten().float()
        if self.options.use_coverage_novelty:
            with torch.no_grad():
                ref_count = min(128, len(bank))
                ref_idx = torch.linspace(0, len(bank) - 1, ref_count, device=feat.device).long()
                novelty = self._compute_coverage_novelty(bank, bank.take(ref_idx), state.anchor, causal_only=True)
            logits = logits + self.coverage_alpha.float() * novelty + self.coverage_mlp(novelty[:, None]).flatten().float()
        return replace(
            state,
            w=state.w.detach(),
            bank=replace(bank, features=feat, gain=self._gain(logits)),
            recent=recent_detached,
        )

    def _recall(self, state: MemRAEState, c2w: torch.Tensor, short: PatchRecords) -> PatchRecords:
        bank = state.bank
        live = ~torch.isin(self._ids(bank), self._ids(short))
        ids = live.nonzero().flatten()
        if not len(ids) or not self.options.recall:
            return bank.take(ids[:0])

        def score(records: PatchRecords) -> torch.Tensor:
            relative = torch.linalg.solve(c2w.float(), records.cameras.float()).flatten(1)
            logits = self.recall_score(torch.cat((records.features, relative.to(records.features)), 1)).flatten()
            redundant = F.cosine_similarity(
                self.redundancy_key(records.features),
                self.redundancy_w(state.w.mean(1)).expand(len(records), -1),
                dim=-1,
            )
            return logits - self.options.redundancy_weight * redundant

        if self.options.selected_score_grad_only and self.training:
            with torch.no_grad():
                ranked = score(bank.take(ids))
                pick = ranked.topk(min(self.options.recall, len(ids))).indices
                ranked_selected = ranked[pick].float()
            chosen = bank.take(ids[pick])
            device_type = chosen.features.device.type
            with torch.autocast(
                device_type=device_type,
                enabled=torch.is_autocast_enabled(device_type),
                dtype=torch.get_autocast_dtype(device_type),
                cache_enabled=False,
            ):
                recomputed = score(chosen).float()
            selected_logits = ranked_selected + (recomputed - recomputed.detach())
        else:
            available = bank.take(ids)
            logits = score(available)
            pick = logits.topk(min(self.options.recall, len(ids))).indices
            chosen = available.take(pick)
            selected_logits = logits[pick]
        return replace(chosen, gain=chosen.gain * self._gain(selected_logits))

    def _center_rays(self, p: PatchRecords) -> tuple[torch.Tensor, torch.Tensor]:
        size = self.config.patch_size
        xy = p.xy.float()
        pixels = torch.stack(((xy[:, 1] + 0.5) * size, (xy[:, 0] + 0.5) * size, torch.ones_like(xy[:, 0])), 1)
        rays = torch.linalg.solve(p.intrinsics.float(), pixels[..., None]).squeeze(-1)
        return p.cameras[:, :3, 3].float(), F.normalize(torch.einsum("mij,mj->mi", p.cameras[:, :3, :3].float(), rays), dim=-1)

    def _merge_and_evict(self, bank: PatchRecords, needed: int, capacity: int) -> tuple[PatchRecords, int]:
        deficit = max(0, len(bank) + needed - capacity)
        if not deficit:
            return bank, 0
        merged, used = [], set()
        with torch.no_grad():
            ids = bank.values.argsort()[: self.options.merge_candidates]
            cand = bank.take(ids)
            origin, ray = self._center_rays(cand)
            ij = torch.triu_indices(len(ids), len(ids), 1, device=ids.device)
            a, b = ij[0], ij[1]
            sim = F.cosine_similarity(cand.features[a], cand.features[b], dim=-1)
            ok = (
                ((origin[a] - origin[b]).norm(dim=-1) <= self.options.merge_origin_distance)
                & ((ray[a] * ray[b]).sum(-1) >= self.options.merge_ray_cosine)
                & (sim >= self.options.merge_feature_cosine)
            )
            order = sim.masked_fill(~ok, -float("inf")).argsort(descending=True)
            order = order[ok[order]][: self.options.merge_candidates]
            pairs = torch.stack((ids[a[order]], ids[b[order]]), 1)

        if len(pairs):
            a, b = pairs[:, 0], pairs[:, 1]
            pose = torch.linalg.solve(bank.cameras[a].float(), bank.cameras[b].float()).flatten(1).to(bank.features)
            inputs = torch.cat((bank.features[a], bank.features[b], pose), 1)
            scores = self.merge_score(inputs).flatten()
            ranked = scores.detach().argsort(descending=True)
            compact = torch.cat(
                (
                    pairs[ranked].detach(),
                    (scores[ranked].detach() > 0).to(pairs.dtype)[:, None],
                    torch.arange(len(ranked), device=pairs.device, dtype=pairs.dtype)[:, None],
                ),
                1,
            ).cpu()
            chosen, chosen_ranks = [], []
            for left, right, positive, rank_position in compact.tolist():
                if not positive or left in used or right in used:
                    continue
                chosen.append((left, right))
                used.update((left, right))
                chosen_ranks.append(rank_position)
                if len(chosen) >= deficit:
                    break
            if chosen:
                chosen_pairs = torch.as_tensor(chosen, device=pairs.device, dtype=pairs.dtype)
                chosen_pos = ranked[torch.as_tensor(chosen_ranks, device=ranked.device)]
                selected_inputs = inputs[chosen_pos]
                selected_scores = scores[chosen_pos]
                merged_features = 0.5 * (bank.features[chosen_pairs[:, 0]] + bank.features[chosen_pairs[:, 1]]) + self.merge_feature(selected_inputs)
                base = bank.take(chosen_pairs[:, 0])
                merged_records = replace(
                    base,
                    features=merged_features,
                    gain=0.5 * (bank.gain[chosen_pairs[:, 0]] + bank.gain[chosen_pairs[:, 1]]) * self._gain(selected_scores),
                    values=torch.maximum(bank.values[chosen_pairs[:, 0]], bank.values[chosen_pairs[:, 1]]),
                )
                keep = torch.ones(len(bank), dtype=torch.bool, device=bank.features.device)
                keep[list(used)] = False
                bank = PatchRecords.cat((bank.take(keep), merged_records))
                merged = [merged_records]

        remaining = max(0, len(bank) + needed - capacity)
        if remaining:
            bank = bank.take(bank.values.argsort(descending=True)[: len(bank) - remaining])
        return bank, (len(merged[0]) if merged else 0)

    def _make_room(self, bank: PatchRecords, needed: int) -> tuple[PatchRecords, int]:
        active_cap = self._active_capacity()
        if active_cap < 0:
            raise ValueError(f"capacity_override must be non-negative, got {active_cap}")
        if active_cap == 0:
            return bank.take(torch.empty(0, dtype=torch.long, device=bank.features.device)), 0
        needed = min(int(needed), active_cap)
        if len(bank) + needed <= active_cap:
            return bank, 0
        if not self.options.use_coverage_novelty:
            return self._merge_and_evict(bank, needed, active_cap)
        guards = self._coverage_guards(bank, active_cap - needed)
        rest = bank
        if len(guards):
            keep = torch.ones(len(bank), dtype=torch.bool, device=bank.features.device)
            keep[guards] = False
            rest = bank.take(keep.nonzero().flatten())
        remaining, merged = self._merge_and_evict(rest, needed, active_cap - len(guards))
        return (PatchRecords.cat((bank.take(guards), remaining)) if len(guards) else remaining), merged

    def _crop_patches(self, images: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        n, channels, _, width = images.shape
        p = self.config.patch_size
        rows = xy[:, 0].long()[:, None, None] * p + torch.arange(p, device=images.device)[None, :, None]
        cols = xy[:, 1].long()[:, None, None] * p + torch.arange(p, device=images.device)[None, None, :]
        linear = (rows * width + cols).reshape(n, 1, p * p).expand(-1, channels, -1)
        return images.reshape(n, channels, -1).gather(2, linear).reshape(n, channels, p, p)

    @torch.no_grad()
    def _refresh_values(self, state: MemRAEState) -> PatchRecords:
        bank = state.bank
        if not len(bank) or not self.options.value_checks:
            return bank
        values = bank.values.clone()
        count = min(self.options.value_checks, len(bank))
        indices = (torch.arange(count, device=bank.features.device) + state.step) % len(bank)
        pred = self.backbone.decode(
            state.w.expand(count, -1, -1),
            bank.cameras[indices, None],
            bank.intrinsics[indices, None],
            state.anchor.expand(count, -1, -1),
        )[:, 0]
        crop = self._crop_patches(pred, bank.xy[indices])
        valid = bank.valid_pixels[indices].float()
        error = ((crop - bank.rgb[indices].float() / 255.0).abs() * valid).sum((1, 2, 3)) / (valid.sum((1, 2, 3)) * 3).clamp_min(1.0)
        mu = self.options.value_ema
        values[indices] = mu * values[indices] + (1.0 - mu) * error
        return replace(bank, values=values)

    def _assemble_context(
        self,
        recent: tuple[PatchRecords, ...],
        bank_state: MemRAEState,
        c2w: torch.Tensor,
        *,
        use_long_bank: bool,
    ) -> tuple[PatchRecords, PatchRecords]:
        short = PatchRecords.cat(recent[-self.options.recent_frames :])
        recalled = (
            self._recall(bank_state, c2w, short)
            if use_long_bank
            else short.take(torch.empty(0, device=c2w.device, dtype=torch.long))
        )
        refs = PatchRecords.cat((short, recalled))
        budget = min(len(recent), self.options.reference_frames) * self.config.patches
        if len(refs) < budget:
            pool = PatchRecords.cat(tuple(reversed(recent)))
            extra = (~torch.isin(self._ids(pool), self._ids(refs))).nonzero().flatten()[: budget - len(refs)]
            refs = PatchRecords.cat((refs, pool.take(extra)))
        if len(refs) != budget or len(self._ids(refs).unique()) != len(refs):
            raise RuntimeError("Invalid reference budget or duplicate source patches")
        return refs, recalled

    def _prepare_nonadmit_observation(
        self,
        features: torch.Tensor,
        rgb: torch.Tensor,
        c2w: torch.Tensor,
        K: torch.Tensor,
        state: MemRAEState,
        valid_mask: torch.Tensor | None = None,
        *,
        assemble_references: bool = True,
        use_long_bank: bool = True,
    ) -> dict:
        candidate = from_frame(features, rgb, c2w, K, state.step, valid_mask)
        recent = (*state.recent, candidate)[-self.options.reference_frames :]
        threshold = (
            torch.quantile(state.surprise_history, self.options.surprise_quantile)
            if state.surprise_history.numel()
            else candidate.features.new_tensor(float("inf"))
        )
        surprise = candidate.features.new_zeros((len(candidate),), dtype=torch.float32)
        empty = candidate.take(torch.empty(0, device=features.device, dtype=torch.long))
        if not assemble_references:
            return dict(
                refs=empty,
                candidate=candidate,
                surprise=surprise,
                threshold=threshold.detach(),
                state=state,
                refreshed=state,
                recalled=empty,
                recent=recent,
                admit=False,
            )
        refs, recalled = self._assemble_context(recent, state, c2w, use_long_bank=use_long_bank)
        return dict(
            refs=refs,
            candidate=candidate,
            surprise=surprise,
            threshold=threshold.detach(),
            state=state,
            refreshed=state,
            recalled=recalled,
            recent=recent,
            admit=False,
        )

    def _prepare_observation(
        self,
        features: torch.Tensor,
        rgb: torch.Tensor,
        c2w: torch.Tensor,
        K: torch.Tensor,
        state: MemRAEState,
        valid_mask: torch.Tensor | None = None,
        *,
        prediction: torch.Tensor | None = None,
        refreshed_bank: PatchRecords | None = None,
        assemble_references: bool = True,
        use_long_bank: bool = True,
    ) -> dict:
        admit = use_long_bank and should_admit(state.step, self.options.admission_interval)
        if not admit:
            return self._prepare_nonadmit_observation(
                features,
                rgb,
                c2w,
                K,
                state,
                valid_mask,
                assemble_references=assemble_references,
                use_long_bank=use_long_bank,
            )
        candidate = from_frame(features, rgb, c2w, K, state.step, valid_mask)
        p = self.config.patch_size
        with torch.no_grad():
            pred = prediction if prediction is not None else self.backbone.decode(state.w, c2w[:, None], K[:, None], state.anchor)[:, 0]
            error = (pred.float() - rgb.float()).abs().mean(1, keepdim=True)
            error = error.unfold(2, p, p).unfold(3, p, p).reshape(-1, p, p)
            valid = candidate.valid_pixels[:, 0].float()
            surprise = (error * valid).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1.0)
            threshold = (
                torch.quantile(state.surprise_history, self.options.surprise_quantile)
                if state.surprise_history.numel()
                else surprise.new_tensor(float("inf"))
            )
        candidate = replace(candidate, values=surprise.detach())
        recent = (*state.recent, candidate)[-self.options.reference_frames :]
        refreshed_val = self._refresh_values(state) if refreshed_bank is None else refreshed_bank
        refreshed = replace(state, bank=refreshed_val)
        if not assemble_references:
            empty = candidate.take(torch.empty(0, device=features.device, dtype=torch.long))
            return dict(
                refs=empty,
                candidate=candidate,
                surprise=surprise,
                threshold=threshold,
                state=state,
                refreshed=refreshed,
                recalled=empty,
                recent=recent,
                admit=True,
            )

        refs, recalled = self._assemble_context(recent, refreshed, c2w, use_long_bank=use_long_bank)
        return dict(
            refs=refs,
            candidate=candidate,
            surprise=surprise,
            threshold=threshold,
            state=state,
            refreshed=refreshed,
            recalled=recalled,
            recent=recent,
            admit=True,
        )

    def _finish_observation(self, prepared: dict, w: torch.Tensor) -> tuple[MemRAEState, dict]:
        refs, candidate, surprise, threshold, state, refreshed, recalled, recent, admit = (
            prepared[k]
            for k in ("refs", "candidate", "surprise", "threshold", "state", "refreshed", "recalled", "recent", "admit")
        )
        if not admit:
            return MemRAEState(w, state.anchor, state.bank, recent, state.step + 1, state.surprise_history), dict(
                writes=0,
                merged=0,
                recalled=len(recalled),
                references=len(refs),
                threshold=threshold.detach(),
                surprise=surprise,
                mean_novelty=0.0,
            )

        base_in = torch.cat(
            (candidate.features, state.w.mean(1).expand(len(candidate), -1), surprise[:, None].to(candidate.features)),
            dim=1,
        ).to(self.write_score[0].weight.dtype)
        logits = self.write_score(base_in).flatten()
        valid_patch = candidate.valid_pixels.flatten(1).any(1)
        active_cap = self._active_capacity()
        base_max = int(self.options.max_writes)

        if self.options.use_coverage_novelty:
            novelty = self._compute_coverage_novelty(candidate, refreshed.bank, state.anchor)
            cov_bonus = self.coverage_alpha.float() * novelty + self.coverage_mlp(novelty[:, None]).flatten().float()
            logits = logits.float() + cov_bonus
            surp_gate = threshold if torch.isfinite(threshold) else (surprise.median() if len(surprise) else threshold)
            eligible = ((surprise > threshold) | ((novelty > 0.35) & (surprise >= 0.5 * surp_gate))) & (logits.detach() > 0) & valid_patch
            if state.step == 0:
                eligible = valid_patch
            if state.step > 0 and active_cap > 0 and len(refreshed.bank) >= active_cap // 2 and active_cap < int(self.options.capacity):
                scaled_max = max(1, int(round(base_max * (active_cap / max(1, int(self.options.capacity))))))
                max_writes = min(base_max, active_cap, scaled_max)
            else:
                max_writes = min(base_max, active_cap)
            choices = eligible.nonzero().flatten()
            choices = choices[logits[choices].detach().argsort(descending=True)[:max_writes]]
            incoming = candidate.take(choices)
            keep_scale = 1.0 + self.coverage_keep.detach().clamp(0.0, 1.0) * novelty[choices].detach()
            incoming = replace(
                incoming,
                gain=incoming.gain * self._gain(logits[choices]),
                values=incoming.values * keep_scale,
            )
            mean_nov = float(novelty[choices].mean().item()) if len(choices) else 0.0
        else:
            eligible = (surprise > threshold) & (logits.detach() > 0) & valid_patch
            if state.step == 0:
                eligible = valid_patch
            max_writes = max(0, min(base_max, active_cap))
            choices = eligible.nonzero().flatten()
            choices = choices[logits[choices].detach().argsort(descending=True)[:max_writes]]
            incoming = candidate.take(choices)
            incoming = replace(incoming, gain=incoming.gain * self._gain(logits[choices]))
            mean_nov = 0.0

        bank, merged = self._make_room(refreshed.bank, len(incoming))
        bank = PatchRecords.cat((bank, incoming))
        history = torch.cat((state.surprise_history, surprise.detach()))[-self.options.surprise_window :]
        new_state = MemRAEState(w, state.anchor, bank, recent, state.step + 1, history)
        return new_state, dict(
            writes=len(incoming),
            merged=merged,
            recalled=len(recalled),
            references=len(refs),
            threshold=threshold.detach(),
            surprise=surprise,
            mean_novelty=mean_nov,
        )

    def observe(
        self,
        features: torch.Tensor,
        rgb: torch.Tensor,
        c2w: torch.Tensor,
        K: torch.Tensor,
        state: MemRAEState,
        valid_mask: torch.Tensor | None = None,
        *,
        update_neck: bool | None = None,
        use_short_state: bool = True,
        use_long_bank: bool = True,
    ) -> tuple[MemRAEState, dict]:
        """Assimilate one observation frame; updates W_t at block boundaries unless overridden (Eqs. 10, 18)."""
        do_update = ((state.step + 1) % self.options.block_size == 0) if update_neck is None else bool(update_neck)
        prepared = self._prepare_observation(
            features,
            rgb,
            c2w,
            K,
            state,
            valid_mask,
            assemble_references=do_update,
            use_long_bank=use_long_bank,
        )
        if not do_update:
            return self._finish_observation(prepared, state.w)
        refs = prepared["refs"]
        w_in = state.w if use_short_state else self.backbone.neck.latent_tokens.to(device=state.w.device, dtype=state.w.dtype).clone()
        metadata = compact_metadata(refs)

        def encode(w, feat, gain, anchor):
            return encode_patches(self.backbone, replace(metadata, features=feat, gain=gain), anchor, w)

        if self.options.checkpoint_neck and torch.is_grad_enabled():
            w = checkpoint(encode, w_in, refs.features, refs.gain, state.anchor, use_reentrant=False)
        else:
            w = encode(w_in, refs.features, refs.gain, state.anchor)
        return self._finish_observation(prepared, w)

    def observe_batch(
        self,
        features: torch.Tensor,
        rgb: torch.Tensor,
        c2w: torch.Tensor,
        K: torch.Tensor,
        states: list[MemRAEState],
        *,
        update_neck: bool = True,
        decoder_provider=None,
        use_short_state: bool = True,
        use_long_bank: bool = True,
    ) -> tuple[list[MemRAEState], list[dict]]:
        """Chronological observation across B time-aligned streams; skips pre-update decode off admission steps."""
        b = len(states)
        if b < 1 or features.shape[0] != b or len({s.step for s in states}) != 1:
            raise ValueError("Batched states must be nonempty and time-aligned")

        admit = use_long_bank and should_admit(states[0].step, self.options.admission_interval)
        if admit:
            with torch.no_grad():
                requests = [(s.w, c2w[i : i + 1, None], K[i : i + 1, None], s.anchor) for i, s in enumerate(states)]
                checks = []
                if self.options.value_checks:
                    for member, state in enumerate(states):
                        for j in range(min(self.options.value_checks, len(state.bank))):
                            index = (state.step + j) % len(state.bank)
                            checks.append((member, index))
                            requests.append((state.w, state.bank.cameras[index : index + 1, None], state.bank.intrinsics[index : index + 1, None], state.anchor))
                if decoder_provider is None:
                    predicted = self.backbone.decode(*(torch.cat([r[j] for r in requests], 0) for j in range(4)))[:, 0]
                else:
                    source_ids = torch.stack([states[m].bank.frame_ids[j] for m, j in checks]).detach().cpu().tolist() if checks else []
                    keys = [(i, s.step) for i, s in enumerate(states)] + [(m, int(src)) for (m, _), src in zip(checks, source_ids)]
                    predicted = decoder_provider(requests, keys)

                values = [s.bank.values.clone() for s in states]
                if checks:
                    check_xy = torch.stack([states[m].bank.xy[i] for m, i in checks]).to(predicted.device)
                    crops = self._crop_patches(predicted[b:], check_xy)
                    valid = torch.stack([states[m].bank.valid_pixels[i] for m, i in checks]).to(predicted.device).float()
                    rgb_check = torch.stack([states[m].bank.rgb[i] for m, i in checks]).to(predicted.device).float()
                    errors = ((crops - rgb_check / 255.0).abs() * valid).sum((1, 2, 3)) / (valid.sum((1, 2, 3)) * 3).clamp_min(1.0)
                    mu = self.options.value_ema
                    for check, (member, index) in zip(errors, checks):
                        values[member][index] = mu * values[member][index] + (1.0 - mu) * check

            prepared = [
                self._prepare_observation(
                    features[i : i + 1],
                    rgb[i : i + 1],
                    c2w[i : i + 1],
                    K[i : i + 1],
                    state,
                    prediction=predicted[i : i + 1],
                    refreshed_bank=replace(state.bank, values=values[i]),
                    assemble_references=update_neck,
                    use_long_bank=use_long_bank,
                )
                for i, state in enumerate(states)
            ]
        else:
            prepared = [
                self._prepare_nonadmit_observation(
                    features[i : i + 1],
                    rgb[i : i + 1],
                    c2w[i : i + 1],
                    K[i : i + 1],
                    state,
                    assemble_references=update_neck,
                    use_long_bank=use_long_bank,
                )
                for i, state in enumerate(states)
            ]

        if not update_neck:
            results = [self._finish_observation(item, state.w) for item, state in zip(prepared, states)]
            return [x[0] for x in results], [x[1] for x in results]

        refs = tuple(x["refs"] for x in prepared)
        if len({len(x) for x in refs}) != 1:
            raise ValueError("Unequal context lengths in time-aligned batch")
        if use_short_state:
            initial = torch.cat([s.w for s in states], 0)
        else:
            initial = self.backbone.neck.latent_tokens.to(device=states[0].w.device, dtype=states[0].w.dtype).expand(b, -1, -1).clone()
        anchors = torch.cat([s.anchor for s in states], 0)
        features_ref = torch.stack([r.features for r in refs], 0)
        gain_ref = torch.stack([r.gain for r in refs], 0)
        metadata = tuple(compact_metadata(r) for r in refs)

        def encode(w, feat_ref, g_ref, anc):
            records = tuple(replace(r, features=feat_ref[i], gain=g_ref[i]) for i, r in enumerate(metadata))
            return encode_patches_batch(self.backbone, records, anc, w)

        if self.options.checkpoint_neck and torch.is_grad_enabled():
            updated = checkpoint(encode, initial, features_ref, gain_ref, anchors, use_reentrant=False)
        else:
            updated = encode(initial, features_ref, gain_ref, anchors)
        results = [self._finish_observation(item, updated[i : i + 1]) for i, item in enumerate(prepared)]
        return [x[0] for x in results], [x[1] for x in results]

    def query(self, state: MemRAEState, c2w: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
        """Render novel views strictly from W_t without touching the bank (Eq. 11)."""
        return self.backbone.decode(state.w, c2w, K, state.anchor)
