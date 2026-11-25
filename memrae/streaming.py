"""Bounded block-boundary streaming inference runner with admission-aligned cache priming."""
from __future__ import annotations

from typing import Any
import torch

from .memory import MemRAE, MemRAEState, should_admit


class BlockPredictionCache:
    """Block-local frozen-decoder prediction cache avoiding duplicate pre-update decodes."""

    def __init__(self, decoder) -> None:
        self.decoder = decoder
        self.images: dict[tuple[int, int], torch.Tensor] = {}

    def reset(self) -> None:
        self.images.clear()

    @torch.no_grad()
    def __call__(self, requests: list[tuple], keys: list[tuple[int, int]]) -> torch.Tensor:
        if len(requests) != len(keys):
            raise ValueError("Mismatched decoder request/key counts")
        missing: dict[tuple[int, int], tuple] = {}
        for key, req in zip(keys, requests):
            if key not in self.images and key not in missing:
                missing[key] = req
        if missing:
            items = list(missing.items())
            output = self.decoder(*(torch.cat([r[j] for _, r in items], 0) for j in range(4)))[:, 0]
            for i, (key, _) in enumerate(items):
                self.images[key] = output[i : i + 1]
        return torch.cat([self.images[k] for k in keys], 0)


@torch.no_grad()
def prime_block_predictions(
    provider: BlockPredictionCache,
    states: list[MemRAEState],
    cameras: torch.Tensor,
    intrinsics: torch.Tensor,
    admission_interval: int = 8,
) -> None:
    """Batch-decode only admission-interval frames in the upcoming block from pre-block W_t."""
    should_admit(0, admission_interval)
    provider.reset()
    requests, keys = [], []
    for member, state in enumerate(states):
        for offset in range(cameras.shape[1]):
            if not should_admit(int(state.step) + offset, admission_interval):
                continue
            requests.append(
                (
                    state.w,
                    cameras[member : member + 1, offset : offset + 1].to(state.w.device),
                    intrinsics[member : member + 1, offset : offset + 1].to(state.w.device),
                    state.anchor,
                )
            )
            keys.append((member, int(state.step) + offset))
    if not requests:
        return
    device = states[0].w.device
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        provider(requests, keys)


class StreamingBlockRunner:
    """Streaming block inference wrapper around MemRAE and frozen DINOv3."""

    def __init__(
        self,
        memory: MemRAE,
        encoder: Any,
        *,
        block_size: int | None = None,
        encoder_chunk: int = 8,
        use_short_state: bool = True,
        use_long_bank: bool = True,
    ) -> None:
        self.memory = memory
        self.encoder = encoder
        self.block_size = int(block_size or memory.options.block_size)
        self.encoder_chunk = int(encoder_chunk)
        self.use_short_state = bool(use_short_state)
        self.use_long_bank = bool(use_long_bank)
        self.device = next(memory.parameters()).device

        self.memory.eval()
        self.encoder.eval()
        for mod in (self.memory, self.encoder):
            for p in mod.parameters():
                p.requires_grad_(False)
        self.reset()

    def reset(self) -> None:
        self._state: MemRAEState | None = None
        self._buffer: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._ready = False

    @property
    def state(self) -> MemRAEState:
        if self._state is None:
            raise RuntimeError("No observations ingested yet")
        return self._state

    @property
    def ready(self) -> bool:
        return self._ready

    @torch.no_grad()
    def _encode_block(self, images: list[torch.Tensor]) -> list[torch.Tensor]:
        out = []
        for start in range(0, len(images), self.encoder_chunk):
            batch = torch.cat(images[start : start + self.encoder_chunk], 0).to(self.device)
            encoded = self.encoder(batch[:, None])
            out.extend(encoded.detach().unbind(0))
        return out

    @torch.no_grad()
    def ingest(self, rgb: torch.Tensor, pose: torch.Tensor, K: torch.Tensor) -> bool:
        """Buffer one observation [1, 3, H, W]; flush block and return True at block boundaries."""
        if rgb.shape[0] != 1 or pose.shape[0] != 1 or K.shape[0] != 1:
            raise ValueError("StreamingBlockRunner expects batch size 1 per observation")
        rgb, pose, K = rgb.to(self.device), pose.to(self.device), K.to(self.device)
        if self._state is None:
            self._state = self.memory.initial_state(1, self.device, rgb.dtype, pose.detach().clone())
        self._ready = False
        self._buffer.append((rgb, pose, K))
        if len(self._buffer) < self.block_size:
            return False

        features = self._encode_block([item[0] for item in self._buffer])
        provider = BlockPredictionCache(self.memory.backbone.decode)
        states = [self._state]
        if self.use_long_bank:
            block_poses = torch.cat([item[1] for item in self._buffer], 0).unsqueeze(0)
            block_Ks = torch.cat([item[2] for item in self._buffer], 0).unsqueeze(0)
            prime_block_predictions(
                provider,
                states,
                block_poses,
                block_Ks,
                admission_interval=self.memory.options.admission_interval,
            )
        for idx, (obs_rgb, obs_pose, obs_K) in enumerate(self._buffer):
            is_boundary = idx == self.block_size - 1
            states, _ = self.memory.observe_batch(
                features[idx][None],
                obs_rgb,
                obs_pose,
                obs_K,
                states,
                update_neck=is_boundary,
                decoder_provider=provider,
                use_short_state=self.use_short_state,
                use_long_bank=self.use_long_bank,
            )
        provider.reset()
        self._state = states[0]
        self._buffer.clear()
        self._ready = True
        return True

    @torch.no_grad()
    def query(self, target_c2w: torch.Tensor, target_K: torch.Tensor) -> torch.Tensor:
        """Render novel views from W_t alone after a completed block."""
        if not self._ready or self._state is None:
            raise RuntimeError("Queries are valid only after completing a block")
        return self.memory.query(self._state, target_c2w.to(self.device), target_K.to(self.device))
