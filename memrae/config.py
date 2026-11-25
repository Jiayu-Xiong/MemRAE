"""Configuration dataclasses for MemRAE."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BackboneConfig:
    """Architecture configuration for the frozen encoder, neck, and decoder."""

    width: int = 768
    heads: int = 16
    neck_depth: int = 12
    decoder_depth: int = 16
    latent_tokens: int = 1024
    patch_size: int = 16
    height: int = 272
    width_pixels: int = 480
    feature_dim: int = 1024
    dinov3_layers: int = 24
    dinov3_heads: int = 16
    dinov3_last_layers: int = 7
    checkpoint_blocks: bool = False
    query_chunk_size: int = 0
    attention_backend: str = "sdpa"

    def __post_init__(self) -> None:
        if type(self.query_chunk_size) is not int or self.query_chunk_size < 0:
            raise ValueError("query_chunk_size must be a nonnegative integer")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")
        if self.height % self.patch_size or self.width_pixels % self.patch_size:
            raise ValueError("image dimensions must be divisible by patch_size")
        if self.attention_backend not in ("sdpa", "math", "flash", "efficient"):
            raise ValueError("attention_backend must be sdpa, math, flash, or efficient")

    @property
    def patches(self) -> int:
        return (self.height // self.patch_size) * (self.width_pixels // self.patch_size)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MemoryConfig:
    """Short- and long-term memory hyperparameters matching the paper defaults."""

    capacity: int = 16320
    recall: int = 2040
    recent_frames: int = 4
    reference_frames: int = 8
    block_size: int = 16
    admission_interval: int = 8
    use_coverage_novelty: bool = True
    max_writes: int = 510
    score_width: int = 64
    temperature: float = 0.5
    redundancy_weight: float = 0.5
    surprise_window: int = 128
    surprise_quantile: float = 0.8
    value_ema: float = 0.9
    value_checks: int = 1
    merge_candidates: int = 128
    merge_ray_cosine: float = 0.995
    merge_feature_cosine: float = 0.95
    merge_origin_distance: float = 0.05
    checkpoint_neck: bool = True
    selected_score_grad_only: bool = False

    def validate(self, backbone_config: BackboneConfig) -> None:
        p = backbone_config.patches
        if self.capacity < 1 or not 0 <= self.recall <= self.capacity:
            raise ValueError("Invalid patch capacity or recall budget")
        if self.recent_frames < 1 or self.reference_frames < self.recent_frames:
            raise ValueError("Invalid recent_frames / reference_frames budget")
        if self.recall != (self.reference_frames - self.recent_frames) * p:
            raise ValueError("recall + recent_frames*P must equal reference_frames*P")
        if self.block_size < self.reference_frames:
            raise ValueError("block_size must be >= reference_frames")
        if type(self.admission_interval) is not int or self.admission_interval < 1:
            raise ValueError("admission_interval must be a positive integer")
        if not 0 < self.max_writes <= min(p, self.capacity) or self.temperature <= 0:
            raise ValueError("Invalid max_writes or temperature")
        if not 0 < self.surprise_quantile < 1 or not 0 <= self.value_ema <= 1:
            raise ValueError("surprise_quantile must be in (0, 1) and value_ema in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MemRAEConfig:
    """Combined backbone and dual-memory configuration."""

    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)

    def __post_init__(self) -> None:
        self.memory.validate(self.backbone)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemRAEConfig":
        bb = BackboneConfig(**data.get("backbone", {}))
        mem = MemoryConfig(**data.get("memory", {}))
        return cls(backbone=bb, memory=mem)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "MemRAEConfig":
        import yaml

        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return {"backbone": self.backbone.to_dict(), "memory": self.memory.to_dict()}


def tiny_config(**overrides: Any) -> MemRAEConfig:
    """Compact synthetic configuration for fast CPU/GPU unit tests."""
    bb = BackboneConfig(
        width=64,
        heads=4,
        neck_depth=2,
        decoder_depth=2,
        latent_tokens=16,
        patch_size=16,
        height=32,
        width_pixels=48,
        feature_dim=64,
        dinov3_layers=8,
        dinov3_heads=4,
    )
    mem = MemoryConfig(
        capacity=24,
        recall=12,
        recent_frames=2,
        reference_frames=4,
        block_size=4,
        admission_interval=1,
        use_coverage_novelty=True,
        max_writes=6,
        score_width=16,
        surprise_window=16,
        merge_candidates=16,
        checkpoint_neck=False,
    )
    bb_fields = {k: v for k, v in overrides.items() if k in BackboneConfig.__dataclass_fields__}
    mem_fields = {k: v for k, v in overrides.items() if k in MemoryConfig.__dataclass_fields__}
    if bb_fields:
        bb = replace(bb, **bb_fields)
    if mem_fields:
        mem = replace(mem, **mem_fields)
    return MemRAEConfig(backbone=bb, memory=mem)
