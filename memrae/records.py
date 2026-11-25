"""Sparse patch records stored in the long-term bank and recent buffer (Eq. 2)."""
from __future__ import annotations

from dataclasses import dataclass, fields
import torch


@dataclass(frozen=True)
class PatchRecords:
    """Unbatched sparse patch records retaining original grid coordinates (row, col).

    Source RGB and validity masks are retained strictly for bounded source-view
    utility refreshes; held-out query RGB never enters this container.
    """

    features: torch.Tensor      # [M, d_e]
    cameras: torch.Tensor       # [M, 4, 4]
    intrinsics: torch.Tensor    # [M, 3, 3]
    xy: torch.Tensor            # [M, 2] (row, col)
    frame_ids: torch.Tensor     # [M]
    patch_ids: torch.Tensor     # [M]
    rgb: torch.Tensor           # [M, 3, p, p], uint8
    valid_pixels: torch.Tensor  # [M, 1, p, p], bool
    gain: torch.Tensor          # [M], straight-through gain (forward == 1)
    values: torch.Tensor        # [M], scalar utility proxy

    def __len__(self) -> int:
        return self.features.shape[0]

    def take(self, index: torch.Tensor) -> "PatchRecords":
        return type(self)(**{f.name: getattr(self, f.name)[index] for f in fields(self)})

    @classmethod
    def cat(cls, records) -> "PatchRecords":
        items = tuple(records)
        if not items:
            raise ValueError("PatchRecords.cat requires at least one item")
        return cls(**{f.name: torch.cat([getattr(x, f.name) for x in items], 0) for f in fields(cls)})
