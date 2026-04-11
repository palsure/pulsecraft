"""
Trend Encoder for PulseCraft.

Converts raw trend signals (keyword, popularity score, context snippet,
platform, velocity) into a fixed-dimensional trend embedding that
conditions downstream image and text generation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class TrendSignal:
    """Raw trend signal from a social platform."""

    keyword: str
    popularity: float = 0.0
    context: str = ""
    platform: str = "twitter"
    velocity: float = 0.0

    @property
    def display(self) -> str:
        return f"#{self.keyword} ({self.platform}, pop={self.popularity:.1f}, vel={self.velocity:.1f})"


PLATFORM_INDEX = {
    "twitter": 0,
    "instagram": 1,
    "reddit": 2,
    "tiktok": 3,
    "linkedin": 4,
}


class TrendEncoder(nn.Module):
    """
    Encodes a TrendSignal into a trend embedding.

    In the full system, the semantic component uses a frozen Sentence-T5
    encoder.  For the demo we use a lightweight character-level hash
    embedding so the module runs without downloading large models.
    """

    def __init__(self, dim: int = 768, num_platforms: int = 5):
        super().__init__()
        self.dim = dim
        self.num_platforms = num_platforms

        # Semantic branch (stand-in for frozen Sentence-T5)
        self.text_proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        # Metadata branch
        self.meta_proj = nn.Sequential(
            nn.Linear(num_platforms + 2, dim),  # one-hot platform + score + velocity
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def _text_to_vec(self, text: str) -> torch.Tensor:
        """Deterministic pseudo-embedding from text (demo stand-in)."""
        gen = torch.Generator().manual_seed(hash(text) % (2**31))
        return torch.randn(self.dim, generator=gen)

    def forward(self, signal: TrendSignal) -> torch.Tensor:
        """
        Encode a single trend signal.

        Returns:
            (1, dim) trend embedding tensor.
        """
        sem_text = f"{signal.keyword} {signal.context}"
        h_sem = self._text_to_vec(sem_text).unsqueeze(0)
        h_sem = self.text_proj(h_sem)

        platform_oh = torch.zeros(self.num_platforms)
        platform_oh[PLATFORM_INDEX.get(signal.platform, 0)] = 1.0
        meta_vec = torch.cat([
            platform_oh,
            torch.tensor([signal.popularity, signal.velocity]),
        ]).unsqueeze(0)
        h_meta = self.meta_proj(meta_vec)

        return h_sem + h_meta  # (1, dim)
