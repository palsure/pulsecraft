"""
Engagement Prediction Network (EPN) for PulseCraft.

A lightweight Transformer that scores a candidate post (image + caption +
trend embedding + platform) and predicts engagement.  Used for re-ranking
candidates at inference time.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class EngagementPredictionNetwork(nn.Module):
    """
    Simplified EPN for the demo.

    In the full system this operates on CLIP image/text embeddings.
    Here we accept pre-computed feature vectors or generate synthetic
    scores for demonstration.
    """

    def __init__(
        self,
        dim: int = 768,
        num_heads: int = 8,
        num_layers: int = 2,
        num_platforms: int = 5,
    ):
        super().__init__()
        self.dim = dim
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.platform_embed = nn.Embedding(num_platforms, dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * 4,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 1),
        )

    def forward(
        self,
        image_emb: torch.Tensor,
        text_emb: torch.Tensor,
        trend_emb: torch.Tensor,
        platform_idx: int = 0,
    ) -> torch.Tensor:
        """
        Predict engagement score.

        Args:
            image_emb: (1, dim) CLIP image embedding.
            text_emb: (1, dim) CLIP text embedding.
            trend_emb: (1, dim) trend embedding.
            platform_idx: platform integer index.
        Returns:
            Scalar engagement score.
        """
        p_emb = self.platform_embed(
            torch.tensor([platform_idx])
        ).unsqueeze(0)  # (1, 1, dim)

        seq = torch.cat(
            [self.cls_token, image_emb.unsqueeze(1), text_emb.unsqueeze(1),
             trend_emb.unsqueeze(1), p_emb],
            dim=1,
        )  # (1, 5, dim)

        encoded = self.encoder(seq)
        cls_out = encoded[:, 0, :]  # CLS token
        return self.head(cls_out).squeeze(-1)

    @staticmethod
    def demo_score(keyword: str, platform: str, has_image: bool) -> float:
        """
        Deterministic demo engagement score based on keyword heuristics.
        Returns a value roughly in [3.0, 9.0].
        """
        base = 5.0
        base += len(keyword) * 0.05
        base += hash(keyword) % 20 * 0.1
        if has_image:
            base += 1.2
        platform_boost = {
            "instagram": 0.8,
            "tiktok": 0.9,
            "twitter": 0.3,
            "reddit": 0.4,
            "linkedin": 0.5,
        }
        base += platform_boost.get(platform, 0.3)
        return round(min(max(base, 3.0), 9.5), 2)
