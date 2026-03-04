"""
Visualization utilities for the PulseCraft demo.

Provides engagement dashboards, trend embedding plots, and post preview
rendering.
"""

from __future__ import annotations

import io
from typing import Optional

import numpy as np
from PIL import Image

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def plot_engagement_dashboard(
    scores: list[float],
    labels: list[str],
    best_idx: int = 0,
    figsize: tuple[int, int] = (6, 3),
) -> Image.Image:
    """
    Bar chart of candidate engagement scores with the best highlighted.
    """
    if not HAS_MPL:
        return Image.new("RGB", (600, 300), (30, 30, 30))

    fig, ax = plt.subplots(figsize=figsize, facecolor="#1e1e2e")
    ax.set_facecolor("#1e1e2e")

    colors = ["#45475a"] * len(scores)
    colors[best_idx] = "#89b4fa"

    bars = ax.barh(labels, scores, color=colors, edgecolor="#585b70", height=0.6)
    ax.set_xlim(0, max(scores) * 1.3)
    ax.set_xlabel("Predicted Engagement Score", color="#cdd6f4", fontsize=10)
    ax.tick_params(colors="#cdd6f4", labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("#585b70")
    ax.spines["left"].set_color("#585b70")

    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
            f"{score:.2f}", va="center", color="#cdd6f4", fontsize=9,
        )

    ax.set_title("Candidate Re-Ranking (EPN)", color="white", fontsize=11, pad=10)
    fig.tight_layout()
    return _fig_to_pil(fig)


def plot_trend_embedding(
    keyword: str,
    scores: dict[str, float],
    is_trending: bool = False,
    figsize: tuple[int, int] = (5, 3),
) -> Image.Image:
    """
    Radar chart visualizing real trend signal dimensions from live data.
    """
    if not HAS_MPL:
        return Image.new("RGB", (500, 300), (30, 30, 30))

    categories = ["Popularity", "Velocity", "Context\nRichness", "News\nCoverage", "Search\nVolume"]
    values = [
        scores.get("popularity", 0),
        scores.get("velocity", 0),
        scores.get("context_richness", 0),
        scores.get("news_coverage", 0),
        scores.get("search_volume", 0),
    ]
    values.append(values[0])

    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles.append(angles[0])

    fig, ax = plt.subplots(figsize=figsize, subplot_kw={"projection": "polar"}, facecolor="#1e1e2e")
    ax.set_facecolor("#1e1e2e")
    ax.plot(angles, values, "o-", color="#89b4fa", linewidth=2)
    ax.fill(angles, values, alpha=0.25, color="#89b4fa")
    ax.set_thetagrids(
        [a * 180 / np.pi for a in angles[:-1]], categories,
        color="#cdd6f4", fontsize=8,
    )
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], color="#585b70", fontsize=6)
    ax.grid(color="#45475a", linewidth=0.5)

    status = "TRENDING" if is_trending else "Not trending"
    color = "#a6e3a1" if is_trending else "#f38ba8"
    ax.set_title(f"#{keyword}  [{status}]", color=color, fontsize=11, pad=15)
    fig.tight_layout()
    return _fig_to_pil(fig)


def render_post_preview(
    image: Optional[Image.Image],
    caption: str,
    hashtags: list[str],
    platform: str,
    engagement_score: float,
    figsize: tuple[int, int] = (5, 7),
) -> Image.Image:
    """
    Render a social-media-post-style preview combining image, caption,
    hashtags, and engagement score.
    """
    if not HAS_MPL:
        return image or Image.new("RGB", (500, 700), (30, 30, 30))

    fig, axes = plt.subplots(
        2, 1, figsize=figsize, facecolor="#1e1e2e",
        gridspec_kw={"height_ratios": [3, 1]},
    )

    # Top: image
    ax_img = axes[0]
    if image is not None:
        ax_img.imshow(image)
    else:
        ax_img.set_facecolor("#313244")
    ax_img.axis("off")

    # Bottom: text
    ax_txt = axes[1]
    ax_txt.set_facecolor("#1e1e2e")
    ax_txt.axis("off")

    platform_icons = {
        "twitter": "𝕏", "instagram": "📷", "reddit": "🔗",
        "tiktok": "🎵", "linkedin": "💼",
    }
    icon = platform_icons.get(platform, "📱")

    text_block = f"{icon}  {platform.capitalize()}  |  Engagement: {engagement_score:.2f}\n\n"
    text_block += caption[:200] + "\n\n"
    text_block += " ".join(hashtags)

    ax_txt.text(
        0.05, 0.95, text_block,
        transform=ax_txt.transAxes,
        va="top", ha="left",
        color="#cdd6f4", fontsize=9,
        wrap=True,
        family="monospace",
    )

    fig.tight_layout(pad=0.5)
    return _fig_to_pil(fig)


def _fig_to_pil(fig) -> Image.Image:
    """Convert a matplotlib figure to PIL Image."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()
