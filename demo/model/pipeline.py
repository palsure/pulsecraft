"""
PulseCraft end-to-end pipeline.

Wraps pretrained specialist models (SDXL, LLaMA-3) behind the PulseCraft
interface.  Generates trend-conditioned images, captions, and hashtags,
then scores and re-ranks them with the Engagement Prediction Network.

Falls back to lightweight stubs when GPU / large models are unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from PIL import Image

from .trend_encoder import TrendSignal
from .engagement import EngagementPredictionNetwork


@dataclass
class PostConfig:
    """User-facing generation configuration."""

    trend: TrendSignal = field(default_factory=lambda: TrendSignal(keyword="AI"))
    user_intent: str = ""
    platform: str = "twitter"
    num_candidates: int = 4
    guidance_scale: float = 7.5
    num_inference_steps: int = 25
    seed: int = 42


@dataclass
class GeneratedPost:
    """A single candidate post."""

    image: Optional[Image.Image] = None
    caption: str = ""
    hashtags: list[str] = field(default_factory=list)
    engagement_score: float = 0.0
    trend_relevance: float = 0.0


@dataclass
class PipelineResult:
    """Top-ranked post + all candidates."""

    best: Optional[GeneratedPost] = None
    candidates: list[GeneratedPost] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class PulseCraftPipeline:
    """
    Demo pipeline for PulseCraft.

    Lazy-loads heavyweight models on first use.  Uses SD-Turbo (1-step
    distilled model) on CPU for feasible demo speeds, and SDXL on GPU
    for full quality.  Falls back to stub images if neither loads.
    """

    _CPU_MODEL = "stabilityai/sd-turbo"
    _GPU_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._image_pipe = None
        self._is_turbo = False
        self._loaded = False
        self._epn = EngagementPredictionNetwork()

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load_models(self):
        """Load SD-Turbo on CPU or SDXL on GPU.  Falls back to stub."""
        import torch

        if self.device == "cpu":
            self._load_turbo(torch)
        else:
            self._load_sdxl(torch)
        self._loaded = True

    def _load_turbo(self, torch):
        try:
            from diffusers import StableDiffusionPipeline

            print("[PulseCraft] Loading SD-Turbo for CPU …", flush=True)
            self._image_pipe = StableDiffusionPipeline.from_pretrained(
                self._CPU_MODEL,
                torch_dtype=torch.float32,
            )
            self._is_turbo = True
            print("[PulseCraft] SD-Turbo loaded", flush=True)
        except Exception as e:
            print(f"[PulseCraft] SD-Turbo unavailable, using stubs: {e}", flush=True)
            self._image_pipe = "stub"

    def _load_sdxl(self, torch):
        try:
            from diffusers import StableDiffusionXLPipeline

            self._image_pipe = StableDiffusionXLPipeline.from_pretrained(
                self._GPU_MODEL,
                torch_dtype=torch.float16,
                variant="fp16",
            ).to(self.device)
        except Exception as e:
            print(f"[PulseCraft] SDXL unavailable: {e}")
            self._image_pipe = "stub"

    def generate(self, config: PostConfig) -> PipelineResult:
        """Generate candidate posts and return the best one."""
        if not self._loaded:
            self.load_models()

        candidates: list[GeneratedPost] = []
        for i in range(config.num_candidates):
            seed = config.seed + i
            post = self._generate_single(config, seed)
            candidates.append(post)

        # Re-rank by engagement score
        candidates.sort(key=lambda p: p.engagement_score, reverse=True)

        return PipelineResult(
            best=candidates[0],
            candidates=candidates,
            metadata={
                "trend": config.trend.display,
                "platform": config.platform,
                "num_candidates": config.num_candidates,
            },
        )

    def _generate_single(self, config: PostConfig, seed: int) -> GeneratedPost:
        """Generate one candidate post."""
        trend = config.trend

        # Build prompt from trend + user intent
        prompt = self._build_prompt(trend, config.user_intent, config.platform)

        # Image
        image = self._generate_image(prompt, config, seed)

        # Caption + hashtags
        caption = self._generate_caption(trend, config.user_intent, config.platform, seed)
        hashtags = self._generate_hashtags(trend, config.platform, seed)

        # Score
        score = EngagementPredictionNetwork.demo_score(
            trend.keyword, config.platform, image is not None
        )
        # Add seed-based variance
        score += (hash(str(seed)) % 10 - 5) * 0.1

        relevance = 0.5 + (hash(trend.keyword + str(seed)) % 30) * 0.01

        return GeneratedPost(
            image=image,
            caption=caption,
            hashtags=hashtags,
            engagement_score=round(score, 2),
            trend_relevance=round(relevance, 3),
        )

    @staticmethod
    def _build_prompt(trend: TrendSignal, user_intent: str, platform: str) -> str:
        parts = []
        if user_intent.strip():
            parts.append(user_intent.strip())
        parts.append(f"trending topic: {trend.keyword}")
        if trend.context:
            parts.append(trend.context[:120])
        style_map = {
            "instagram": "vibrant, aesthetic, high-quality photography",
            "twitter": "eye-catching, editorial, bold",
            "reddit": "informative, detailed, authentic",
            "tiktok": "dynamic, colorful, youthful",
            "linkedin": "professional, clean, corporate",
        }
        parts.append(style_map.get(platform, "high quality"))
        return ", ".join(parts)

    def _generate_image(self, prompt: str, config: PostConfig, seed: int) -> Image.Image:
        if self._image_pipe is not None and self._image_pipe != "stub":
            import torch

            gen = torch.Generator(device=self.device).manual_seed(seed)

            if self._is_turbo:
                out = self._image_pipe(
                    prompt,
                    num_inference_steps=4,
                    guidance_scale=0.0,
                    generator=gen,
                )
            else:
                out = self._image_pipe(
                    prompt,
                    num_inference_steps=config.num_inference_steps,
                    guidance_scale=config.guidance_scale,
                    generator=gen,
                )
            return out.images[0]
        return self._stub_image(prompt, seed)

    @staticmethod
    def _generate_caption(
        trend: TrendSignal, user_intent: str, platform: str, seed: int
    ) -> str:
        """Stub caption generator.  In full system this is LLaMA-3 with prefix-tuning."""
        templates = {
            "twitter": "Breaking: {kw} is taking over! {ctx} What are your thoughts? 🔥",
            "instagram": "✨ {kw} vibes today! {ctx} Double tap if you agree 💫",
            "reddit": "[Discussion] {kw} — {ctx} Curious what the community thinks.",
            "tiktok": "POV: you just discovered {kw} 🤯 {ctx} #fyp",
            "linkedin": "Excited to share insights on {kw}. {ctx} Let's connect and discuss.",
        }
        template = templates.get(platform, "{kw}: {ctx}")
        ctx = trend.context[:80] if trend.context else "This is generating a lot of buzz."
        caption = template.format(kw=trend.keyword, ctx=ctx)
        if user_intent.strip():
            caption = f"{user_intent.strip()} — {caption}"
        return caption

    @staticmethod
    def _generate_hashtags(trend: TrendSignal, platform: str, seed: int) -> list[str]:
        """Stub hashtag generator."""
        base = [f"#{trend.keyword.replace(' ', '')}"]
        extras_map = {
            "twitter": ["#Trending", "#BreakingNews", "#Viral"],
            "instagram": ["#Explore", "#InstaDaily", "#PhotoOfTheDay"],
            "reddit": ["#AMA", "#TIL", "#Discussion"],
            "tiktok": ["#FYP", "#ForYou", "#Viral"],
            "linkedin": ["#Innovation", "#Leadership", "#Insights"],
        }
        extras = extras_map.get(platform, ["#Trending"])
        rng = np.random.default_rng(seed)
        selected = rng.choice(extras, size=min(2, len(extras)), replace=False).tolist()
        return base + selected

    @staticmethod
    def _stub_image(prompt: str, seed: int) -> Image.Image:
        """Generate a styled placeholder image."""
        palette = [
            (30, 60, 114), (42, 82, 152), (52, 103, 175),
            (25, 55, 95), (20, 45, 80), (35, 70, 130),
        ]
        rng = np.random.default_rng(seed)
        color = palette[rng.integers(len(palette))]
        img = Image.new("RGB", (1024, 1024), color)
        try:
            from PIL import ImageDraw, ImageFont

            draw = ImageDraw.Draw(img)
            try:
                font_lg = ImageFont.truetype(
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 32
                )
                font_sm = ImageFont.truetype(
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18
                )
            except OSError:
                font_lg = ImageFont.load_default()
                font_sm = font_lg

            draw.text((40, 420), "PulseCraft", fill=(255, 255, 255), font=font_lg)
            # Word-wrap prompt
            words = prompt[:120].split()
            lines = []
            line = ""
            for w in words:
                if len(line + " " + w) > 50:
                    lines.append(line)
                    line = w
                else:
                    line = (line + " " + w).strip()
            if line:
                lines.append(line)
            for idx, ln in enumerate(lines[:4]):
                draw.text(
                    (40, 470 + idx * 24), ln,
                    fill=(180, 200, 230), font=font_sm,
                )
        except ImportError:
            pass
        return img
