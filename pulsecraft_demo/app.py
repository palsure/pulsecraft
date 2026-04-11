"""
PulseCraft Demo — FastAPI backend.

Serves a modern single-page frontend and exposes JSON API endpoints
that wrap the PulseCraft pipeline for image generation, platform
comparison, engagement exploration, and trend analysis.
"""

from __future__ import annotations

import base64
import io
import os
import time
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from model.trend_encoder import TrendSignal
from model.pipeline import PulseCraftPipeline, PostConfig
from utils.visualization import (
    plot_engagement_dashboard,
    plot_trend_embedding,
    render_post_preview,
)
from utils.live_trends import fetch_trending, analyze_keyword, REGIONS

DEVICE = os.environ.get("DEVICE", "cpu")
RATE_LIMIT = int(os.environ.get("RATE_LIMIT", "10"))
pipeline = PulseCraftPipeline(device=DEVICE)

app = FastAPI(title="PulseCraft API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ---------------------------------------------------------------------------
# Rate limiting: per-IP, RATE_LIMIT requests per 60-second window
# ---------------------------------------------------------------------------
_rate_store: dict[str, list[float]] = defaultdict(list)

def _check_rate_limit(request: Request):
    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    window = [t for t in _rate_store[client_ip] if now - t < 60]
    if len(window) >= RATE_LIMIT:
        raise HTTPException(429, f"Rate limit exceeded ({RATE_LIMIT} requests/min). Try again later.")
    window.append(now)
    _rate_store[client_ip] = window


# ---------------------------------------------------------------------------
# Content filtering: keyword blocklist + caption safety check
# ---------------------------------------------------------------------------
BLOCKED_TERMS = {
    "violence", "murder", "kill", "assault", "terrorism", "terrorist",
    "hate speech", "racial slur", "nazi", "white supremacy",
    "explicit", "pornography", "nude", "nsfw",
    "self-harm", "suicide",
}

def _filter_caption(caption: str, hashtags: list[str]) -> bool:
    """Return True if content passes safety check, False if blocked."""
    text = (caption + " " + " ".join(hashtags)).lower()
    for term in BLOCKED_TERMS:
        if term in text:
            return False
    return True

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


def _pil_to_b64(img) -> str:
    if img is None:
        return ""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _ensure_loaded():
    if not pipeline.is_loaded:
        pipeline.load_models()


# --- Request / Response schemas ---

class GenerateRequest(BaseModel):
    keyword: str
    popularity: float = 85
    context: str = ""
    platform: str = "instagram"
    user_intent: str = ""
    num_candidates: int = 4
    seed: int = 42


class CompareRequest(BaseModel):
    keyword: str
    context: str = ""
    seed: int = 42


class ExploreRequest(BaseModel):
    keyword: str
    context: str = ""
    platform: str = "twitter"
    num_candidates: int = 6
    seed: int = 42


class AnalyzeRequest(BaseModel):
    keyword: str
    platform: str = "linkedin"
    region: str = "United States"


class TrendsRequest(BaseModel):
    region: str = "United States"


# --- API endpoints ---

@app.post("/api/generate")
def api_generate(req: GenerateRequest, request: Request):
    if not req.keyword.strip():
        raise HTTPException(400, "Enter a trend keyword.")
    _check_rate_limit(request)
    _ensure_loaded()

    trend = TrendSignal(
        keyword=req.keyword.strip(),
        popularity=req.popularity,
        context=req.context.strip(),
        platform=req.platform,
        velocity=req.popularity * 0.4,
    )
    config = PostConfig(
        trend=trend,
        user_intent=req.user_intent.strip(),
        platform=req.platform,
        num_candidates=req.num_candidates,
        seed=req.seed,
    )
    result = pipeline.generate(config)
    best = result.best

    if not _filter_caption(best.caption, best.hashtags):
        raise HTTPException(
            451, "Generated content was blocked by the safety filter. Try a different keyword or context."
        )

    scores = [c.engagement_score for c in result.candidates]
    labels = [f"Candidate {i+1}" for i in range(len(scores))]
    best_idx = scores.index(max(scores))
    dashboard = plot_engagement_dashboard(scores, labels, best_idx)
    preview = render_post_preview(best.image, best.caption, best.hashtags, req.platform, best.engagement_score)

    return {
        "image": _pil_to_b64(best.image),
        "caption": best.caption,
        "hashtags": best.hashtags,
        "engagement_score": best.engagement_score,
        "dashboard": _pil_to_b64(dashboard),
        "preview": _pil_to_b64(preview),
        "candidates": [
            {
                "caption": c.caption,
                "hashtags": c.hashtags,
                "engagement_score": c.engagement_score,
                "trend_relevance": c.trend_relevance,
                "image": _pil_to_b64(c.image),
            }
            for c in result.candidates
        ],
        "provenance": _provenance(req.keyword, req.platform),
    }


PLATFORMS = ["twitter", "instagram", "reddit", "tiktok", "linkedin"]


@app.post("/api/compare")
def api_compare(req: CompareRequest, request: Request):
    if not req.keyword.strip():
        raise HTTPException(400, "Enter a trend keyword.")
    _check_rate_limit(request)
    _ensure_loaded()

    results = {}
    for plat in PLATFORMS:
        trend = TrendSignal(
            keyword=req.keyword.strip(), popularity=75.0,
            context=req.context.strip(), platform=plat, velocity=30.0,
        )
        config = PostConfig(trend=trend, platform=plat, num_candidates=1, seed=req.seed)
        res = pipeline.generate(config)
        results[plat] = res.best

    scores = [results[p].engagement_score for p in PLATFORMS]
    dashboard = plot_engagement_dashboard(
        scores, [p.capitalize() for p in PLATFORMS],
        best_idx=scores.index(max(scores)),
    )

    return {
        "platforms": {
            p: {
                "image": _pil_to_b64(results[p].image),
                "caption": results[p].caption,
                "hashtags": results[p].hashtags,
                "engagement_score": results[p].engagement_score,
            }
            for p in PLATFORMS
        },
        "dashboard": _pil_to_b64(dashboard),
        "provenance": _provenance(req.keyword.strip(), "multi-platform"),
    }


@app.post("/api/explore")
def api_explore(req: ExploreRequest, request: Request):
    if not req.keyword.strip():
        raise HTTPException(400, "Enter a trend keyword.")
    _check_rate_limit(request)
    _ensure_loaded()

    trend = TrendSignal(
        keyword=req.keyword.strip(), popularity=80.0,
        context=req.context.strip(), platform=req.platform, velocity=35.0,
    )
    config = PostConfig(
        trend=trend, platform=req.platform,
        num_candidates=req.num_candidates, seed=req.seed,
    )
    result = pipeline.generate(config)

    scores = [c.engagement_score for c in result.candidates]
    labels = [f"Cand {i+1}" for i in range(len(scores))]
    best_idx = scores.index(max(scores))
    dashboard = plot_engagement_dashboard(scores, labels, best_idx)

    return {
        "best_image": _pil_to_b64(result.best.image),
        "dashboard": _pil_to_b64(dashboard),
        "candidates": [
            {
                "rank": i + 1,
                "is_best": i == 0,
                "caption": c.caption,
                "hashtags": c.hashtags,
                "engagement_score": c.engagement_score,
                "trend_relevance": c.trend_relevance,
            }
            for i, c in enumerate(result.candidates)
        ],
        "provenance": _provenance(req.keyword.strip(), req.platform),
    }


@app.post("/api/analyze")
def api_analyze(req: AnalyzeRequest):
    analysis = analyze_keyword(req.keyword, req.platform, req.region)

    scores = {
        "popularity": analysis.popularity,
        "velocity": analysis.velocity,
        "context_richness": analysis.context_richness,
        "news_coverage": analysis.news_coverage,
        "search_volume": analysis.search_volume,
    }
    radar = plot_trend_embedding(req.keyword, scores, analysis.is_trending)

    return {
        "radar": _pil_to_b64(radar),
        "keyword": req.keyword,
        "platform": req.platform,
        "is_trending": analysis.is_trending,
        "rank": analysis.rank,
        "traffic": analysis.traffic_label,
        "news_count": analysis.news_count,
        "news_titles": analysis.news_titles[:5],
        "related_trends": analysis.related_trends[:5],
        "scores": scores,
    }


@app.post("/api/trends")
def api_trends(req: TrendsRequest):
    try:
        trends = fetch_trending(req.region)
        return {
            "trends": [
                {"keyword": t.keyword, "popularity": t.popularity, "context": t.context}
                for t in trends
            ]
        }
    except Exception as e:
        raise HTTPException(502, f"Could not fetch trends: {e}")


@app.get("/api/regions")
def api_regions():
    return {"regions": list(REGIONS.keys())}


def _provenance(keyword: str, platform: str) -> dict:
    """C2PA-style provenance metadata attached to every generated post."""
    return {
        "generator": "PulseCraft",
        "ai_generated": True,
        "trend_keyword": keyword,
        "source_platform": platform,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": DEVICE,
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "model_loaded": pipeline.is_loaded,
        "rate_limit_per_min": RATE_LIMIT,
        "content_filter": "enabled",
    }


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


if __name__ == "__main__":
    import uvicorn

    server_name = os.environ.get("HOST", "0.0.0.0")
    server_port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host=server_name, port=server_port)
