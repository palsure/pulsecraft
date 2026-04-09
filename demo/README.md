# PulseCraft Demo

Interactive demo for PulseCraft: Real-Time Trend-Aware Multimodal Content Generation for Social Media Engagement.

## Docker (recommended)

Build and run with one command:

```bash
docker compose up pulsecraft
```

Open http://localhost:7860 in your browser.

To stop:

```bash
docker compose down
```

For GPU mode (requires NVIDIA Container Toolkit):

```bash
docker compose --profile gpu up pulsecraft-gpu
```

## Local Setup (without Docker)

```bash
pip install -r requirements.txt
python app.py
```

Opens at http://localhost:7860.

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `DEVICE` | `cpu` | Set to `cuda` for GPU image generation |
| `HOST` | `0.0.0.0` | Host to bind |
| `PORT` | `7860` | Port to bind |

## Tabs

Trend-to-Post: Enter a trend keyword, set popularity/context/platform. Get an optimized post (image, caption, hashtags) with engagement scoring.

Platform Comparison: Run one trend across all five platforms (Twitter, Instagram, Reddit, TikTok, LinkedIn). Compare styles and scores.

Engagement Explorer: Generate multiple candidates. See how the EPN re-ranks them by predicted engagement.

Trend Signal Analyzer: Enter any keyword to check its live Google Trends status. View signal dimensions (popularity, velocity, context richness, news coverage, search volume) as a radar chart.

About: Architecture overview, deployment info, and paper links.

## GPU vs CPU

With GPU: Loads SDXL for real image generation. Needs about 12 GB VRAM.

Without GPU (default): Styled placeholder images and template captions keep the UI working.

Set the DEVICE environment variable:

```bash
export DEVICE=cuda
python app.py
```

Or in Docker, the GPU profile handles this.

## Provenance Metadata

Every generated post includes a `provenance` field with C2PA-style metadata: generator name, `ai_generated` flag, trend keyword, source platform, and UTC timestamp. This makes AI-generated content traceable and supports responsible deployment.

## Files

```
demo/
  app.py                  FastAPI backend + JSON API endpoints
  Dockerfile              Container image definition
  docker-compose.yml      CPU and GPU service definitions
  .dockerignore           Files excluded from Docker build
  static/
    index.html            Single-page frontend (Tailwind CSS + Alpine.js)
    favicon.svg           Browser tab icon
  model/
    __init__.py
    trend_encoder.py       Trend Encoder module
    engagement.py          Engagement Prediction Network (EPN)
    pipeline.py            Full PulseCraft pipeline
  utils/
    __init__.py
    live_trends.py         Google Trends RSS feed integration
    visualization.py       Dashboards, radar charts, post previews
  requirements.txt
  README.md
```

## Mermaid Diagrams

Architecture diagrams live in ../diagrams/ as .mmd files. Render them with any mermaid viewer (VS Code extension, mermaid.live, or GitHub preview).

- architecture.mmd: Full system architecture
- pipeline_flow.mmd: Step-by-step inference flow
- training_flow.mmd: Training loss structure
- trend_encoder.mmd: Trend Encoder detail
- epn_reranking.mmd: EPN candidate re-ranking
