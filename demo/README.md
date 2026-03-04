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
| `GRADIO_SERVER_NAME` | `0.0.0.0` | Host to bind |
| `GRADIO_SERVER_PORT` | `7860` | Port to bind |

## Tabs

Trend-to-Post: Enter a trend keyword, set popularity/context/platform. Get an optimized post (image, caption, hashtags) with engagement scoring.

Platform Comparison: Run one trend across all five platforms (Twitter, Instagram, Reddit, TikTok, LinkedIn). Compare styles and scores.

Engagement Explorer: Generate multiple candidates. See how the EPN re-ranks them by predicted engagement.

Trend Signal Analyzer: View the trend embedding dimensions (popularity, velocity, keyword length, context richness, platform) as a radar chart.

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

## Files

```
demo/
  app.py                  Gradio UI (5 tabs)
  Dockerfile              Container image definition
  docker-compose.yml      CPU and GPU service definitions
  .dockerignore           Files excluded from Docker build
  static/
    favicon.svg           Browser tab icon
  model/
    __init__.py
    trend_encoder.py       Trend Encoder module
    engagement.py          Engagement Prediction Network (EPN)
    pipeline.py            Full PulseCraft pipeline
  utils/
    __init__.py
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
