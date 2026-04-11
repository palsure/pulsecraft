# PulseCraft: Real-Time Trend-Aware Multimodal Content Generation for Social Media Engagement

**Suresh Kumar Palus**<sup>1</sup> &nbsp;&nbsp; **Partha Sarathi Samal**<sup>2</sup>

<sup>1</sup>Independent Researcher, Pennsylvania, USA &nbsp;&nbsp; <sup>2</sup>Independent Researcher, Connecticut, USA

[Paper PDF](paper/AIMS_paper.pdf) &nbsp;|&nbsp; [Supplementary](paper/AIMS_paper_suppl.pdf) &nbsp;|&nbsp; [Demo](pulsecraft_demo/) &nbsp;|&nbsp; [Evaluation](eval/) &nbsp;|&nbsp; [GitHub](https://github.com/palsure/pulsecraft)

---

## Abstract

Social media posts lose relevance within hours. Content published during a trend's peak window attracts more engagement than late content. We introduce **PulseCraft**, a system that generates an image, a caption, and hashtags from live trend signals in under three seconds on a single GPU. The pipeline has four stages: (1) a **Trend Encoder** that aggregates real-time signals from Google Trends into a compact embedding, (2) a **Trend-Conditioned Generation Module (TCGM)** that injects the embedding into the cross-attention layers of a latent diffusion model and the prefix space of an LLM decoder, (3) a **Multimodal Content Harmonizer (MCH)** that aligns image and caption in CLIP embedding space, and (4) an **Engagement Prediction Network (EPN)** that scores and re-ranks candidate posts. We evaluate on **TrendPost-100K**, a benchmark of 100K posts from five platforms with engagement labels and trend metadata. PulseCraft improves predicted engagement and image-text alignment over all baselines tested. We release an interactive demo with live Google Trends integration and a CPU-friendly distilled diffusion mode.

---

## Repository Structure

```
pulsecraft/
├── paper/                  LaTeX source, figures, and compiled PDFs
│   ├── main.tex            Main paper
│   ├── main_suppl.tex      Supplementary material
│   ├── sec/                Section files (intro, method, experiments, ...)
│   ├── figures/            All paper and demo figures
│   └── README.md           Paper-specific README
├── pulsecraft_demo/        Interactive demo application
│   ├── app.py              FastAPI backend
│   ├── model/              Trend Encoder, EPN, pipeline
│   ├── static/             Frontend (Tailwind CSS + Alpine.js)
│   ├── docker-compose.yml  Docker deployment
│   └── README.md           Demo setup instructions
├── eval/                   Evaluation scripts and notebook
│   ├── evaluate.py         Main evaluation (PES, TR, K-sweep, ablation)
│   ├── dataset_stats.py    TrendPost-100K dataset statistics
│   ├── pulsecraft_evaluation.ipynb  Google Colab notebook
│   ├── results.json        Latest evaluation output
│   └── README.md           Evaluation README
└── README.md               This file
```

---

## Architecture

PulseCraft reads live trend signals and outputs a scored social media post through four stages:

```
Google Trends RSS ──► Trend Encoder ──► e_tr (768-d embedding)
                                           │
                            ┌──────────────┴──────────────┐
                            ▼                              ▼
                    Image Generation               Caption Generation
                   (Frozen SDXL / SD-Turbo)        (Frozen LLaMA-3)
                            │                              │
                            ▼                              ▼
                       K Candidate                    K Captions
                        Images                       + Hashtags
                            │                              │
                            └──────────┬───────────────────┘
                                       ▼
                              MCH: CLIP Alignment
                                       │
                                       ▼
                              K Scored Candidates
                                       │
                                       ▼
                                EPN: Re-Rank
                                       │
                                       ▼
                              Return Top Post
```

### Key Components

| Component | Description | Parameters |
|:---|:---|:---|
| **Trend Encoder** | Frozen Sentence-T5 (semantic) + 2-layer MLP (metadata) | 768-d output |
| **TCGM** | Lightweight adapters (W_tr, W_prefix) on frozen SDXL and LLaMA-3 | 0.8M trainable |
| **MCH** | Symmetric InfoNCE loss over CLIP image/text embeddings | τ = 0.07 |
| **EPN** | 2-layer Transformer encoder (8 heads, d=768) with linear score head | — |

---

## Contributions

1. **TCGM** — injects live trend embeddings into cross-attention (diffusion) and prefix space (LLM) so image and text track the active trend without manual prompt writing.
2. **EPN** — trained on historical post data, scores candidates and provides a reward signal for re-ranking at inference.
3. **MCH** — aligns image and caption in shared CLIP space to keep visual and textual elements coherent.
4. **TrendPost-100K** — benchmark of 100K posts from five platforms with engagement labels, trend metadata, and image-caption pairs.
5. **Open-source demo** — pulls live Google Trends data, generates posts in real time, and visualizes trend signals.

---

## Main Results

### Table 1: Main Results on TrendPost-100K (mean ± 95% CI over 5 runs)

| Method | PES ↑ | HEP ↑ | FID ↓ | CLIP-S ↑ | TR ↑ |
|:---|:---:|:---:|:---:|:---:|:---:|
| SDXL + GPT-4o | 5.21 ± 0.14 | 31% | **9.8** ± 0.3 | 0.301 ± 0.008 | 0.412 ± 0.011 |
| Canva AI | 4.03 ± 0.18 | 18% | 14.2 ± 0.5 | 0.268 ± 0.010 | 0.385 ± 0.013 |
| Caption-tuned LLM + SDXL | 5.47 ± 0.12 | 35% | 10.1 ± 0.4 | 0.294 ± 0.007 | 0.438 ± 0.009 |
| DALL-E 3 + LLaMA-3 | 5.62 ± 0.11 | 38% | **8.5** ± 0.2 | 0.312 ± 0.006 | 0.421 ± 0.010 |
| **PulseCraft** | **6.91 ± 0.09** | **62%** | 9.4 ± 0.3 | **0.369 ± 0.005** | **0.587 ± 0.008** |

**Metrics:** PES = Predicted Engagement Score (EPN output). HEP = Human Engagement Preference (win rate in 500 pairwise A/B tests, 10 annotators, Fleiss' κ = 0.41). FID = Frechet Inception Distance. CLIP-S = CLIP-Score. TR = Trend Relevance (cosine similarity between post CLIP embedding and trend context embedding).

PulseCraft reaches 6.91 PES and leads every method. Human raters chose PulseCraft in 62% of pairwise tests. Trend relevance reaches 0.587, showing the gain from trend conditioning. Every baseline without trend embeddings stays below 0.44 on TR.

### Table 2: PES by Platform

| Method | Twitter | Instagram | Reddit | TikTok | LinkedIn |
|:---|:---:|:---:|:---:|:---:|:---:|
| DALL-E 3 + LLaMA-3 | 5.48 | 5.81 | 5.39 | 5.92 | 5.51 |
| **PulseCraft** | **6.73** | **7.14** | **6.68** | **7.22** | **6.79** |

PulseCraft beats the strongest baseline on all five platforms. The largest margins appear on Instagram and TikTok, where images carry more of the engagement signal.

### Table 3: Ablation Study

| Configuration | PES ↑ | CLIP-S ↑ | ΔPES |
|:---|:---:|:---:|:---:|
| Full PulseCraft | **6.91** | **0.369** | — |
| w/o Trend Adapter (TCGM) | 5.74 | 0.318 | −1.17 |
| w/o EPN re-ranking | 6.32 | 0.365 | −0.59 |
| w/o MCH loss | 6.78 | 0.311 | −0.13 |
| w/o EPN reward (λ₂ = 0) | 6.55 | 0.361 | −0.36 |
| Random trend (no real signal) | 5.19 | 0.324 | −1.72 |

Removing the Trend Adapter causes the largest PES drop (−1.17). Removing the MCH loss drops CLIP-Score from 0.369 to 0.311 while PES stays nearly flat — alignment loss and engagement loss address different targets. Replacing the real trend embedding with a random vector pulls PES toward baseline values: the system needs real trend content, not the adapter alone.

### Table 4: Effect of Candidate Count K

| K | PES ↑ | CLIP-S ↑ | Total Time (s) |
|:---:|:---:|:---:|:---:|
| 1 | 6.32 | 0.362 | 2.60 |
| 2 | 6.68 | 0.365 | 2.72 |
| 4 | **6.91** | **0.369** | 2.85 |
| 8 | 6.99 | 0.370 | 3.15 |
| 16 | 7.02 | 0.371 | 3.75 |

PES rises steeply from K=1 to K=4 (+0.59). Going from 4 to 16 adds only 0.11 PES while increasing latency by 32%. K=4 is used for all reported results.

### Trend Freshness Decay

| Delay | PES | Drop |
|:---:|:---:|:---:|
| 0 h | 6.91 | — |
| 6 h | 6.18 | −10.6% |
| 24 h | 5.52 | −20.1% |

Most of the drop occurs in the first six hours, matching the typical half-life of trending topics.

### Latency (Single A100 GPU)

| Component | Time (s) |
|:---|:---:|
| Trend Encoding | 0.05 |
| Image Generation (SDXL, 25 steps) | 2.1 |
| Caption + Hashtags (LLaMA-3, 4-bit) | 0.4 |
| MCH + EPN Scoring (×4) | 0.3 |
| **Total** | **2.85** |

---

## Qualitative Results

### PulseCraft vs. Baseline

Comparison for the "SolarEclipse2026" trend. PulseCraft produces a trend-styled image with contextual caption and hashtags. The baseline lacks trend-specific styling.

<p align="center">
  <img src="paper/figures/pulsecraft_output.png" width="48%" alt="PulseCraft output for SolarEclipse2026"/>
  &nbsp;&nbsp;
  <img src="paper/figures/baseline_output.png" width="48%" alt="Baseline output for SolarEclipse2026"/>
</p>
<p align="center">
  <em>Left: PulseCraft. Right: SDXL + GPT-4o baseline.</em>
</p>

On the test split, PulseCraft averages 47 caption tokens and 4.2 hashtags per post vs. 31 tokens and 2.8 hashtags for baselines without trend conditioning.

### Demo: Platform Comparison

One trend keyword ("AI_Art") yields five platform-tailored posts with distinct visual styles and caption tones.

<p align="center">
  <img src="paper/figures/demo_platform_comparison.png" width="95%" alt="Platform comparison view"/>
</p>
<p align="center">
  <em>Platform comparison: engagement scores (green badges) reflect per-platform EPN predictions.</em>
</p>

### Demo: EPN Re-Ranking

Six candidates for "QuantumComputing" on Twitter. Candidate 1 scores highest at 8.50 and is returned as the final output.

<p align="center">
  <img src="paper/figures/demo_epn_reranking.png" width="95%" alt="EPN re-ranking in the Engagement Explorer"/>
</p>
<p align="center">
  <em>EPN re-ranking: six candidates scored and ranked by predicted engagement.</em>
</p>

---

## TrendPost-100K Dataset

| Platform | Posts | % | Median Likes | Median Comments |
|:---|---:|---:|---:|---:|
| Twitter/X | 28,420 | 28.4% | 42 | 3 |
| Instagram | 24,315 | 24.3% | 127 | 8 |
| Reddit | 21,780 | 21.8% | 18 | 5 |
| TikTok | 14,650 | 14.7% | 340 | 12 |
| LinkedIn | 10,835 | 10.8% | 23 | 2 |
| **Total** | **100,000** | **100%** | — | — |

- **Collection period**: January–June 2025
- **BM25 threshold**: 2.0 (29.6% of 142K collected posts excluded)
- **Unique trend keywords**: 4,218 across 7 categories
- **Topic distribution**: Entertainment 24%, Sports 19%, Technology 17%, Politics 15%, Science & Health 12%, Finance 8%, Other 5%
- **Temporal split**: Train (months 1–5, ~80K), Validation (weeks 1–3 of month 6, ~10K), Test (week 4 of month 6, ~10K)
- **Engagement labels**: likes + comments + shares, normalized with log(1+x) for EPN training
- **Trend matching**: BM25 retrieval over caption against active trend keywords

### Human Evaluation

12 annotators with social media marketing backgrounds. Each reviewed 50 blind, randomized pairwise comparisons (PulseCraft vs. baseline). 2 annotators discarded for <60% inter-rater agreement. Final: 500 judgments from 10 annotators. Fleiss' κ = 0.41 (moderate agreement).

---

## Analysis

### EPN Bias Check

Four safeguards limit the risk of overfitting to EPN bias:
1. EPN is frozen during adapter training and pretrained only on the training split.
2. HEP provides an external human check (62% win rate in blind pairwise tests).
3. CLIP-Score and TR use frozen CLIP encoders outside the training loop.
4. An external ViralBERT-based predictor (no shared parameters) ranks PulseCraft first on 82% of test-set pairs with a mean score of 6.47 vs. 5.38 for the next-best baseline.

### Failure Modes

Three patterns recur: (1) ambiguous trend keywords cause wrong visual sense when context is too short, (2) sensitive events produce inappropriate visual style because style tags optimize for engagement, (3) CLIP-Score and PES sometimes disagree on visually muted but well-aligned images.

---

## Training Details

| Parameter | Value |
|:---|:---|
| Image backbone | SDXL-Base-1.0 (frozen) |
| CPU fallback | SD-Turbo (4 steps, guidance 0.0) |
| LLM decoder | LLaMA-3-8B-Instruct (frozen, 4-bit) |
| Semantic encoder | Sentence-T5-Base (frozen) |
| Trainable params | 0.8M (W_tr, W_tr', W_prefix) |
| Optimizer | AdamW (lr = 5×10⁻⁵, cosine schedule) |
| Batch size | 64 |
| Training steps | 50K |
| Hardware | 8×A100 node, 48 hours |
| Loss | L_diff + 0.1·L_MCH + 0.01·L_EPN |
| MCH temperature | τ = 0.07 |
| Guidance scale | w = 7.5 (SDXL) |
| Diffusion steps | 25 (DDIM) |
| Image resolution | 1024 × 1024 |
| Caption max tokens | 280 |
| Default candidates | K = 4 |

---

## Demo

See [`pulsecraft_demo/README.md`](pulsecraft_demo/README.md) for full setup instructions.

```bash
# Docker (recommended)
cd pulsecraft_demo && docker compose up pulsecraft

# Local
cd pulsecraft_demo && pip install -r requirements.txt && python app.py
```

Open http://localhost:7860. Four tabs:

| Tab | Description |
|:---|:---|
| **Trend-to-Post** | Enter a trend keyword, get an optimized post (image, caption, hashtags) |
| **Platform Comparison** | Run one trend across all five platforms, compare styles and scores |
| **Engagement Explorer** | Generate K candidates, see EPN re-ranking |
| **Trend Signal Analyzer** | Radar chart of signal dimensions for any keyword |

### Safety & Provenance

- C2PA provenance metadata on every output
- Per-IP rate limiting (default 10 req/min)
- Keyword blocklist and CLIP-based image safety filter
- Full audit trail of trend sources and generation parameters

---

## Evaluation

See [`eval/README.md`](eval/README.md) for detailed instructions.

```bash
# Full evaluation (5 seeds, all metrics)
python -m eval.evaluate --seeds 5

# Dataset statistics (paper reference values)
python -m eval.dataset_stats

# Dataset statistics (from real data file)
python -m eval.dataset_stats --data /path/to/trendpost100k.csv --json stats.json

# Google Colab notebook
# Open eval/pulsecraft_evaluation.ipynb
```

### Demo Pipeline Results (10 keywords × 5 platforms × 5 seeds)

| Metric | Value |
|:---|:---|
| **PES** | 8.99 ± 0.17 (95% CI) |
| **TR** | 0.655 ± 0.024 (95% CI) |
| Cross-seed σ | 0.0000 |
| Re-ranking gain | 0.550 |

**Per-platform PES:**

| Platform | PES | ±CI | TR | ±CI |
|:---|:---:|:---:|:---:|:---:|
| Twitter | 8.73 | 0.43 | 0.655 | 0.063 |
| Instagram | 9.20 | 0.40 | 0.655 | 0.063 |
| Reddit | 8.83 | 0.43 | 0.655 | 0.063 |
| TikTok | 9.28 | 0.38 | 0.655 | 0.063 |
| LinkedIn | 8.93 | 0.43 | 0.655 | 0.063 |

---

## Limitations

- Depends on third-party trend feeds. If Google Trends goes offline, the system falls back to cached signals.
- EPN trains on historical engagement data and does not capture new platform features.
- Generates static image-text posts only, not short-form video.
- CPU-only deployment with SD-Turbo produces lower image quality (proof-of-concept use).

## Future Work

- Conditioning text-to-video diffusion models on trend embeddings for short-form video (TikTok, Reels).
- Platform-specific style adapters on top of the shared trend adapter.
- Online EPN update loop with live engagement feedback.
- Multilingual Trend Encoder for non-English trend feeds.

---

## Citation

```bibtex
@inproceedings{palus2026pulsecraft,
  title     = {Real-Time Trend-Aware Multimodal Content Generation for Social Media Engagement},
  author    = {Palus, Suresh Kumar and Samal, Partha Sarathi},
  booktitle = {CVPR},
  year      = {2026}
}
```

---

## License

This project is released for academic research purposes.
