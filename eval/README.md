# PulseCraft Evaluation

Scripts and notebook for reproducing the evaluation results from the paper.

## Contents

| File | Description |
|:---|:---|
| `evaluate.py` | Main evaluation script that runs the demo pipeline across keywords, platforms, and seeds |
| `dataset_stats.py` | TrendPost-100K dataset statistics (paper reference values or from a real data file) |
| `pulsecraft_evaluation.ipynb` | Google Colab notebook with interactive analysis and visualizations |
| `results.json` | Latest evaluation output |

## Quick Start

```bash
# From the repo root:

# Run full evaluation (5 seeds, all metrics)
python -m eval.evaluate

# Custom seed count and output path
python -m eval.evaluate --seeds 3 --output eval/results.json

# Print paper reference dataset statistics
python -m eval.dataset_stats

# Compute statistics from a real data file
python -m eval.dataset_stats --data /path/to/trendpost100k.csv --json stats.json
```

### Google Colab

Open `pulsecraft_evaluation.ipynb` in [Google Colab](https://colab.research.google.com/) for an interactive walkthrough that covers model inspection, metric computation, re-ranking analysis, and paper table reproduction.

## Requirements

- Python 3.10+
- `numpy`, `scipy`, `Pillow`
- `torch` (for full model-based evaluation; the standalone demo scoring runs without it)

## What the Evaluation Covers

### `evaluate.py`

- **Pipeline PES and TR** across 10 keywords x 5 platforms x N seeds with 95% confidence intervals (t-distribution)
- **K-sweep**: candidate count K in {1, 2, 4, 8, 16}, measuring PES gain vs. wall time
- **Re-ranking gain**: best-of-K vs. mean candidate score
- **Cross-seed stability**: standard deviation across seeds per configuration
- **Paper reference data**: ablation study (Table 3), trend freshness decay (0h/6h/24h), and baseline comparisons (Table 1)

### `dataset_stats.py`

- **Paper reference mode** (no `--data` flag): prints all statistics from the paper
  - 142K collected, 42K excluded (BM25 threshold 2.0, 29.6% exclusion rate)
  - Platform distribution: Twitter 28.4%, Instagram 24.3%, Reddit 21.8%, TikTok 14.7%, LinkedIn 10.8%
  - 4,218 unique keywords across 7 topic categories
  - Per-platform median engagement (likes, comments)
- **Data file mode** (`--data path`): computes statistics from CSV or JSON-lines
  - Platform distribution and percentages
  - Per-platform engagement (median, mean, log(1+x) aggregate)
  - BM25 score distribution and below-threshold count
  - Topic category breakdown
  - Temporal range
  - JSON export with `--json`

## Output Format

`results.json` contains:

```
{
  "overall":         { mean_pes, ci95_pes, mean_tr, ci95_tr, cross_seed_std, platform_results, per_keyword },
  "k_sweep":         { "1": { mean_pes, ci95_pes }, "2": ..., "4": ..., "8": ..., "16": ... },
  "reranking":       { mean_gain, std_gain, max_gain, min_gain, details },
  "paper_baselines": { pulsecraft, sdxl_gpt4o, canva_ai, caption_llm, dalle3_llama3 },
  "ablation":        [ { config, pes, clip_s }, ... ],
  "freshness":       { "0": 6.91, "6": 6.18, "24": 5.52 },
  "meta":            { seeds, elapsed_seconds }
}
```

## Latest Results

| Metric | Value |
|:---|:---|
| **PES** | 8.99 ± 0.17 (95% CI) |
| **TR** | 0.655 ± 0.024 (95% CI) |
| Cross-seed σ | 0.0000 |
| Re-ranking gain | 0.550 |

**Per-platform PES:**

| Platform | PES | ±CI |
|:---|:---:|:---:|
| Twitter | 8.73 | 0.43 |
| Instagram | 9.20 | 0.40 |
| Reddit | 8.83 | 0.43 |
| TikTok | 9.28 | 0.38 |
| LinkedIn | 8.93 | 0.43 |
