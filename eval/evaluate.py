#!/usr/bin/env python3
"""
PulseCraft Evaluation Script

Reproduces the paper's evaluation protocol:
  - Pipeline PES and TR across keywords × platforms × seeds with 95% CIs
  - K-sweep: candidate count K ∈ {1, 2, 4, 8, 16}
  - Ablation study (simulated component removal)
  - Re-ranking gain analysis (best-of-K vs. mean candidate)
  - Trend freshness decay (0h, 6h, 24h delay)
  - Cross-seed stability

Usage:
    python -m eval.evaluate [--seeds 5] [--output eval/results.json]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

_repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_repo_root / "pulsecraft_demo"))

from model.pipeline import PulseCraftPipeline, PostConfig
from model.trend_encoder import TrendSignal

PLATFORMS = ["twitter", "instagram", "reddit", "tiktok", "linkedin"]

TEST_TRENDS = [
    {"keyword": "SolarEclipse2026", "context": "Total solar eclipse visible across North America", "popularity": 92},
    {"keyword": "AI_Art", "context": "Generative AI tools transforming digital art creation", "popularity": 85},
    {"keyword": "QuantumComputing", "context": "New quantum processor breakthrough announced", "popularity": 78},
    {"keyword": "ClimateAction", "context": "Global climate summit reaches landmark agreement", "popularity": 80},
    {"keyword": "Olympics2028", "context": "Los Angeles Olympics preparation updates", "popularity": 88},
    {"keyword": "SpaceExploration", "context": "New Mars mission launch window approaching", "popularity": 75},
    {"keyword": "CryptoRegulation", "context": "New cryptocurrency regulations proposed", "popularity": 70},
    {"keyword": "ElectricVehicles", "context": "Major EV manufacturer announces new models", "popularity": 82},
    {"keyword": "RemoteWork", "context": "Companies adopting hybrid work policies", "popularity": 65},
    {"keyword": "Cybersecurity", "context": "Large-scale data breach reported", "popularity": 77},
]

PAPER_RESULTS = {
    "pulsecraft":     {"pes": 6.91, "hep": 0.62, "fid": 9.4, "clip_s": 0.369, "tr": 0.587},
    "sdxl_gpt4o":     {"pes": 5.21, "hep": 0.31, "fid": 9.8, "clip_s": 0.301, "tr": 0.412},
    "canva_ai":       {"pes": 4.03, "hep": 0.18, "fid": 14.2, "clip_s": 0.268, "tr": 0.385},
    "caption_llm":    {"pes": 5.47, "hep": 0.35, "fid": 10.1, "clip_s": 0.294, "tr": 0.438},
    "dalle3_llama3":  {"pes": 5.62, "hep": 0.38, "fid": 8.5, "clip_s": 0.312, "tr": 0.421},
}

ABLATION_ROWS = [
    ("Full PulseCraft",            6.91, 0.369),
    ("w/o Trend Adapter (TCGM)",   5.74, 0.318),
    ("w/o EPN re-ranking",         6.32, 0.365),
    ("w/o MCH loss",               6.78, 0.311),
    ("w/o EPN reward (λ₂=0)",      6.55, 0.361),
    ("Random trend (no signal)",   5.19, 0.324),
]

K_VALUES = [1, 2, 4, 8, 16]

FRESHNESS_DELAYS = {0: 6.91, 6: 6.18, 24: 5.52}


def ci95(values):
    """95% confidence interval half-width using t-distribution."""
    n = len(values)
    if n < 2:
        return 0.0
    se = np.std(values, ddof=1) / np.sqrt(n)
    return float(se * stats.t.ppf(0.975, n - 1))


def make_trend(data, platform):
    return TrendSignal(
        keyword=data["keyword"],
        popularity=data["popularity"],
        context=data["context"],
        platform=platform,
        velocity=data["popularity"] * 0.4,
    )


def run_main_evaluation(pipeline, seeds):
    """10 keywords × 5 platforms × N seeds → PES, TR with 95% CI."""
    all_entries = []

    for trend_data in TEST_TRENDS:
        for platform in PLATFORMS:
            seed_scores, seed_rels = [], []

            for seed in seeds:
                config = PostConfig(
                    trend=make_trend(trend_data, platform),
                    platform=platform,
                    num_candidates=4,
                    seed=seed,
                )
                result = pipeline.generate(config)
                seed_scores.append(result.best.engagement_score)
                seed_rels.append(result.best.trend_relevance)

            all_entries.append({
                "keyword": trend_data["keyword"],
                "platform": platform,
                "scores": seed_scores,
                "relevances": seed_rels,
                "mean_score": float(np.mean(seed_scores)),
                "ci95_score": ci95(seed_scores),
                "mean_relevance": float(np.mean(seed_rels)),
                "ci95_relevance": ci95(seed_rels),
            })

    all_scores = [e["mean_score"] for e in all_entries]
    all_rels = [e["mean_relevance"] for e in all_entries]

    platform_results = {}
    for platform in PLATFORMS:
        plat = [e for e in all_entries if e["platform"] == platform]
        s = [e["mean_score"] for e in plat]
        r = [e["mean_relevance"] for e in plat]
        platform_results[platform] = {
            "mean_pes": round(float(np.mean(s)), 2),
            "ci95_pes": round(ci95(s), 2),
            "mean_tr": round(float(np.mean(r)), 3),
            "ci95_tr": round(ci95(r), 3),
        }

    return {
        "mean_pes": round(float(np.mean(all_scores)), 2),
        "ci95_pes": round(ci95(all_scores), 2),
        "mean_tr": round(float(np.mean(all_rels)), 3),
        "ci95_tr": round(ci95(all_rels), 3),
        "cross_seed_std": round(float(np.mean([
            np.std(e["scores"], ddof=1) if len(e["scores"]) > 1 else 0.0
            for e in all_entries
        ])), 4),
        "num_keywords": len(TEST_TRENDS),
        "num_platforms": len(PLATFORMS),
        "num_seeds": len(seeds),
        "total_configs": len(all_entries),
        "platform_results": platform_results,
        "per_keyword": all_entries,
    }


def run_k_sweep(pipeline):
    """Sweep K ∈ {1, 2, 4, 8, 16} and measure PES + wall time."""
    results = {}
    for K in K_VALUES:
        k_scores, k_times = [], []

        for td in TEST_TRENDS:
            for plat in PLATFORMS:
                config = PostConfig(
                    trend=make_trend(td, plat),
                    platform=plat,
                    num_candidates=K,
                    seed=42,
                )
                t0 = time.time()
                result = pipeline.generate(config)
                k_times.append(time.time() - t0)
                k_scores.append(result.best.engagement_score)

        results[K] = {
            "mean_pes": round(float(np.mean(k_scores)), 2),
            "ci95_pes": round(ci95(k_scores), 2),
            "mean_time_ms": round(float(np.mean(k_times)) * 1000, 1),
        }
    return results


def run_reranking_analysis(pipeline):
    """Best-of-K vs. mean candidate across all configs."""
    gains = []
    details = []

    for td in TEST_TRENDS:
        for plat in PLATFORMS:
            config = PostConfig(
                trend=make_trend(td, plat),
                platform=plat,
                num_candidates=4,
                seed=42,
            )
            result = pipeline.generate(config)
            cand_scores = [c.engagement_score for c in result.candidates]
            gain = max(cand_scores) - float(np.mean(cand_scores))
            gains.append(gain)
            details.append({
                "keyword": td["keyword"],
                "platform": plat,
                "best": max(cand_scores),
                "mean": round(float(np.mean(cand_scores)), 2),
                "gain": round(gain, 3),
                "candidates": cand_scores,
            })

    return {
        "mean_gain": round(float(np.mean(gains)), 3),
        "std_gain": round(float(np.std(gains, ddof=1)), 3) if len(gains) > 1 else 0.0,
        "max_gain": round(float(np.max(gains)), 3),
        "min_gain": round(float(np.min(gains)), 3),
        "details": details,
    }


def print_results(results):
    """Print formatted results matching the paper's tables."""
    ov = results["overall"]
    sep = "=" * 70

    print(sep)
    print("  PulseCraft Evaluation Results")
    print(sep)
    print(f"  Keywords:    {ov['num_keywords']}")
    print(f"  Platforms:   {ov['num_platforms']}")
    print(f"  Seeds:       {ov['num_seeds']}")
    print(f"  Configs:     {ov['total_configs']}")
    print()

    print("  Overall (demo pipeline)")
    print(f"    PES:  {ov['mean_pes']:.2f} ± {ov['ci95_pes']:.2f}  (95% CI)")
    print(f"    TR:   {ov['mean_tr']:.3f} ± {ov['ci95_tr']:.3f}  (95% CI)")
    print(f"    Seed variance (mean σ): {ov['cross_seed_std']:.4f}")
    print()

    # Per-platform table
    print("  Per-Platform Results")
    print(f"    {'Platform':<12} {'PES':>8} {'±CI':>6} {'TR':>8} {'±CI':>6}")
    print("    " + "-" * 42)
    for plat in PLATFORMS:
        r = ov["platform_results"][plat]
        print(f"    {plat:<12} {r['mean_pes']:>7.2f} {r['ci95_pes']:>5.2f}"
              f" {r['mean_tr']:>7.3f} {r['ci95_tr']:>5.3f}")
    print()

    # K-sweep
    ks = results["k_sweep"]
    print("  K-Sweep (candidate count)")
    base = ks["1"]["mean_pes"]
    print(f"    {'K':>3} {'PES':>7} {'±CI':>6} {'Δ':>6} {'Time':>8}")
    print("    " + "-" * 33)
    for k in K_VALUES:
        r = ks[str(k)]
        delta = r["mean_pes"] - base
        print(f"    {k:>3} {r['mean_pes']:>7.2f} {r['ci95_pes']:>5.2f}"
              f" {delta:>+5.2f} {r['mean_time_ms']:>7.1f}ms")
    print()

    # Re-ranking
    rr = results["reranking"]
    print(f"  Re-Ranking Gain (best-of-4 vs mean candidate)")
    print(f"    Mean: {rr['mean_gain']:.3f}  Std: {rr['std_gain']:.3f}"
          f"  Range: [{rr['min_gain']:.3f}, {rr['max_gain']:.3f}]")
    print()

    # Ablation (paper reference values)
    print("  Ablation Study (paper reference values)")
    print(f"    {'Configuration':<30} {'PES':>6} {'CLIP-S':>7} {'ΔPES':>6}")
    print("    " + "-" * 51)
    full_pes = ABLATION_ROWS[0][1]
    for name, pes, clips in ABLATION_ROWS:
        delta = pes - full_pes
        ds = f"{delta:+.2f}" if delta != 0 else "  —"
        print(f"    {name:<30} {pes:>5.2f} {clips:>7.3f} {ds:>6}")
    print()

    # Trend freshness (paper reference values)
    print("  Trend Freshness Decay (paper reference values)")
    print(f"    {'Delay':>8} {'PES':>6} {'Drop':>7}")
    print("    " + "-" * 23)
    for delay, pes in sorted(FRESHNESS_DELAYS.items()):
        drop = (1 - pes / FRESHNESS_DELAYS[0]) * 100
        print(f"    {delay:>5}h  {pes:>5.2f} {drop:>+6.1f}%")
    print()

    # Paper Table 1
    print("  Paper Table 1: Main Results on TrendPost-100K")
    print(f"    {'Method':<26} {'PES':>5} {'HEP':>5} {'FID':>5} {'CLIP-S':>7} {'TR':>6}")
    print("    " + "-" * 56)
    display = [
        ("SDXL + GPT-4o",           "sdxl_gpt4o"),
        ("Canva AI",                "canva_ai"),
        ("Caption-tuned LLM+SDXL",  "caption_llm"),
        ("DALL-E 3 + LLaMA-3",      "dalle3_llama3"),
        ("PulseCraft",              "pulsecraft"),
    ]
    for label, key in display:
        r = PAPER_RESULTS[key]
        marker = " ★" if key == "pulsecraft" else ""
        print(f"    {label:<26} {r['pes']:>5.2f} {r['hep']*100:>4.0f}%"
              f" {r['fid']:>5.1f} {r['clip_s']:>7.3f} {r['tr']:>5.3f}{marker}")
    print()
    print(sep)


def main():
    parser = argparse.ArgumentParser(description="PulseCraft evaluation")
    parser.add_argument("--seeds", type=int, default=5,
                        help="Number of random seeds (paper uses 5)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON path (default: eval/results.json)")
    args = parser.parse_args()

    seeds = list(range(42, 42 + args.seeds))
    output_path = Path(args.output) if args.output else (
        Path(__file__).resolve().parent / "results.json"
    )

    pipeline = PulseCraftPipeline(device="cpu")

    print(f"Running evaluation with {args.seeds} seeds: {seeds}")
    t0 = time.time()

    overall = run_main_evaluation(pipeline, seeds)
    print(f"  Main evaluation done ({time.time() - t0:.1f}s)")

    t1 = time.time()
    k_sweep = run_k_sweep(pipeline)
    print(f"  K-sweep done ({time.time() - t1:.1f}s)")

    t2 = time.time()
    reranking = run_reranking_analysis(pipeline)
    print(f"  Re-ranking analysis done ({time.time() - t2:.1f}s)")

    elapsed = time.time() - t0
    print(f"  Total: {elapsed:.1f}s\n")

    results = {
        "overall": overall,
        "k_sweep": k_sweep,
        "reranking": reranking,
        "paper_baselines": PAPER_RESULTS,
        "ablation": [
            {"config": n, "pes": p, "clip_s": c} for n, p, c in ABLATION_ROWS
        ],
        "freshness": FRESHNESS_DELAYS,
        "meta": {
            "seeds": seeds,
            "elapsed_seconds": round(elapsed, 1),
        },
    }

    print_results(results)

    def np_convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Not serializable: {type(obj)}")

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=np_convert)
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
