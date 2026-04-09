#!/usr/bin/env python3
"""
PulseCraft Evaluation Script

Runs the demo pipeline across multiple seeds, platforms, and trend keywords
to compute engagement scores and trend relevance with confidence intervals.

Usage:
    cd demo && python -m eval.evaluate
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.pipeline import PulseCraftPipeline, PostConfig
from model.trend_encoder import TrendSignal

PLATFORMS = ["twitter", "instagram", "reddit", "tiktok", "linkedin"]
SEEDS = [42, 123, 7]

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


def run_evaluation():
    """Run full evaluation across keywords × platforms × seeds."""
    pipeline = PulseCraftPipeline(device="cpu")

    all_entries = []

    for trend_data in TEST_TRENDS:
        for platform in PLATFORMS:
            seed_scores = []
            seed_relevances = []

            for seed in SEEDS:
                trend = TrendSignal(
                    keyword=trend_data["keyword"],
                    popularity=trend_data["popularity"],
                    context=trend_data["context"],
                    platform=platform,
                    velocity=trend_data["popularity"] * 0.4,
                )
                config = PostConfig(
                    trend=trend,
                    platform=platform,
                    num_candidates=4,
                    seed=seed,
                )
                result = pipeline.generate(config)
                best = result.best
                seed_scores.append(best.engagement_score)
                seed_relevances.append(best.trend_relevance)

            all_entries.append({
                "keyword": trend_data["keyword"],
                "platform": platform,
                "scores": seed_scores,
                "relevances": seed_relevances,
                "mean_score": float(np.mean(seed_scores)),
                "std_score": float(np.std(seed_scores, ddof=1)) if len(seed_scores) > 1 else 0.0,
                "mean_relevance": float(np.mean(seed_relevances)),
                "std_relevance": float(np.std(seed_relevances, ddof=1)) if len(seed_relevances) > 1 else 0.0,
            })

    platform_results = {}
    for platform in PLATFORMS:
        plat_entries = [e for e in all_entries if e["platform"] == platform]
        scores = [e["mean_score"] for e in plat_entries]
        relevances = [e["mean_relevance"] for e in plat_entries]
        platform_results[platform] = {
            "mean_pes": round(float(np.mean(scores)), 2),
            "std_pes": round(float(np.std(scores, ddof=1)), 2),
            "mean_tr": round(float(np.mean(relevances)), 3),
            "std_tr": round(float(np.std(relevances, ddof=1)), 3),
        }

    all_mean_scores = [e["mean_score"] for e in all_entries]
    all_mean_relevances = [e["mean_relevance"] for e in all_entries]

    # Re-ranking gain analysis: best-of-K vs average candidate
    reranking_gains = []
    for trend_data in TEST_TRENDS:
        for platform in PLATFORMS:
            trend = TrendSignal(
                keyword=trend_data["keyword"],
                popularity=trend_data["popularity"],
                context=trend_data["context"],
                platform=platform,
                velocity=trend_data["popularity"] * 0.4,
            )
            config = PostConfig(trend=trend, platform=platform, num_candidates=4, seed=42)
            result = pipeline.generate(config)
            cand_scores = [c.engagement_score for c in result.candidates]
            reranking_gains.append(max(cand_scores) - float(np.mean(cand_scores)))

    # Cross-seed variance (how much does the best score vary across seeds?)
    cross_seed_stds = [e["std_score"] for e in all_entries]

    overall = {
        "mean_pes": round(float(np.mean(all_mean_scores)), 2),
        "std_pes": round(float(np.std(all_mean_scores, ddof=1)), 2),
        "mean_tr": round(float(np.mean(all_mean_relevances)), 3),
        "std_tr": round(float(np.std(all_mean_relevances, ddof=1)), 3),
        "mean_cross_seed_std": round(float(np.mean(cross_seed_stds)), 3),
        "num_keywords": len(TEST_TRENDS),
        "num_platforms": len(PLATFORMS),
        "num_seeds": len(SEEDS),
        "total_evaluations": len(all_entries),
    }

    reranking = {
        "mean_gain": round(float(np.mean(reranking_gains)), 2),
        "std_gain": round(float(np.std(reranking_gains, ddof=1)), 2),
    }

    return {
        "overall": overall,
        "platform_results": platform_results,
        "reranking": reranking,
        "raw": all_entries,
    }


def print_results(results):
    """Print results summary and LaTeX-ready tables."""
    ov = results["overall"]
    print("=" * 60)
    print("PulseCraft Demo Pipeline Evaluation Results")
    print("=" * 60)
    print(f"Keywords tested:      {ov['num_keywords']}")
    print(f"Platforms:            {ov['num_platforms']}")
    print(f"Seeds per config:     {ov['num_seeds']}")
    print(f"Total configs:        {ov['total_evaluations']}")
    print()

    print("--- Overall Metrics (across all keywords × platforms) ---")
    print(f"  PES  mean ± std:   {ov['mean_pes']:.2f} ± {ov['std_pes']:.2f}")
    print(f"  TR   mean ± std:   {ov['mean_tr']:.3f} ± {ov['std_tr']:.3f}")
    print(f"  Cross-seed std:    {ov['mean_cross_seed_std']:.3f}")
    print()

    print("--- Per-Platform PES ---")
    print(f"  {'Platform':<12} {'Mean PES':>10} {'Std PES':>10} {'Mean TR':>10} {'Std TR':>10}")
    print("  " + "-" * 54)
    for plat in PLATFORMS:
        r = results["platform_results"][plat]
        print(f"  {plat:<12} {r['mean_pes']:>10.2f} {r['std_pes']:>10.2f} {r['mean_tr']:>10.3f} {r['std_tr']:>10.3f}")
    print()

    rr = results["reranking"]
    print(f"--- Re-Ranking Gain (best-of-4 vs mean) ---")
    print(f"  Mean gain: {rr['mean_gain']:.2f} ± {rr['std_gain']:.2f}")
    print()

    print("--- LaTeX Per-Platform Table ---")
    print(r"\begin{tabular}{@{}lccccc@{}}")
    print(r"  \toprule")
    cols = " & ".join([p.capitalize() for p in PLATFORMS])
    print(f"  Metric & {cols} \\\\")
    print(r"  \midrule")
    pes_cols = " & ".join([
        f"{results['platform_results'][p]['mean_pes']:.2f}"
        for p in PLATFORMS
    ])
    print(f"  PES & {pes_cols} \\\\")
    tr_cols = " & ".join([
        f"{results['platform_results'][p]['mean_tr']:.3f}"
        for p in PLATFORMS
    ])
    print(f"  TR & {tr_cols} \\\\")
    print(r"  \bottomrule")
    print(r"\end{tabular}")


if __name__ == "__main__":
    results = run_evaluation()
    print_results(results)

    output_path = Path(__file__).resolve().parent / "results.json"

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
    print(f"\nResults saved to {output_path}")
