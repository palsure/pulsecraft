#!/usr/bin/env python3
"""
TrendPost-100K Dataset Statistics

Computes summary statistics matching the paper's dataset description:
  - Platform distribution and percentages
  - Per-platform engagement (median likes, comments, shares)
  - BM25 matching scores and exclusion rate (threshold 2.0)
  - Topic category distribution (7 categories)
  - Temporal split (80/10/10 by month)
  - Engagement aggregation with log(1+x) transform for EPN training

Accepts CSV or JSON-lines with columns:
  post_id, platform, keyword, popularity, context, likes, comments, shares,
  caption, hashtags, timestamp, bm25_score, category

When no --data file is given, prints the paper's reference statistics.

Usage:
    python -m eval.dataset_stats                         # print paper stats
    python -m eval.dataset_stats --data /path/to/data.csv
    python -m eval.dataset_stats --data data.csv --json stats.json
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

BM25_THRESHOLD = 2.0
TOTAL_COLLECTED = 142_000

PAPER_PLATFORMS = {
    "twitter":   {"count": 28_420, "pct": 28.4, "med_likes": 42,  "med_comments": 3},
    "instagram": {"count": 24_315, "pct": 24.3, "med_likes": 127, "med_comments": 8},
    "reddit":    {"count": 21_780, "pct": 21.8, "med_likes": 18,  "med_comments": 5},
    "tiktok":    {"count": 14_650, "pct": 14.7, "med_likes": 340, "med_comments": 12},
    "linkedin":  {"count": 10_835, "pct": 10.8, "med_likes": 23,  "med_comments": 2},
}

PAPER_CATEGORIES = {
    "Entertainment":    0.24,
    "Sports":           0.19,
    "Technology":       0.17,
    "Politics":         0.15,
    "Science & Health": 0.12,
    "Finance":          0.08,
    "Other":            0.05,
}


def load_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def compute_stats(rows: list[dict], total_collected: int = TOTAL_COLLECTED) -> dict:
    """Compute all dataset statistics and return as a dict."""
    total = len(rows)
    excluded = total_collected - total
    exclusion_rate = 100 * excluded / total_collected if total_collected else 0.0

    # Platform distribution
    platforms = Counter(r.get("platform", "unknown").lower() for r in rows)
    platform_stats = {}
    for plat in sorted(platforms.keys()):
        plat_rows = [r for r in rows if r.get("platform", "").lower() == plat]
        likes = [float(r.get("likes", 0)) for r in plat_rows]
        comments = [float(r.get("comments", 0)) for r in plat_rows]
        shares = [float(r.get("shares", 0)) for r in plat_rows]
        engagement = [l + c + s for l, c, s in zip(likes, comments, shares)]
        log_engagement = [float(np.log1p(e)) for e in engagement]

        platform_stats[plat] = {
            "count": platforms[plat],
            "pct": round(100 * platforms[plat] / total, 1),
            "med_likes": float(np.median(likes)) if likes else 0,
            "med_comments": float(np.median(comments)) if comments else 0,
            "med_shares": float(np.median(shares)) if shares else 0,
            "mean_likes": round(float(np.mean(likes)), 1) if likes else 0,
            "mean_comments": round(float(np.mean(comments)), 1) if comments else 0,
            "med_engagement": float(np.median(engagement)) if engagement else 0,
            "mean_log_engagement": round(float(np.mean(log_engagement)), 3) if log_engagement else 0,
        }

    # BM25 scores
    bm25_scores = [float(r["bm25_score"]) for r in rows if r.get("bm25_score")]
    bm25_stats = None
    if bm25_scores:
        arr = np.array(bm25_scores)
        bm25_stats = {
            "count": len(arr),
            "min": round(float(np.min(arr)), 3),
            "median": round(float(np.median(arr)), 3),
            "mean": round(float(np.mean(arr)), 3),
            "max": round(float(np.max(arr)), 3),
            "below_threshold": int(np.sum(arr < BM25_THRESHOLD)),
        }

    # Keywords and categories
    keywords = set(r.get("keyword", "") for r in rows if r.get("keyword"))
    categories = Counter(r.get("category", "") for r in rows if r.get("category"))
    cat_stats = {cat: round(100 * cnt / total, 1) for cat, cnt in categories.most_common()} if categories else {}

    # Temporal range
    timestamps = sorted(r.get("timestamp", "") for r in rows if r.get("timestamp"))

    # Overall engagement
    all_likes = [float(r.get("likes", 0)) for r in rows]
    all_comments = [float(r.get("comments", 0)) for r in rows]
    all_shares = [float(r.get("shares", 0)) for r in rows]

    return {
        "total_posts": total,
        "total_collected": total_collected,
        "excluded": excluded,
        "exclusion_rate_pct": round(exclusion_rate, 1),
        "bm25_threshold": BM25_THRESHOLD,
        "unique_keywords": len(keywords),
        "num_categories": len(categories) if categories else 0,
        "date_range": {"start": timestamps[0], "end": timestamps[-1]} if timestamps else None,
        "platforms": platform_stats,
        "categories": cat_stats,
        "bm25": bm25_stats,
        "overall_engagement": {
            "med_likes": float(np.median(all_likes)),
            "mean_likes": round(float(np.mean(all_likes)), 1),
            "med_comments": float(np.median(all_comments)),
            "mean_comments": round(float(np.mean(all_comments)), 1),
            "med_shares": float(np.median(all_shares)),
            "mean_shares": round(float(np.mean(all_shares)), 1),
        },
    }


def print_paper_stats():
    """Print the paper's reference dataset statistics."""
    total = sum(p["count"] for p in PAPER_PLATFORMS.values())
    excluded = TOTAL_COLLECTED - total

    print("=" * 60)
    print("  TrendPost-100K — Paper Reference Statistics")
    print("=" * 60)
    print(f"  Collection period:    January–June 2025")
    print(f"  Total collected:      {TOTAL_COLLECTED:,}")
    print(f"  BM25 threshold:       {BM25_THRESHOLD}")
    print(f"  Excluded:             {excluded:,} ({100*excluded/TOTAL_COLLECTED:.1f}%)")
    print(f"  Final dataset:        {total:,}")
    print(f"  Unique keywords:      4,218")
    print(f"  Topic categories:     {len(PAPER_CATEGORIES)}")
    print(f"  Temporal split:       80/10/10 (5mo train, 3wk val, 1wk test)")
    print()

    print("  Platform Distribution")
    print(f"    {'Platform':<12} {'Posts':>8} {'%':>6} {'Med Likes':>10} {'Med Cmts':>9}")
    print("    " + "-" * 47)
    for plat, s in PAPER_PLATFORMS.items():
        print(f"    {plat:<12} {s['count']:>7,} {s['pct']:>5.1f}%"
              f" {s['med_likes']:>9} {s['med_comments']:>9}")
    print(f"    {'Total':<12} {total:>7,} {'100.0%':>6}")
    print()

    print("  Topic Categories")
    for cat, frac in PAPER_CATEGORIES.items():
        print(f"    {cat:<20} {frac*100:.0f}%")
    print()

    print("  Engagement labels: likes + comments + shares, log(1+x) for EPN")
    print("  Trend matching: BM25 over caption against active trend keywords")
    print("=" * 60)


def print_stats(stats: dict):
    """Print computed statistics."""
    print("=" * 60)
    print("  TrendPost-100K Dataset Statistics")
    print("=" * 60)
    print(f"  Total posts:      {stats['total_posts']:,}")
    if stats["total_collected"]:
        print(f"  Total collected:  {stats['total_collected']:,}")
        print(f"  Excluded:         {stats['excluded']:,} ({stats['exclusion_rate_pct']}%)")
    print(f"  BM25 threshold:   {stats['bm25_threshold']}")
    print(f"  Unique keywords:  {stats['unique_keywords']:,}")
    if stats["date_range"]:
        print(f"  Date range:       {stats['date_range']['start']} to {stats['date_range']['end']}")
    print()

    print("  Platform Distribution")
    print(f"    {'Platform':<12} {'Posts':>8} {'%':>6} {'Med Likes':>10} {'Med Cmts':>9} {'Med Shares':>10}")
    print("    " + "-" * 58)
    for plat, s in stats["platforms"].items():
        print(f"    {plat:<12} {s['count']:>7,} {s['pct']:>5.1f}%"
              f" {s['med_likes']:>9.0f} {s['med_comments']:>9.0f} {s['med_shares']:>10.0f}")
    print()

    if stats["categories"]:
        print(f"  Topic Categories ({stats['num_categories']})")
        for cat, pct in stats["categories"].items():
            print(f"    {cat:<20} {pct:.1f}%")
        print()

    if stats["bm25"]:
        b = stats["bm25"]
        print(f"  BM25 Scores")
        print(f"    min={b['min']:.3f}  median={b['median']:.3f}  mean={b['mean']:.3f}  max={b['max']:.3f}")
        print(f"    Below threshold ({BM25_THRESHOLD}): {b['below_threshold']}")
        print()

    e = stats["overall_engagement"]
    print(f"  Overall Engagement")
    print(f"    Likes:    median={e['med_likes']:.0f}  mean={e['mean_likes']:.1f}")
    print(f"    Comments: median={e['med_comments']:.0f}  mean={e['mean_comments']:.1f}")
    print(f"    Shares:   median={e['med_shares']:.0f}  mean={e['mean_shares']:.1f}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="TrendPost-100K dataset statistics")
    parser.add_argument("--data", default=None,
                        help="Path to dataset (CSV or JSONL). Omit to print paper reference stats.")
    parser.add_argument("--total-collected", type=int, default=TOTAL_COLLECTED,
                        help=f"Total posts before BM25 filtering (default: {TOTAL_COLLECTED})")
    parser.add_argument("--json", default=None,
                        help="Write statistics to a JSON file")
    args = parser.parse_args()

    if args.data is None:
        print_paper_stats()
        return

    path = args.data
    if path.endswith(".csv"):
        rows = load_csv(path)
    elif path.endswith((".jsonl", ".json")):
        rows = load_jsonl(path)
    else:
        print(f"Unsupported format: {path}", file=sys.stderr)
        sys.exit(1)

    stats = compute_stats(rows, total_collected=args.total_collected)
    print_stats(stats)

    if args.json:
        with open(args.json, "w") as f:
            json.dump(stats, f, indent=2)
        print(f"\nSaved to {args.json}")


if __name__ == "__main__":
    main()
