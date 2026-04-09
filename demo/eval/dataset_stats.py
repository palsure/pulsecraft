#!/usr/bin/env python3
"""
TrendPost-100K Dataset Statistics

Computes and prints summary statistics for the TrendPost-100K dataset.
Expects a CSV or JSON-lines file with the following columns:
  post_id, platform, keyword, popularity, context, likes, comments, shares,
  caption, hashtags, timestamp, bm25_score

Usage:
    python -m eval.dataset_stats --data /path/to/trendpost100k.csv
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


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


def compute_stats(rows: list[dict]):
    """Compute and print all dataset statistics."""
    total = len(rows)
    print(f"Total posts: {total}")
    print()

    # Platform distribution
    platforms = Counter(r.get("platform", "unknown") for r in rows)
    print("--- Platform Distribution ---")
    for plat, count in platforms.most_common():
        print(f"  {plat:<15} {count:>7} ({100 * count / total:.1f}%)")
    print()

    # Engagement statistics
    likes = [float(r.get("likes", 0)) for r in rows]
    comments = [float(r.get("comments", 0)) for r in rows]
    shares = [float(r.get("shares", 0)) for r in rows]

    print("--- Engagement Statistics ---")
    for name, vals in [("Likes", likes), ("Comments", comments), ("Shares", shares)]:
        arr = np.array(vals)
        print(f"  {name:<10}  median={np.median(arr):.0f}  mean={np.mean(arr):.1f}  "
              f"std={np.std(arr):.1f}  max={np.max(arr):.0f}")
    print()

    # BM25 score distribution (if present)
    bm25_scores = [float(r["bm25_score"]) for r in rows if r.get("bm25_score")]
    if bm25_scores:
        arr = np.array(bm25_scores)
        print("--- BM25 Matching Scores ---")
        print(f"  Count: {len(arr)}  min={np.min(arr):.1f}  median={np.median(arr):.1f}  "
              f"mean={np.mean(arr):.1f}  max={np.max(arr):.1f}")
        print()

    # Unique keywords / topic diversity
    keywords = set(r.get("keyword", "") for r in rows if r.get("keyword"))
    print(f"Unique trend keywords: {len(keywords)}")

    # Temporal range
    timestamps = sorted(r.get("timestamp", "") for r in rows if r.get("timestamp"))
    if timestamps:
        print(f"Date range: {timestamps[0]} — {timestamps[-1]}")


def main():
    parser = argparse.ArgumentParser(description="TrendPost-100K dataset statistics")
    parser.add_argument("--data", required=True, help="Path to dataset (CSV or JSONL)")
    args = parser.parse_args()

    path = args.data
    if path.endswith(".csv"):
        rows = load_csv(path)
    elif path.endswith(".jsonl") or path.endswith(".json"):
        rows = load_jsonl(path)
    else:
        print(f"Unsupported format: {path}", file=sys.stderr)
        sys.exit(1)

    compute_stats(rows)


if __name__ == "__main__":
    main()
