"""
Live trend fetching and analysis via Google Trends RSS feed.

Provides real-time trending topics with traffic estimates, and a full
signal analysis (popularity, velocity, context richness, news coverage)
for any keyword.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime

import requests


@dataclass
class LiveTrend:
    keyword: str
    popularity: float
    context: str


@dataclass
class TrendAnalysis:
    """Real analyzed metrics for a keyword."""
    keyword: str
    platform: str
    is_trending: bool = False
    rank: int = -1
    traffic: int = 0
    traffic_label: str = ""
    news_count: int = 0
    news_titles: list[str] = field(default_factory=list)
    related_trends: list[str] = field(default_factory=list)

    # Normalized scores (0-1) for radar chart
    popularity: float = 0.0
    velocity: float = 0.0
    context_richness: float = 0.0
    news_coverage: float = 0.0
    search_volume: float = 0.0


REGIONS = {
    "United States": "US",
    "United Kingdom": "GB",
    "India": "IN",
    "Canada": "CA",
    "Australia": "AU",
    "Germany": "DE",
    "France": "FR",
    "Japan": "JP",
    "Brazil": "BR",
    "Global": "US",
}

_NS = {"ht": "https://trends.google.com/trending/rss"}
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; PulseCraft/1.0)"}


def _parse_traffic(raw: str) -> int:
    cleaned = raw.replace("+", "").replace(",", "").strip()
    try:
        return int(cleaned)
    except ValueError:
        return 0


def _fetch_rss(geo: str = "US") -> ET.Element:
    url = f"https://trends.google.com/trending/rss?geo={geo}"
    resp = requests.get(url, timeout=10, headers=_HEADERS)
    resp.raise_for_status()
    return ET.fromstring(resp.text)


def fetch_trending(region: str = "United States", limit: int = 20) -> list[LiveTrend]:
    """Fetch currently trending topics from Google Trends RSS feed."""
    geo = REGIONS.get(region, "US")
    root = _fetch_rss(geo)
    items = root.findall(".//item")[:limit]

    trends = []
    for rank, item in enumerate(items):
        title = item.findtext("title", "").strip()
        if not title:
            continue

        traffic_raw = item.findtext("ht:approx_traffic", "", _NS)
        traffic_num = _parse_traffic(traffic_raw)

        news_item = item.find("ht:news_item", _NS)
        snippet = ""
        if news_item is not None:
            snippet = news_item.findtext("ht:news_item_title", "", _NS).strip()

        if traffic_num >= 500_000:
            popularity = min(100, 80 + rank)
        elif traffic_num >= 100_000:
            popularity = max(60, 80 - rank * 2)
        elif traffic_num >= 10_000:
            popularity = max(40, 60 - rank * 2)
        else:
            popularity = max(15, 50 - rank * 3)

        context = snippet if snippet else f"Trending #{rank + 1} in {region}."
        if traffic_raw:
            context = f"{traffic_raw} searches. {context}"

        trends.append(LiveTrend(keyword=title, popularity=popularity, context=context))

    if not trends:
        raise RuntimeError(f"No trending topics found for {region}.")
    return trends


def analyze_keyword(keyword: str, platform: str, region: str = "United States") -> TrendAnalysis:
    """
    Analyze a keyword against live Google Trends data.

    Fetches the RSS feed, checks if the keyword is currently trending,
    and computes real metrics: traffic volume, rank, news coverage,
    related trends, and context richness.
    """
    geo = REGIONS.get(region, "US")
    analysis = TrendAnalysis(keyword=keyword, platform=platform)

    try:
        root = _fetch_rss(geo)
    except Exception:
        return analysis

    items = root.findall(".//item")
    kw_lower = keyword.lower()

    all_traffic = []
    match_item = None
    match_rank = -1

    for rank, item in enumerate(items):
        title = item.findtext("title", "").strip()
        traffic_raw = item.findtext("ht:approx_traffic", "", _NS)
        traffic_num = _parse_traffic(traffic_raw)
        all_traffic.append(traffic_num)

        if kw_lower in title.lower() or title.lower() in kw_lower:
            match_item = item
            match_rank = rank

    max_traffic = max(all_traffic) if all_traffic else 1
    total_items = len(items)

    if match_item is not None:
        analysis.is_trending = True
        analysis.rank = match_rank + 1
        analysis.traffic_label = match_item.findtext("ht:approx_traffic", "", _NS)
        analysis.traffic = _parse_traffic(analysis.traffic_label)

        news_items = match_item.findall("ht:news_item", _NS)
        analysis.news_count = len(news_items)
        for ni in news_items[:5]:
            title = ni.findtext("ht:news_item_title", "", _NS)
            if title:
                analysis.news_titles.append(title.strip())

        # Popularity: based on traffic relative to the top trend
        analysis.popularity = min(1.0, analysis.traffic / max_traffic) if max_traffic else 0.5

        # Velocity: higher rank = faster rising (rank 1 = highest velocity)
        analysis.velocity = max(0.1, 1.0 - (match_rank / max(total_items, 1)))

        # Context richness: based on news coverage count
        analysis.context_richness = min(1.0, analysis.news_count / 5)

        # News coverage: 1.0 if covered by multiple outlets
        analysis.news_coverage = min(1.0, analysis.news_count / 3)

        # Search volume: normalized traffic
        analysis.search_volume = min(1.0, analysis.traffic / 500_000)

    else:
        # Keyword not in current trending — check if it matches partially
        partial_matches = []
        for item in items:
            title = item.findtext("title", "").strip()
            kw_words = set(kw_lower.split())
            title_words = set(title.lower().split())
            if kw_words & title_words:
                partial_matches.append(title)

        analysis.related_trends = partial_matches[:5]

        # Assign modest scores for non-trending keyword
        analysis.popularity = 0.15
        analysis.velocity = 0.1
        analysis.context_richness = min(1.0, len(partial_matches) / 5) if partial_matches else 0.1
        analysis.news_coverage = 0.1
        analysis.search_volume = 0.05

    return analysis
