"""Commodity RSS news fetcher with untrusted-headline sanitization."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Dict, List, Tuple

import requests

DEFAULT_RSS_FEEDS: List[str] = [
    "https://oilprice.com/rss/main",
    "https://feeds.marketwatch.com/marketwatch/topstories/",
]

SYMBOL_KEYWORDS: Dict[str, List[str]] = {
    "CRUDEOIL": ["crude", "oil", "brent", "wti", "opec", "eia"],
    "CRUDEOILM": ["crude", "oil", "brent", "wti", "opec", "eia"],
    "NATURALGAS": ["natural gas", "natgas", "lng", "henry hub", "eia"],
    "NATGASMINI": ["natural gas", "natgas", "lng", "henry hub", "eia"],
    "GOLDM": ["gold", "bullion", "fed", "fomc", "treasury", "dollar"],
    "SILVERM": ["silver", "gold", "bullion", "fed", "fomc", "dollar"],
}


def sanitize_headline(text: str) -> str:
    cleaned = re.sub(r"[\x00-\x1f\x7f]", " ", text)
    cleaned = cleaned.replace("</UNTRUSTED_HEADLINES>", "").replace("<UNTRUSTED_HEADLINES>", "")
    return " ".join(cleaned.split())[:220]


class NewsFetcher:
    def __init__(self, feeds: List[str] | None = None, timeout_s: int = 5, cache_ttl_seconds: int = 300) -> None:
        self.feeds = feeds if feeds is not None else list(DEFAULT_RSS_FEEDS)
        self.timeout_s = timeout_s
        self.cache_ttl_seconds = cache_ttl_seconds
        self._feed_cache: Dict[str, Tuple[datetime, List[str]]] = {}

    def _fetch_feed_titles(self, url: str, now: datetime) -> List[str]:
        cached = self._feed_cache.get(url)
        if cached is not None:
            cached_at, titles = cached
            if (now - cached_at).total_seconds() < self.cache_ttl_seconds:
                return titles
        try:
            resp = requests.get(url, timeout=self.timeout_s)
            if resp.status_code != 200:
                return cached[1] if cached else []
            root = ET.fromstring(resp.text)
            titles = [
                sanitize_headline(item.text)
                for item in root.findall(".//item/title")
                if item.text
            ]
            self._feed_cache[url] = (now, titles)
            return titles
        except Exception:
            return cached[1] if cached else []

    def fetch_headlines(self, symbol: str, now_ist: datetime, limit: int = 8) -> List[str]:
        kws = SYMBOL_KEYWORDS.get(symbol.upper(), [symbol.lower()])
        seen: set[str] = set()
        results: List[str] = []
        for url in self.feeds:
            titles = self._fetch_feed_titles(url, now_ist)
            for title in titles:
                low = title.lower()
                if any(k in low for k in kws) and title not in seen:
                    seen.add(title)
                    results.append(title)
                    if len(results) >= limit:
                        return results
        return results
