"""Free-source CASPER collector.

Stores timestamped public spot, Binance USD-M funding/open-interest, and RSS
headline observations. News sentiment is a transparent lexical proxy only;
raw headlines are retained and the score is research-only, not an LLM fact.
"""
from __future__ import annotations
import argparse
import email.utils
import json
import time
import xml.etree.ElementTree as ET
from datetime import timezone
from pathlib import Path
from urllib.parse import urlparse

import requests
from exchange_feeds import fetch_prices
from v8_casper_archive import append_snapshot

TIMEOUT = 8
HEADERS = {"User-Agent": "MAGI-CASPER-Research/1.0"}
RSS_FEEDS = {
    "coindesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "cointelegraph": "https://cointelegraph.com/feed",
    "bitcoinmagazine": "https://bitcoinmagazine.com/feed",
}
POSITIVE = {"approval", "adoption", "inflow", "inflows", "surge", "record", "rally",
            "breakout", "bullish", "launch", "upgrade", "buy", "bought", "partnership"}
NEGATIVE = {"hack", "hacked", "exploit", "lawsuit", "ban", "banned", "outflow",
            "outflows", "liquidation", "liquidations", "crash", "selloff", "bearish",
            "fraud", "breach", "collapse", "bankruptcy", "halt", "probe"}


def _get_json(url, params=None):
    response = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def _headline_score(items):
    scores = []
    for item in items:
        words = set("".join(ch.lower() if ch.isalnum() else " " for ch in item["title"]).split())
        pos, neg = len(words & POSITIVE), len(words & NEGATIVE)
        if pos + neg:
            scores.append((pos-neg)/(pos+neg))
    return round(sum(scores)/len(scores), 4) if scores else None


def fetch_news(now=None, hours=6):
    now = time.time() if now is None else float(now)
    items, errors = [], {}
    for source, url in RSS_FEEDS.items():
        try:
            response = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
            response.raise_for_status()
            root = ET.fromstring(response.content)
            for node in root.findall(".//item"):
                title = (node.findtext("title") or "").strip()
                link = (node.findtext("link") or "").strip()
                published = node.findtext("pubDate")
                if not title or not link or not published:
                    continue
                dt = email.utils.parsedate_to_datetime(published)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                ts = dt.timestamp()
                if ts <= now and now-ts <= hours*3600:
                    items.append({"source": source, "title": title[:500],
                                  "url": link, "published_at": ts})
        except Exception as exc:
            errors[source] = str(exc)[:300]
    unique = {item["url"]: item for item in items}
    ordered = sorted(unique.values(), key=lambda x: x["published_at"])
    return ordered, errors


def fetch_derivatives(now=None):
    observed = time.time() if now is None else float(now)
    result = {"funding_rate_bps": None, "funding_observed_at": None,
              "open_interest_change_pct": None, "open_interest_observed_at": None,
              "derivatives_metadata": {"provider": "Binance USD-M public market-data API",
                                       "symbol": "BTCUSDT", "errors": {}}}
    try:
        premium = _get_json("https://fapi.binance.com/fapi/v1/premiumIndex",
                            {"symbol": "BTCUSDT"})
        result["funding_rate_bps"] = float(premium["lastFundingRate"])*10_000
        result["funding_observed_at"] = observed
    except Exception as exc:
        result["derivatives_metadata"]["errors"]["funding"] = str(exc)[:300]
    try:
        history = _get_json("https://fapi.binance.com/futures/data/openInterestHist",
                            {"symbol": "BTCUSDT", "period": "5m", "limit": 2})
        if len(history) >= 2:
            old, new = history[-2], history[-1]
            old_value, new_value = float(old["sumOpenInterest"]), float(new["sumOpenInterest"])
            if old_value > 0:
                result["open_interest_change_pct"] = (new_value/old_value-1)*100
                result["open_interest_observed_at"] = float(new["timestamp"])/1000
    except Exception as exc:
        result["derivatives_metadata"]["errors"]["open_interest"] = str(exc)[:300]
    return result


def collect_snapshot(path: str | Path, now=None):
    captured = time.time() if now is None else float(now)
    spot = fetch_prices()
    news, news_errors = fetch_news(now=captured)
    derivatives = fetch_derivatives(now=captured)
    snapshot = {
        "captured_at": captured,
        "prices": {venue: {"price": item["price"],
                           "observed_at": item.get("received_at", captured)}
                   for venue, item in spot["prices"].items()},
        "funding_rate_bps": derivatives["funding_rate_bps"],
        "funding_observed_at": derivatives["funding_observed_at"],
        "open_interest_change_pct": derivatives["open_interest_change_pct"],
        "open_interest_observed_at": derivatives["open_interest_observed_at"],
        "news_items": news,
        "news_sentiment": _headline_score(news),
        "news_metadata": {"providers": list(RSS_FEEDS), "errors": news_errors,
                          "score_method": "unweighted positive/negative keyword count; research-only",
                          "headline_count": len(news)},
        "macro_event_risk": None,
        "source_metadata": {
            "spot_provider": "public exchange spot tickers",
            "spot_errors": spot.get("errors", {}),
            "settlement_index": "not CF Benchmarks BRTI",
            **derivatives["derivatives_metadata"],
        },
    }
    return append_snapshot(path, snapshot)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/casper_external_archive.jsonl")
    args = parser.parse_args()
    record = collect_snapshot(args.output)
    print(json.dumps({
        "captured_at": record["captured_at"],
        "spot_venues": sorted(record["prices"]),
        "funding_available": record["funding_rate_bps"] is not None,
        "open_interest_available": record["open_interest_change_pct"] is not None,
        "news_headlines": len(record.get("news_items", [])),
        "news_score_available": record["news_sentiment"] is not None,
        "macro_event_risk_available": record["macro_event_risk"] is not None,
        "sources": record["source_metadata"],
    }, indent=2))


if __name__ == "__main__":
    main()
