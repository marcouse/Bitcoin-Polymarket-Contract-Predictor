"""Append-only, timestamped external-market archive for CASPER.

Only observed data is stored. Missing funding, open-interest, news and macro
fields remain null; they are never imputed as neutral. Spot prices are public
exchange proxies, not the CF Benchmarks BRTI settlement index.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from exchange_feeds import fetch_prices


def _finite_positive(value: Any, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric.") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{field} must be finite and positive.")
    return number


def normalize_snapshot(snapshot: dict) -> dict:
    if not isinstance(snapshot, dict):
        raise ValueError("Snapshot must be a dictionary.")
    captured_at = float(snapshot.get("captured_at", time.time()))
    if not math.isfinite(captured_at) or captured_at <= 0:
        raise ValueError("captured_at must be a positive Unix timestamp.")
    prices = snapshot.get("prices", {})
    if not isinstance(prices, dict):
        raise ValueError("prices must be a mapping.")
    normalized_prices = {}
    for venue, item in prices.items():
        if not isinstance(item, dict) or "price" not in item:
            raise ValueError(f"Invalid price record for {venue}.")
        price = _finite_positive(item["price"], f"{venue}.price")
        observed_at = float(item.get("observed_at", captured_at))
        if not math.isfinite(observed_at) or observed_at <= 0 or observed_at > captured_at + 60:
            raise ValueError(f"Invalid observation time for {venue}.")
        normalized_prices[str(venue).lower()] = {
            "price": price, "observed_at": observed_at,
        }
    optional = {}
    for key in ("funding_rate_bps", "open_interest_change_pct", "news_sentiment", "macro_event_risk"):
        value = snapshot.get(key)
        if value is None:
            optional[key] = None
            continue
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{key} must be finite when supplied.")
        if key == "news_sentiment" and not -1 <= number <= 1:
            raise ValueError("news_sentiment must be in [-1, 1].")
        if key == "macro_event_risk" and not 0 <= number <= 1:
            raise ValueError("macro_event_risk must be in [0, 1].")
        optional[key] = number
    news_items = snapshot.get("news_items", [])
    if not isinstance(news_items, list):
        raise ValueError("news_items must be a list.")
    clean_news = []
    for item in news_items:
        if not isinstance(item, dict) or not item.get("title") or not item.get("url"):
            continue
        published_at = float(item.get("published_at", captured_at))
        if not math.isfinite(published_at) or published_at > captured_at + 60:
            raise ValueError("News publication timestamp is invalid or in the future.")
        clean_news.append({
            "source": str(item.get("source", "unknown"))[:80],
            "title": str(item["title"])[:500],
            "url": str(item["url"])[:2000],
            "published_at": published_at,
        })
    timestamps = {}
    open_interest_usd = snapshot.get("open_interest_usd")
    if open_interest_usd is not None:
        open_interest_usd = _finite_positive(open_interest_usd, "open_interest_usd")
    oi_window = snapshot.get("open_interest_change_window_seconds")
    if oi_window is not None:
        oi_window = _finite_positive(oi_window, "open_interest_change_window_seconds")
    for key in ("funding_observed_at", "open_interest_observed_at"):
        value = snapshot.get(key)
        if value is not None:
            number = float(value)
            if not math.isfinite(number) or number <= 0 or number > captured_at + 60:
                raise ValueError(f"{key} must be a valid observation timestamp.")
            timestamps[key] = number
        else:
            timestamps[key] = None
    return {
        "schema_version": 2,
        "captured_at": captured_at,
        "prices": normalized_prices,
        **optional,
        **timestamps,
        "open_interest_usd": open_interest_usd,
        "open_interest_change_window_seconds": oi_window,
        "news_items": clean_news,
        "news_metadata": snapshot.get("news_metadata", {}),
        "source_metadata": snapshot.get("source_metadata", {}),
    }


def append_snapshot(path: str | Path, snapshot: dict) -> dict:
    record = normalize_snapshot(snapshot)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size:
        with target.open("rb") as handle:
            handle.seek(0, 2)
            position = handle.tell() - 1
            if position >= 0:
                handle.seek(position)
                if handle.read(1) == b"\n":
                    position -= 1
            while position >= 0:
                handle.seek(position)
                if handle.read(1) == b"\n":
                    position += 1
                    break
                position -= 1
            handle.seek(max(position, 0))
            last_line = handle.readline().decode("utf-8").strip()
        if last_line:
            last_record = normalize_snapshot(json.loads(last_line))
            if record["captured_at"] <= last_record["captured_at"]:
                raise ValueError("New archive timestamp must be later than the last stored snapshot.")
    # Append-only: never rewrite earlier observations.
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    return record


def load_archive(path: str | Path) -> list[dict]:
    target = Path(path)
    if not target.exists():
        return []
    records = []
    previous = -float("inf")
    with target.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = normalize_snapshot(json.loads(line))
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid archive line {line_number}: {exc}") from exc
            if record["captured_at"] <= previous:
                raise ValueError("Archive timestamps must be strictly increasing.")
            previous = record["captured_at"]
            records.append(record)
    return records


def to_casper_signals(current: dict, previous: dict | None = None,
                      max_age_seconds: float = 180) -> dict:
    """Convert observed snapshots to CASPER inputs without filling missing data."""
    now = float(current["captured_at"])
    signals = {}
    prices = current.get("prices", {})
    fresh = {
        venue: item for venue, item in prices.items()
        if 0 <= now-float(item["observed_at"]) <= max_age_seconds
    }
    if previous is not None:
        old_prices = previous.get("prices", {})
        returns = {}
        for venue, item in fresh.items():
            old = old_prices.get(venue)
            if old and 0 < now-float(old["observed_at"]) <= max_age_seconds*2:
                returns[venue] = (float(item["price"])/float(old["price"])-1)*10_000
        if returns:
            signals["cross_exchange_returns_bps"] = returns
    funding_ts = current.get("funding_observed_at")
    if current.get("funding_rate_bps") is not None and (
        funding_ts is None or 0 <= now-float(funding_ts) <= 3600
    ):
        signals["funding_rate_bps"] = current["funding_rate_bps"]
    oi_ts = current.get("open_interest_observed_at")
    if current.get("open_interest_change_pct") is not None and (
        oi_ts is not None and 0 <= now-float(oi_ts) <= 900
    ):
        signals["open_interest_change_pct"] = current["open_interest_change_pct"]
    for key in ("news_sentiment", "macro_event_risk"):
        if current.get(key) is not None:
            signals[key] = current[key]
    signals["data_quality"] = {
        "fresh_price_venues": sorted(fresh),
        "missing_families": [
            key for key in ("cross_exchange_returns_bps", "funding_rate_bps",
                            "open_interest_change_pct", "news_sentiment", "macro_event_risk")
            if key not in signals
        ],
        "is_brtI": False,
        "max_age_seconds": max_age_seconds,
    }
    return signals


def collect_spot_snapshot(path: str | Path) -> dict:
    fetched = fetch_prices()
    captured = float(fetched["fetched_at"])
    snapshot = {
        "captured_at": captured,
        "prices": {
            venue: {"price": item["price"], "observed_at": item.get("received_at", captured)}
            for venue, item in fetched["prices"].items()
        },
        "funding_rate_bps": None,
        "open_interest_change_pct": None,
        "news_sentiment": None,
        "macro_event_risk": None,
        "source_metadata": {
            "provider": "public exchange spot tickers",
            "errors": fetched.get("errors", {}),
            "settlement_index": "not BRTI",
        },
    }
    return append_snapshot(path, snapshot)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/casper_external_archive.jsonl")
    args = parser.parse_args()
    record = collect_spot_snapshot(args.output)
    print(json.dumps({
        "captured_at": record["captured_at"],
        "venues": sorted(record["prices"]),
        "funding_archived": record["funding_rate_bps"] is not None,
        "open_interest_archived": record["open_interest_change_pct"] is not None,
        "news_archived": record["news_sentiment"] is not None,
        "macro_archived": record["macro_event_risk"] is not None,
    }, indent=2))


if __name__ == "__main__":
    main()
