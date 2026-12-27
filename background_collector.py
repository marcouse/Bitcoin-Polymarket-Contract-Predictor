"""Repeated BTC 5-minute BRTI-market proxy collector for GitHub Actions.

Collects public Polymarket US 1-second BTC proxy candles. These are NOT the
official CF Benchmarks BRTI settlement observations. No trade execution.
"""
from __future__ import annotations
import json
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

from time_contracts import parse_utc_epoch_seconds
from pathlib import Path

BASE = "https://gateway.polymarket.us"
DATA = Path("data")
SNAPSHOTS = DATA / "background_observations.jsonl"
CANDLES = DATA / "proxy_candles.jsonl"
STATE = DATA / "active_contracts.json"
HEADERS = {"User-Agent": "BTC-Prediction-Lab/1.6", "Accept": "application/json"}
POLL_SECONDS = int(os.getenv("COLLECTOR_POLL_SECONDS", "5"))
RUNTIME_SECONDS = int(os.getenv("COLLECTOR_RUNTIME_SECONDS", "230"))


def get_json(url: str):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def list_rows(payload):
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("markets", "data", "results", "items"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
            if isinstance(value, dict):
                for nested in ("markets", "items", "results"):
                    if isinstance(value.get(nested), list):
                        return value[nested]
    return []


def to_epoch(value):
    if not value:
        return None
    try:
        return parse_utc_epoch_seconds(value, interval_seconds=300, field="market window boundary")
    except (TypeError, ValueError, OverflowError):
        return None


def discover_markets():
    found = []
    for offset in range(0, 1600, 200):
        query = urllib.parse.urlencode({
            "categories": "crypto", "active": "true", "closed": "false",
            "archived": "false", "limit": 200, "offset": offset,
        })
        batch = list_rows(get_json(f"{BASE}/v1/markets?{query}"))
        found.extend(batch)
        if len(batch) < 200:
            break
    selected = []
    for market in found:
        terms = market.get("assetPriceTerms") or {}
        asset = terms.get("asset") or {}
        if str(asset.get("symbol", "")).lower() != "btc":
            continue
        if "UP_DOWN" not in str(terms.get("marketType", "")).upper():
            continue
        if str(terms.get("indexSymbol", "")).upper() != "BRTI":
            continue
        start = to_epoch(terms.get("windowStart"))
        end = to_epoch(terms.get("windowEnd"))
        # The intended dashboard target is the five-minute contract only.
        if start is None or end is None or end - start != 300:
            continue
        opening = terms.get("priceToBeat")
        if isinstance(opening, dict):
            opening = opening.get("value")
        try:
            opening = float(opening)
        except (TypeError, ValueError):
            opening = None
        selected.append({
            "slug": market.get("slug"),
            "market_id": str(market.get("id", "")),
            "market": market.get("question") or market.get("title") or "BTC Up or Down 5m",
            "horizon": terms.get("horizon") or "5m",
            "window_start": terms.get("windowStart"),
            "window_end": terms.get("windowEnd"),
            "start_epoch": start,
            "end_epoch": end,
            "price_to_beat": opening,
        })
    return selected


def fetch_candles(start: int, end: int):
    if start >= end:
        return []
    query = urllib.parse.urlencode({
        "assets": "crypto:btc", "from": int(start), "to": int(end),
        "bucket": "ASSET_PRICE_BUCKET_1S",
    })
    payload = get_json(f"{BASE}/v1/asset-prices/history?{query}")
    series_list = payload.get("series", []) if isinstance(payload, dict) else []
    for series in series_list:
        if str((series.get("asset") or {}).get("symbol", "")).lower() != "btc":
            continue
        candles = []
        for candle in series.get("candles") or []:
            try:
                candles.append({
                    "timestamp": int(candle["timestamp"]),
                    "close": float(candle["close"]),
                    "tick_count": int(candle.get("tickCount", candle.get("tick_count", 0)) or 0),
                })
            except (KeyError, TypeError, ValueError):
                continue
        return candles
    return []


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return default


def append_jsonl(path: Path, record):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, separators=(",", ":")) + "\n")


def load_keys(path: Path, key_fields):
    keys = set()
    if not path.exists():
        return keys
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                item = json.loads(line)
                keys.add(tuple(item.get(field) for field in key_fields))
            except (json.JSONDecodeError, TypeError):
                continue
    return keys


def main():
    DATA.mkdir(exist_ok=True)
    SNAPSHOTS.touch(exist_ok=True)
    CANDLES.touch(exist_ok=True)
    tracked = read_json(STATE, {})
    if not isinstance(tracked, dict):
        tracked = {}
    candle_keys = load_keys(CANDLES, ("slug", "timestamp"))
    snapshot_keys = load_keys(SNAPSHOTS, ("slug", "observed_utc"))
    started = time.monotonic()
    next_discovery = 0.0
    market_count = 0
    candle_added = 0
    snapshots_added = 0
    api_errors = 0

    print(f"Starting repeated collector: runtime={RUNTIME_SECONDS}s poll={POLL_SECONDS}s")
    while time.monotonic() - started < RUNTIME_SECONDS:
        now = int(time.time())
        mono = time.monotonic()
        if mono >= next_discovery:
            try:
                for item in discover_markets():
                    tracked[item["slug"]] = item
                market_count = len(tracked)
                next_discovery = mono + 15
                print(f"Market discovery: {market_count} tracked five-minute BTC BRTI contracts")
            except Exception as exc:
                api_errors += 1
                print(f"Market discovery warning: {type(exc).__name__}: {exc}")
                next_discovery = mono + 15

        # Keep recently ended contracts briefly so the complete final minute can
        # be requested after the market closes and the API has time to publish it.
        tracked = {
            slug: item for slug, item in tracked.items()
            if now <= int(item["end_epoch"]) + 120
        }
        if tracked:
            earliest = min(max(int(item["start_epoch"]), int(item["end_epoch"]) - 65) for item in tracked.values())
            latest = min(now, max(int(item["end_epoch"]) for item in tracked.values()))
            try:
                candles = fetch_candles(earliest, latest)
                for slug, item in list(tracked.items()):
                    start, end = int(item["start_epoch"]), int(item["end_epoch"])
                    relevant = [c for c in candles if start <= c["timestamp"] < end]
                    closing = [c for c in relevant if end - 60 <= c["timestamp"] < end]
                    for candle in relevant:
                        key = (slug, candle["timestamp"])
                        if key in candle_keys:
                            continue
                        append_jsonl(CANDLES, {
                            "slug": slug, "market_id": item["market_id"],
                            "window_end": item["window_end"],
                            "timestamp": candle["timestamp"], "close": candle["close"],
                            "tick_count": candle["tick_count"],
                            "source": "Polymarket US public 1s BTC proxy; not official BRTI ticks",
                            "official": False,
                        })
                        candle_keys.add(key)
                        candle_added += 1

                    latest_candle = max(relevant, key=lambda x: x["timestamp"]) if relevant else None
                    closing_average = None
                    if now >= end + 5 and len(closing) >= 55:
                        closing_average = sum(c["close"] for c in closing) / len(closing)
                    delta = (closing_average - item["price_to_beat"]
                             if closing_average is not None and item["price_to_beat"] is not None else None)
                    observed = datetime.now(timezone.utc).isoformat()
                    snap_key = (slug, observed)
                    if snap_key not in snapshot_keys:
                        append_jsonl(SNAPSHOTS, {
                            "observed_utc": observed, "slug": slug,
                            "market_id": item["market_id"], "market": item["market"],
                            "horizon": item["horizon"], "window_start": item["window_start"],
                            "window_end": item["window_end"], "price_to_beat": item["price_to_beat"],
                            "latest_reference": latest_candle["close"] if latest_candle else None,
                            "latest_age_seconds": now - latest_candle["timestamp"] if latest_candle else None,
                            "closing_observation_count": len(closing),
                            "closing_proxy_average": closing_average,
                            "proxy_side": ("UP" if delta >= 0 else "DOWN") if delta is not None else None,
                            "proxy_delta": delta,
                            "official_outcome": "UNVERIFIED",
                            "source": "Polymarket US public 1s history proxy; not verified official 60 BRTI observations",
                        })
                        snapshot_keys.add(snap_key)
                        snapshots_added += 1
            except Exception as exc:
                api_errors += 1
                print(f"Price-history warning: {type(exc).__name__}: {exc}")

        STATE.write_text(json.dumps(tracked, indent=2), encoding="utf-8")
        time.sleep(max(1, POLL_SECONDS - (time.monotonic() - mono)))

    print("Collector finished")
    print(f"Tracked markets: {market_count}; new proxy candles: {candle_added}; snapshots: {snapshots_added}; API warnings: {api_errors}")
    print("Reminder: proxy data is not official BRTI settlement data and is not a trading signal.")


if __name__ == "__main__":
    main()
