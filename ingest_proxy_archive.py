"""Import completed proxy closing-window records into the durable journal.

Only complete-enough archived proxy summaries are imported. They remain
explicitly provisional and are never labeled as official BRTI observations.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from datetime import datetime, timezone

from journal_store import JournalStore
from time_contracts import parse_utc_epoch_seconds

DEFAULT_SNAPSHOTS = Path("data/background_observations.jsonl")


def _is_completed_proxy(record: dict) -> bool:
    try:
        count = int(record.get("closing_observation_count") or 0)
        average = float(record["closing_proxy_average"])
        opening = float(record["price_to_beat"])
        end_epoch = parse_utc_epoch_seconds(
            record["window_end"], interval_seconds=300, field="proxy window_end"
        )
        end = datetime.fromtimestamp(end_epoch, tz=timezone.utc)
    except (KeyError, TypeError, ValueError):
        return False
    return (
        count >= 55
        and average > 0
        and opening > 0
        and record.get("proxy_side") in {"UP", "DOWN"}
        and "not verified official" in str(record.get("source", "")).lower()
        and end.astimezone(timezone.utc) <= datetime.now(timezone.utc)
    )


def ingest_snapshot_file(path: Path, store: JournalStore) -> dict:
    """Import the latest eligible snapshot once per contract; safe to rerun."""
    latest = {}
    malformed = 0
    if not path.exists():
        return {"created": 0, "updated": 0, "eligible": 0, "malformed": 0}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                item = json.loads(line)
                key = (str(item.get("slug") or ""), str(item.get("window_end") or ""))
                if not all(key) or not _is_completed_proxy(item):
                    continue
                previous = latest.get(key)
                if previous is None or str(item.get("observed_utc", "")) > str(previous.get("observed_utc", "")):
                    latest[key] = item
            except (json.JSONDecodeError, TypeError):
                malformed += 1

    counts = {"created": 0, "updated": 0, "eligible": len(latest), "malformed": malformed}
    for (slug, window_end), item in latest.items():
        opening = float(item["price_to_beat"])
        average = float(item["closing_proxy_average"])
        coverage = int(item["closing_observation_count"])
        record = {
            "created_utc": item.get("observed_utc") or datetime.now(timezone.utc).isoformat(),
            "market": item.get("market") or "BTC Up or Down 5m",
            "slug": slug,
            "horizon": item.get("horizon") or "5m",
            "window_start": item.get("window_start"),
            "window_end": window_end,
            "price_to_beat": opening,
            "reference_latest": item.get("latest_reference"),
            "closing_average": average,
            "reference_side": item["proxy_side"],
            "reference_status": "provisional_proxy_average",
            "technical_score": None,
            "technical_side": "NOT SCORED · background collector",
            "seconds_left": 0,
            "engine_scores": None,
            "notes": (
                "Imported automatically from GitHub Actions archive. "
                f"Closing proxy coverage: {coverage}/60 observations. "
                "This is Polymarket US public 1-second history proxy data, "
                "NOT the official 60 CF Benchmarks BRTI observations. "
                "Official outcome must be checked against the settled market and manually verified."
            ),
        }
        result = store.save_automatic(record)
        counts[result] += 1
    return counts


def main() -> int:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        print("DATABASE_URL is not configured; skipping PostgreSQL ingestion.")
        return 0
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SNAPSHOTS
    store = JournalStore(database_url=database_url)
    result = ingest_snapshot_file(path, store)
    print(
        "Proxy journal ingestion complete: "
        f"{result['created']} created, {result['updated']} refreshed, "
        f"{result['eligible']} eligible contracts, {result['malformed']} malformed lines."
    )
    print("Imported records remain provisional proxy assessments, not official BRTI outcomes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
