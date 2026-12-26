"""Chronological V2 vs V3 BTC five-minute walk-forward evaluation.

Uses only completed 1m candles available before each contract boundary.
The target is an exchange-candle proxy, not official BRTI settlement.
V3 is a predeclared confirmation gate over the unchanged V2 signal.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import time
import requests
import numpy as np
import pandas as pd

from analysis_engines import analyze_multi_timeframe
from market_context import analyze_market_context
from adaptive_learning import extract_features
from v5_features import extract_v5_features

CANDLE_MS = 60_000
CONTRACT_MS = 300_000
HISTORY_LIMIT = 1_000


def fetch_history(days: int, output: str) -> pd.DataFrame:
    """Fetch public Coinbase Exchange BTC-USD 1m candles in <=300-candle pages."""
    if days < 2:
        raise ValueError("Use at least two days of history.")
    base_url = "https://api.exchange.coinbase.com"
    product = "BTC-USD"
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Bitcoin-Polymarket-Contract-Predictor/1.0",
        "Accept": "application/json",
    })
    now = pd.Timestamp.now(tz="UTC").floor("min")
    start = now - pd.Timedelta(days=days)
    rows: list[list[float]] = []
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Reuse a restored GitHub Actions cache and fetch only candles after its
    # latest complete minute. Keep the requested window, not older cache rows.
    if output_path.exists():
        cached = pd.read_csv(output_path)
        required = {"timestamp", "open", "high", "low", "close", "volume"}
        if required.issubset(cached.columns) and not cached.empty:
            cached["timestamp"] = pd.to_numeric(cached["timestamp"], errors="coerce")
            cached = cached.dropna(subset=["timestamp"])
            cutoff_ms = int(start.timestamp() * 1000)
            cached = cached[cached["timestamp"] >= cutoff_ms]
            rows.extend(cached[["timestamp", "open", "high", "low", "close", "volume"]].values.tolist())
            if rows:
                cursor = pd.Timestamp(int(max(r[0] for r in rows)), unit="ms", tz="UTC") + pd.Timedelta(minutes=1)
                print(f"Loaded {len(rows):,} cached candles; resuming from {cursor.isoformat()}.", flush=True)
            else:
                cursor = start
        else:
            cursor = start
    else:
        cursor = start
    page = pd.Timedelta(minutes=300)
    total_pages = int(np.ceil((now - start) / page))
    page_number = 0
    started = time.monotonic()
    print(
        f"Coinbase fetch starting: {days} days, approximately {total_pages} pages "
        f"of up to 300 candles each.",
        flush=True,
    )
    while cursor < now:
        page_end = min(cursor + page, now)
        params = {
            "granularity": 60,
            "start": cursor.isoformat().replace("+00:00", "Z"),
            "end": page_end.isoformat().replace("+00:00", "Z"),
        }
        batch = None
        for attempt in range(1, 6):
            try:
                response = session.get(
                    f"{base_url}/products/{product}/candles",
                    params=params,
                    timeout=(10, 30),
                )
                response.raise_for_status()
                batch = response.json()
                if not isinstance(batch, list):
                    raise RuntimeError(
                        f"Unexpected Coinbase candle response: {batch!r}"
                    )
                break
            except (requests.RequestException, ValueError) as exc:
                if attempt == 5:
                    raise RuntimeError(
                        f"Coinbase candle page {page_number + 1}/{total_pages} "
                        f"failed after {attempt} attempts: {exc}"
                    ) from exc
                delay = min(2 ** (attempt - 1), 16)
                print(
                    f"Coinbase page {page_number + 1}/{total_pages} failed "
                    f"(attempt {attempt}/5): {exc}; retrying in {delay}s.",
                    flush=True,
                )
                time.sleep(delay)

        # Coinbase rows: [time, low, high, open, close, volume].
        for candle in batch:
            if len(candle) != 6:
                continue
            ts, low, high, opening, closing, volume = candle
            rows.append([
                int(ts) * 1000, float(opening), float(high),
                float(low), float(closing), float(volume),
            ])
        cursor = page_end
        page_number += 1

        # Persist a recoverable checkpoint every 25 pages (~5 days).
        if page_number % 25 == 0:
            checkpoint = pd.DataFrame(
                rows,
                columns=["timestamp", "open", "high", "low", "close", "volume"],
            ).drop_duplicates("timestamp", keep="last").sort_values("timestamp")
            checkpoint.to_csv(output_path, index=False)
            elapsed = time.monotonic() - started
            print(
                f"Coinbase progress: {page_number}/{total_pages} pages; "
                f"{len(checkpoint):,} unique candles; {elapsed:.1f}s elapsed.",
                flush=True,
            )
        time.sleep(0.12)

    if not rows:
        raise RuntimeError("Coinbase returned no BTC-USD historical candles.")
    frame = pd.DataFrame(
        rows, columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    frame = frame.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
    frame = frame[frame["timestamp"] + CANDLE_MS <= int(now.timestamp() * 1000)]
    frame = frame.reset_index(drop=True)
    frame.to_csv(output_path, index=False)
    elapsed = time.monotonic() - started
    print(
        f"Coinbase fetch complete: {page_number}/{total_pages} pages; "
        f"{len(frame):,} unique candles; {elapsed:.1f}s elapsed.",
        flush=True,
    )
    return frame


def v3_confirmation_gate(v2_decision: str, context: dict) -> str:
    """Keep a V2 signal only when independent V3 context confirms its direction."""
    if v2_decision not in {"UP", "DOWN"}:
        return "NO TRADE"
    if context.get("confirmation_mode") != "STANDARD":
        return "NO TRADE"
    expected_alignment = "BULLISH" if v2_decision == "UP" else "BEARISH"
    if context.get("trend_alignment") != expected_alignment:
        return "NO TRADE"
    momentum = str(context.get("momentum_state", ""))
    if v2_decision == "UP" and not momentum.startswith("UPSIDE_"):
        return "NO TRADE"
    if v2_decision == "DOWN" and not momentum.startswith("DOWNSIDE_"):
        return "NO TRADE"
    return v2_decision


def wilson_interval(hits: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return (float("nan"), float("nan"))
    p = hits / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    margin = z * np.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def summarize(rows: pd.DataFrame, decision_column: str) -> dict:
    eligible = rows[rows[decision_column].isin(["UP", "DOWN"])]
    n = len(eligible)
    hits = int((eligible[decision_column] == eligible["outcome"]).sum())
    lo, hi = wilson_interval(hits, n)
    return {
        "contracts": int(len(rows)),
        "signals": int(n),
        "coverage_pct": round(n / len(rows) * 100, 2) if len(rows) else 0.0,
        "correct": hits,
        "accuracy_pct": round(hits / n * 100, 2) if n else None,
        "accuracy_wilson_95_pct": [round(lo * 100, 2), round(hi * 100, 2)] if n else None,
        "no_trade": int(len(rows) - n),
    }


def has_contiguous_history(history: pd.DataFrame, boundary_ms: int, count: int = 300) -> bool:
    """Require exactly count consecutive completed minute bars before a boundary."""
    expected = np.arange(boundary_ms - count * CANDLE_MS, boundary_ms, CANDLE_MS, dtype="int64")
    actual = history["timestamp"].to_numpy(dtype="int64")
    return len(actual) == count and np.array_equal(actual, expected)


def has_complete_outcome_window(by_timestamp: pd.DataFrame, boundary_ms: int) -> bool:
    """Require all five 1m candles in the five-minute outcome window."""
    expected = range(boundary_ms, boundary_ms + CONTRACT_MS, CANDLE_MS)
    return all(ts in by_timestamp.index for ts in expected)


def walk_forward_backtest(candles: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required.difference(candles.columns)
    if missing:
        raise ValueError(f"Missing candle columns: {', '.join(sorted(missing))}")
    data = candles[list(required)].copy()
    data["timestamp"] = pd.to_numeric(data["timestamp"], errors="coerce")
    for col in ["open", "high", "low", "close", "volume"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna().drop_duplicates("timestamp", keep="last").sort_values("timestamp").reset_index(drop=True)
    if len(data) < 400:
        raise ValueError("At least 400 one-minute candles are required for warm-up and evaluation.")
    numeric = data[["open", "high", "low", "close", "volume"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Candle data contains non-finite values.")
    if (data[["open", "high", "low", "close"]] <= 0).any().any() or (data["volume"] < 0).any():
        raise ValueError("Candle prices must be positive and volume cannot be negative.")
    if (data["high"] < data[["open", "close"]].max(axis=1)).any() or (data["low"] > data[["open", "close"]].min(axis=1)).any():
        raise ValueError("Candle OHLC ranges are invalid.")
    if (data["timestamp"] % CANDLE_MS != 0).any():
        raise ValueError("Candle timestamps must align to exact UTC minute boundaries.")
    # A sorted timestamp index makes each 300-candle lookback a bounded slice.
    # The previous boolean filter scanned all ~345k candles for every 5m row.
    by_ts = data.set_index("timestamp").sort_index()
    start = int(by_ts.index[0])
    end = int(by_ts.index[-1])
    first_boundary = ((start + HISTORY_LIMIT * CANDLE_MS + CONTRACT_MS - 1) // CONTRACT_MS) * CONTRACT_MS
    boundaries = range(first_boundary, end - CONTRACT_MS + 1, CONTRACT_MS)
    total_boundaries = len(boundaries)
    records = []
    skipped_history_gap = 0
    skipped_outcome_gap = 0
    skipped_flat_outcome = 0
    skipped_analysis_error = 0
    loop_started = time.monotonic()
    checkpoint_path = Path("backtest-results/predictions_checkpoint.csv")

    for boundary_number, boundary in enumerate(boundaries, start=1):
        # Information set: exactly the 300 fully closed candles immediately
        # before the boundary. Sorted-index slicing is O(log N + 300), not O(N).
        history = by_ts.loc[
            boundary - 300 * CANDLE_MS : boundary - CANDLE_MS
        ].reset_index()
        open_ts = boundary
        close_ts = boundary + CONTRACT_MS - CANDLE_MS
        if not has_contiguous_history(history, boundary, count=300):
            skipped_history_gap += 1
            continue
        if not has_complete_outcome_window(by_ts, boundary):
            skipped_outcome_gap += 1
            continue
        opening = float(by_ts.at[open_ts, "open"])
        closing = float(by_ts.at[close_ts, "close"])
        if opening == closing:
            skipped_flat_outcome += 1
            continue
        outcome = "UP" if closing > opening else "DOWN"
        now = pd.to_datetime(boundary, unit="ms", utc=True)
        try:
            layers = analyze_multi_timeframe(history, now=now)
            context = analyze_market_context(history)
            features = {**extract_features(history), **extract_v5_features(history)}
        except (ValueError, KeyError, IndexError):
            skipped_analysis_error += 1
            continue
        v2 = layers["combined"]["decision"]
        v3 = v3_confirmation_gate(v2, context)
        records.append({
            "boundary_utc": now.isoformat(),
            "open_proxy": opening,
            "close_proxy": closing,
            "return_bps": round((closing / opening - 1) * 10_000, 4),
            "outcome": outcome,
            "v2_decision": v2,
            "v3_decision": v3,
            "regime": context["regime"],
            "volatility_regime": context["volatility_regime"],
            "confirmation_mode": context["confirmation_mode"],
            "momentum_state": context["momentum_state"],
            **features,
        })

        if boundary_number % 500 == 0:
            elapsed = time.monotonic() - loop_started
            print(
                f"Feature progress: {boundary_number:,}/{total_boundaries:,} "
                f"boundaries; {len(records):,} evaluated; "
                f"{elapsed:.1f}s elapsed.",
                flush=True,
            )
        if len(records) and len(records) % 1000 == 0:
            pd.DataFrame(records).to_csv(checkpoint_path, index=False)
            print(
                f"Saved feature checkpoint: {len(records):,} prediction rows.",
                flush=True,
            )

    elapsed = time.monotonic() - loop_started
    print(
        f"Feature generation complete: {total_boundaries:,} boundaries; "
        f"{len(records):,} evaluated; {elapsed:.1f}s elapsed; "
        f"skipped gaps/flat/errors="
        f"{skipped_history_gap:,}/{skipped_outcome_gap:,}/"
        f"{skipped_flat_outcome:,}/{skipped_analysis_error:,}.",
        flush=True,
    )
    results = pd.DataFrame(records)
    if results.empty:
        raise ValueError("No eligible five-minute contracts could be evaluated.")
    report = {
        "method": "chronological walk-forward; 1m candles; 5m boundary decisions",
        "data_source": "Coinbase Exchange BTC-USD OHLCV",
        "settlement_note": "Exchange-candle proxy only; not official BRTI or Polymarket settlement.",
        "lookahead_control": "Each decision uses only fully closed candles timestamped before its 5m boundary; outcome uses the subsequent 5m candle window.",
        "v2_baseline": summarize(results, "v2_decision"),
        "v3_confirmed": summarize(results, "v3_decision"),
        "v3_gate": "V2 direction must agree with V3 trend and momentum; V3 confirmation mode must be STANDARD.",
        "data_quality": {
            "input_candles": int(len(data)),
            "evaluated_contracts": int(len(results)),
            "skipped_history_gap": int(skipped_history_gap),
            "skipped_outcome_gap": int(skipped_outcome_gap),
            "skipped_flat_outcome": int(skipped_flat_outcome),
            "history_policy": "Requires 300 consecutive complete 1m candles immediately before each contract boundary.",
            "outcome_policy": "Requires all five 1m candles in the subsequent contract window; missing minutes are never interpolated.",
        },
        "by_regime": {},
    }
    for regime, group in results.groupby("regime"):
        report["by_regime"][str(regime)] = {
            "v2": summarize(group, "v2_decision"),
            "v3": summarize(group, "v3_decision"),
        }
    return report, results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", help="Existing 1m OHLCV CSV; otherwise fetch public Coinbase Exchange data.")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--output-dir", default="backtest-results")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.input:
        candles = pd.read_csv(args.input)
        source_file = args.input
    else:
        source_file = str(output_dir / "btc_usd_1m.csv")
        candles = fetch_history(args.days, source_file)
    report, rows = walk_forward_backtest(candles)
    report["candles_file"] = source_file
    report["evaluated_at_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    (output_dir / "report.json").write_text(json.dumps(report, indent=2))
    rows.to_csv(output_dir / "predictions.csv", index=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
