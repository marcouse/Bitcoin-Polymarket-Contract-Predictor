"""Chronological V2 vs V3 BTC five-minute walk-forward evaluation.

Uses only completed 1m candles available before each contract boundary.
The target is an exchange-candle proxy, not official BRTI settlement.
V3 is a predeclared confirmation gate over the unchanged V2 signal.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import ccxt
import numpy as np
import pandas as pd

from analysis_engines import analyze_multi_timeframe
from market_context import analyze_market_context

CANDLE_MS = 60_000
CONTRACT_MS = 300_000
HISTORY_LIMIT = 1_000


def fetch_history(days: int, output: str) -> pd.DataFrame:
    if days < 2:
        raise ValueError("Use at least two days of history.")
    exchange = ccxt.binance({"enableRateLimit": True, "timeout": 30000})
    symbol = "BTC/USDT"
    since = exchange.milliseconds() - days * 86_400_000
    rows: list[list[float]] = []
    while since < exchange.milliseconds():
        batch = exchange.fetch_ohlcv(symbol, timeframe="1m", since=since, limit=1000)
        if not batch:
            break
        rows.extend(batch)
        next_since = int(batch[-1][0]) + CANDLE_MS
        if next_since <= since:
            raise RuntimeError("Exchange pagination did not advance.")
        since = next_since
        if len(batch) < 1000:
            break
    if not rows:
        raise RuntimeError("Exchange returned no historical candles.")
    frame = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    frame = frame.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
    now_ms = exchange.milliseconds()
    frame = frame[frame["timestamp"] + CANDLE_MS <= now_ms].reset_index(drop=True)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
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
    if not np.isfinite(data[["open", "high", "low", "close", "volume"]].to_numpy()).all():
        raise ValueError("Candle data contains non-finite values.")
    by_ts = data.set_index("timestamp")
    start = int(data["timestamp"].iloc[0])
    end = int(data["timestamp"].iloc[-1])
    first_boundary = ((start + HISTORY_LIMIT * CANDLE_MS + CONTRACT_MS - 1) // CONTRACT_MS) * CONTRACT_MS
    records = []

    for boundary in range(first_boundary, end - CONTRACT_MS + 1, CONTRACT_MS):
        # Information set: only fully closed candles strictly before boundary.
        history = data[data["timestamp"] + CANDLE_MS <= boundary].tail(HISTORY_LIMIT)
        open_ts = boundary
        close_ts = boundary + CONTRACT_MS - CANDLE_MS
        if len(history) < 300 or open_ts not in by_ts.index or close_ts not in by_ts.index:
            continue
        opening = float(by_ts.loc[open_ts, "open"])
        closing = float(by_ts.loc[close_ts, "close"])
        if opening == closing:
            continue
        outcome = "UP" if closing > opening else "DOWN"
        now = pd.to_datetime(boundary, unit="ms", utc=True)
        try:
            layers = analyze_multi_timeframe(history, now=now)
            context = analyze_market_context(history)
        except (ValueError, KeyError, IndexError):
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
        })

    results = pd.DataFrame(records)
    if results.empty:
        raise ValueError("No eligible five-minute contracts could be evaluated.")
    report = {
        "method": "chronological walk-forward; 1m candles; 5m boundary decisions",
        "data_source": "Binance BTC/USDT OHLCV",
        "settlement_note": "Exchange-candle proxy only; not official BRTI or Polymarket settlement.",
        "lookahead_control": "Each decision uses only fully closed candles timestamped before its 5m boundary; outcome uses the subsequent 5m candle window.",
        "v2_baseline": summarize(results, "v2_decision"),
        "v3_confirmed": summarize(results, "v3_decision"),
        "v3_gate": "V2 direction must agree with V3 trend and momentum; V3 confirmation mode must be STANDARD.",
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
    parser.add_argument("--input", help="Existing 1m OHLCV CSV; otherwise fetch public Binance data.")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--output-dir", default="backtest-results")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.input:
        candles = pd.read_csv(args.input)
        source_file = args.input
    else:
        source_file = str(output_dir / "btc_usdt_1m.csv")
        candles = fetch_history(args.days, source_file)
    report, rows = walk_forward_backtest(candles)
    report["candles_file"] = source_file
    report["evaluated_at_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    (output_dir / "report.json").write_text(json.dumps(report, indent=2))
    rows.to_csv(output_dir / "predictions.csv", index=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
