"""Point-in-time 5m research comparison for ICT, SMC and price action.

Compares standalone specialists and their 2-of-3 ensemble with the existing
MELCHIOR baseline. This file is research-only and never modifies MELCHIOR.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v8_computers import melchior_technical
from v8_melchior_specialists import (
    ict_engine, price_action_engine, smc_engine, specialist_ensemble,
)

CANDLE_MS = 60_000
ENGINES = ("MELCHIOR_BASELINE", "ICT", "SMC", "PRICE_ACTION", "SPECIALIST_ENSEMBLE")


def _metrics(rows: pd.DataFrame) -> dict:
    active = rows[rows.direction.isin(["UP", "DOWN"])]
    n, total = len(active), len(rows)
    hits = int((active.direction == active.outcome).sum())
    up = active[active.outcome == "UP"]
    down = active[active.outcome == "DOWN"]
    recalls = []
    if len(up):
        recalls.append(float((up.direction == "UP").mean()))
    if len(down):
        recalls.append(float((down.direction == "DOWN").mean()))
    balanced = float(np.mean(recalls)) if len(recalls) == 2 else None
    if n:
        p = hits / n
        den = 1 + 1.96**2/n
        center = (p + 1.96**2/(2*n))/den
        half = 1.96*np.sqrt((p*(1-p)+1.96**2/(4*n))/n)/den
        interval = [round(max(0, center-half)*100, 2), round(min(1, center+half)*100, 2)]
    else:
        interval = None
    return {
        "contracts": int(total), "signals": int(n),
        "coverage_pct": round(100*n/total, 3) if total else 0.0,
        "accuracy_pct": round(100*hits/n, 3) if n else None,
        "balanced_accuracy_pct": round(100*balanced, 3) if balanced is not None else None,
        "accuracy_wilson_95_pct": interval,
        "correct": hits, "abstentions": int(total-n),
    }


def _paired_block_bootstrap(rows: pd.DataFrame, candidate: str,
                            baseline: str = "MELCHIOR_BASELINE",
                            reps: int = 500, block: int = 12, seed: int = 731) -> dict:
    pivot = rows.pivot(index="boundary_utc", columns="engine", values="direction").sort_index()
    labels = rows.drop_duplicates("boundary_utc").set_index("boundary_utc").outcome.reindex(pivot.index)
    paired = pivot[[baseline, candidate]].copy()
    paired["outcome"] = labels
    paired = paired[paired[baseline].isin(["UP", "DOWN"]) &
                    paired[candidate].isin(["UP", "DOWN"])]
    n = len(paired)
    if n < max(30, block*3):
        return {"matched_signals": int(n), "lift_pp": None, "ci_95_pp": None,
                "note": "Insufficient matched active signals for block bootstrap."}
    base_hit = (paired[baseline].to_numpy() == paired.outcome.to_numpy()).astype(float)
    cand_hit = (paired[candidate].to_numpy() == paired.outcome.to_numpy()).astype(float)
    diff = cand_hit - base_hit
    rng = np.random.default_rng(seed)
    blocks_needed = int(np.ceil(n/block))
    starts = np.arange(max(1, n-block+1))
    samples = np.empty(reps)
    for r in range(reps):
        idx = np.concatenate([np.arange(s, s+block) for s in rng.choice(starts, blocks_needed)])
        idx = idx[:n]
        samples[r] = float(np.mean(diff[idx]) * 100)
    return {
        "matched_signals": int(n),
        "lift_pp": round(float(np.mean(diff)*100), 3),
        "ci_95_pp": [round(float(np.quantile(samples, .025)), 3),
                     round(float(np.quantile(samples, .975)), 3)],
        "bootstrap_reps": reps, "block_length_contracts": block,
        "note": "Paired descriptive moving-block bootstrap; overlapping 5m outcomes remain serially dependent.",
    }


def run_research(candles_path: str, predictions_path: str, output_dir: str) -> dict:
    candles = pd.read_csv(candles_path)
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    if required-set(candles.columns):
        raise ValueError(f"Candle file missing: {sorted(required-set(candles.columns))}")
    candles["timestamp"] = pd.to_numeric(candles.timestamp, errors="raise").astype("int64")
    candles = candles.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    pred = pd.read_csv(predictions_path)
    if not {"boundary_utc", "outcome"}.issubset(pred.columns):
        raise ValueError("Prediction file must contain boundary_utc and outcome.")
    pred["boundary_utc"] = pd.to_datetime(pred.boundary_utc, utc=True, errors="coerce")
    pred["outcome"] = pred.outcome.astype(str).str.upper()
    pred = pred.dropna(subset=["boundary_utc"])
    pred = pred[pred.outcome.isin(["UP", "DOWN"])].sort_values("boundary_utc")
    timestamps = candles.timestamp.to_numpy(dtype="int64")
    records = []
    skipped = 0
    for row in pred.itertuples(index=False):
        boundary_ms = int(row.boundary_utc.timestamp()*1000)
        end = int(np.searchsorted(timestamps, boundary_ms, side="left"))
        history = candles.iloc[max(0, end-300):end].copy()
        expected = np.arange(boundary_ms-300*CANDLE_MS, boundary_ms, CANDLE_MS, dtype="int64")
        if len(history) != 300 or not np.array_equal(history.timestamp.to_numpy(dtype="int64"), expected):
            skipped += 1
            continue
        try:
            base = melchior_technical(history, now=row.boundary_utc)
            ict = ict_engine(history)
            smc = smc_engine(history)
            pa = price_action_engine(history)
            ensemble = specialist_ensemble([ict, smc, pa])
        except (ValueError, KeyError, IndexError, FloatingPointError):
            skipped += 1
            continue
        opinions = [
            ("MELCHIOR_BASELINE", base.direction),
            ("ICT", ict["direction"]), ("SMC", smc["direction"]),
            ("PRICE_ACTION", pa["direction"]),
            ("SPECIALIST_ENSEMBLE", ensemble["direction"]),
        ]
        for name, direction in opinions:
            records.append({
                "engine": name, "boundary_utc": row.boundary_utc.isoformat(),
                "outcome": row.outcome, "direction": direction,
                "abstain": direction == "NO TRADE", "is_probability": False,
            })
    if not records:
        raise ValueError("No eligible specialist research predictions were generated.")
    frame = pd.DataFrame(records)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output/"specialist_predictions.csv", index=False)
    scorecards = {name: _metrics(frame[frame.engine == name]) for name in ENGINES}
    comparisons = {
        name: _paired_block_bootstrap(frame[frame.engine.isin([name, "MELCHIOR_BASELINE"])], name)
        for name in ("ICT", "SMC", "PRICE_ACTION", "SPECIALIST_ENSEMBLE")
    }
    report = {
        "title": "V8 MELCHIOR specialist research — ICT, SMC and price action",
        "status": "standalone research only; not integrated into MELCHIOR",
        "data_source": "Coinbase BTC-USD 1m OHLCV; five-minute candle outcome proxy",
        "settlement_limitation": "Not official CF Benchmarks BRTI or Polymarket settlement.",
        "lookahead_control": "Exactly 300 contiguous, fully closed 1m candles strictly before each 5m boundary; all ICT/SMC/price-action calculations use only that history.",
        "pivot_control": "SMC swing pivots require two closed right-side candles before confirmation.",
        "evaluated_boundaries": int(frame.boundary_utc.nunique()),
        "skipped_boundaries": int(skipped),
        "scorecards": scorecards,
        "paired_comparison_vs_existing_melchior": comparisons,
        "promotion_rule": "No integration unless a specialist demonstrates robust out-of-sample incremental lift, useful coverage, balanced performance and stability across chronological folds.",
        "limitations": [
            "ICT/SMC terminology is operationalized as deterministic OHLCV proxies, not verified institutional order flow.",
            "No order book, true resting liquidity, news, funding or open-interest inputs.",
            "Overlapping 5m outcomes are serially dependent; bootstrap intervals are descriptive.",
            "No probability calibration, fees, spreads, slippage, fills or profitability claims.",
        ],
    }
    (output/"specialist_report.json").write_text(json.dumps(report, indent=2))
    pd.DataFrame([
        {"engine": name, **scorecards[name]} for name in ENGINES
    ]).to_csv(output/"specialist_scorecards.csv", index=False)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candles", default="backtest-results/btc_usd_1m.csv")
    parser.add_argument("--predictions", default="backtest-results/predictions.csv")
    parser.add_argument("--output-dir", default="specialist-results")
    args = parser.parse_args()
    print(json.dumps(run_research(args.candles, args.predictions, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
