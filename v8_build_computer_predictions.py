"""Build aligned, point-in-time MAGI opinions for the V8 holdout.

MELCHIOR replays only candles completed before each boundary. BALTHASAR uses
V5 prequential base forecasts plus the V8 meta output. CASPER abstains unless
a timestamped external archive contains fresh observations at that boundary.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from v8_casper_archive import load_archive, to_casper_signals
from v8_computers import balthasar_quantitative, casper_external, melchior_technical

BASE_MODELS = ("v4_logistic_15", "v5_logistic", "hist_gradient_boosting",
               "extra_trees", "logistic_hgb_ensemble")
CANDLE_MS = 60_000


def _casper_at(records: list[dict], boundary_s: float, max_age: float = 180):
    eligible = [r for r in records if r["captured_at"] <= boundary_s]
    if not eligible:
        return None
    current = eligible[-1]
    previous = eligible[-2] if len(eligible) > 1 else None
    if boundary_s-current["captured_at"] > max_age:
        return None
    signals = to_casper_signals(current, previous, max_age_seconds=max_age)
    return signals


def build(candles_path: str, v5_path: str, meta_path: str,
          output_path: str, casper_archive: str | None = None) -> pd.DataFrame:
    candles = pd.read_csv(candles_path)
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    if required-set(candles.columns):
        raise ValueError(f"Candle file missing columns: {sorted(required-set(candles.columns))}")
    candles["timestamp"] = pd.to_numeric(candles.timestamp, errors="raise").astype("int64")
    candles = candles.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    v5 = pd.read_csv(v5_path)
    needed = {"model", "boundary_utc", "market_outcome", "probability_up"}
    if needed-set(v5.columns):
        raise ValueError(f"V5 file missing columns: {sorted(needed-set(v5.columns))}")
    v5["boundary_utc"] = pd.to_datetime(v5.boundary_utc, utc=True)
    meta = pd.read_csv(meta_path)
    meta["boundary_utc"] = pd.to_datetime(meta.boundary_utc, utc=True)
    if meta.boundary_utc.duplicated().any():
        raise ValueError("Duplicate V8 meta test boundaries.")
    v5 = v5[v5.model.isin(BASE_MODELS)]
    grouped = v5.pivot(index="boundary_utc", columns="model", values="probability_up")
    if set(BASE_MODELS)-set(grouped.columns):
        raise ValueError("V5 base-model predictions are incomplete.")
    outcomes = v5.groupby("boundary_utc").market_outcome.nunique()
    if (outcomes != 1).any():
        raise ValueError("V5 outcomes disagree across models.")
    labels = v5.drop_duplicates("boundary_utc").set_index("boundary_utc").market_outcome
    aligned = meta.set_index("boundary_utc").join(grouped, how="inner")
    aligned = aligned.join(labels.rename("v5_market_outcome"), how="inner")
    if aligned.empty:
        raise ValueError("No aligned V5/V8 meta test rows.")
    if not aligned.market_outcome.astype(str).equals(aligned.v5_market_outcome.astype(str)):
        raise ValueError("V5 and V8 market outcome labels disagree.")
    aligned = aligned.drop(columns=["v5_market_outcome"])
    if not set(aligned.market_outcome).issubset({"UP", "DOWN"}):
        raise ValueError("Invalid market outcomes in aligned test data.")
    archives = load_archive(casper_archive) if casper_archive else []
    records = []
    timestamps = candles.timestamp.to_numpy(dtype="int64")
    for boundary, row in aligned.sort_index().iterrows():
        boundary_ms = int(boundary.timestamp()*1000)
        history = candles[(candles.timestamp < boundary_ms)].tail(300)
        complete = (len(history) == 300 and
                    np.array_equal(history.timestamp.to_numpy(dtype="int64"),
                                   np.arange(boundary_ms-300*CANDLE_MS,boundary_ms,CANDLE_MS,dtype="int64")))
        if complete:
            opinion = melchior_technical(history, now=boundary)
            mel_direction, mel_abstain, mel_score = opinion.direction, opinion.abstain, opinion.score
        else:
            mel_direction, mel_abstain, mel_score = "NO TRADE", True, 0.0
        model_probs = {name: float(row[name]) for name in BASE_MODELS}
        balthasar = balthasar_quantitative(model_probs, float(row["probability_up_meta"]))
        boundary_s = boundary.timestamp()
        casper_signals = _casper_at(archives, boundary_s) if archives else None
        if casper_signals is None:
            casper = casper_external({})
            casper.evidence.append("No fresh historical external snapshot available at this boundary.")
        else:
            casper = casper_external(casper_signals)
        for name, direction, abstain, score in (
            ("MELCHIOR", mel_direction, mel_abstain, mel_score),
            ("BALTHASAR", balthasar.direction, balthasar.abstain, balthasar.score),
            ("CASPER", casper.direction, casper.abstain, casper.score),
        ):
            records.append({
                "computer": name,
                "boundary_utc": boundary.isoformat(),
                "market_outcome": str(row["market_outcome"]),
                "direction": direction,
                "score": float(score),
                "abstain": bool(abstain),
                "probability_up": float(row["probability_up_meta"]) if name == "BALTHASAR" else np.nan,
                "is_probability": False,
                "data_available": bool(complete) if name == "MELCHIOR" else (
                    True if name == "BALTHASAR" else casper_signals is not None
                ),
            })
    result = pd.DataFrame(records)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candles", default="backtest-results/btc_usd_1m.csv")
    parser.add_argument("--v5", default="v5-results/v5_holdout_predictions.csv")
    parser.add_argument("--meta", default="v8-results/v8_final_predictions.csv")
    parser.add_argument("--casper-archive")
    parser.add_argument("--output", default="v8-results/v8_computer_predictions.csv")
    args = parser.parse_args()
    result = build(args.candles, args.v5, args.meta, args.output, args.casper_archive)
    print(f"Built {len(result):,} computer opinions across {result.boundary_utc.nunique():,} boundaries.")


if __name__ == "__main__":
    main()
