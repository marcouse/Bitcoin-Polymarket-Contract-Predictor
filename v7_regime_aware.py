"""V7 regime-aware selective threshold experiment.

All calibration and threshold selection is chronological: each test fold uses
only earlier calibration/validation observations. Unsupported regimes abstain.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v7_robustness_validation import _apply, _fit_calibrator, _folds, _regimes
from v7_selective_prediction import PRIMARY, CONTROL, DEFAULT_THRESHOLDS, calibration_metrics, select_threshold


MIN_GLOBAL_SIGNALS = 50
MIN_REGIME_VALIDATION_ROWS = 80
MIN_REGIME_SIGNALS = 30
MIN_ACCURACY_PCT = 52.0


def _metric(y: np.ndarray, p: np.ndarray, active: np.ndarray) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    active = np.asarray(active, dtype=bool)
    pred = (p >= 0.5).astype(int)
    n = int(active.sum())
    return {
        "rows": int(len(y)),
        "signals": n,
        "coverage_pct": round(float(active.mean() * 100), 3) if len(y) else 0.0,
        "selective_accuracy_pct": round(float((pred[active] == y[active]).mean() * 100), 3) if n else None,
        "all_row_accuracy_pct": round(float((pred == y).mean() * 100), 3) if len(y) else None,
        "selective_brier": round(float(np.mean((p[active] - y[active]) ** 2)), 6) if n else None,
    }


def _choose_threshold(y, p, min_signals):
    if len(y) < min_signals:
        return None
    margin, _ = select_threshold(
        y, p, thresholds=DEFAULT_THRESHOLDS,
        min_signals=min_signals, min_accuracy_pct=MIN_ACCURACY_PCT,
    )
    return margin


def _paired_block_bootstrap(y, p, active_global, active_regime, folds,
                            iterations=3000, block=10, seed=20261229):
    """Bootstrap regime-aware minus global selective accuracy, paired by row."""
    arrays = []
    for start, end in folds:
        arrays.append((
            np.asarray(y[start:end], int),
            np.asarray(p[start:end], float),
            np.asarray(active_global[start:end], bool),
            np.asarray(active_regime[start:end], bool),
        ))

    def delta(sampled):
        gy, gp, ga, ra = [], [], [], []
        for yy, pp, ag, ar in sampled:
            gy.append(yy)
            gp.append(pp)
            ga.append(ag)
            ra.append(ar)
        yy = np.concatenate(gy)
        pp = np.concatenate(gp)
        ag = np.concatenate(ga)
        ar = np.concatenate(ra)
        if not ag.any() or not ar.any():
            return np.nan
        pred = pp >= 0.5
        return (np.mean(pred[ar] == yy[ar]) - np.mean(pred[ag] == yy[ag])) * 100

    observed = delta(arrays)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(iterations):
        sampled = []
        for yy, pp, ag, ar in arrays:
            n = len(yy)
            ix = []
            while len(ix) < n:
                begin = int(rng.integers(0, max(1, n - block + 1)))
                ix.extend(range(begin, min(begin + block, n)))
            ix = np.asarray(ix[:n], dtype=int)
            sampled.append((yy[ix], pp[ix], ag[ix], ar[ix]))
        value = delta(sampled)
        if np.isfinite(value):
            draws.append(value)
    if not draws or not np.isfinite(observed):
        return {"delta_pp": None, "ci95_pp": None, "p_two_sided": None,
                "iterations": len(draws), "block_rows": block}
    lo, hi = np.quantile(draws, [0.025, 0.975])
    centered = np.asarray(draws) - observed
    p_value = (np.sum(np.abs(centered) >= abs(observed)) + 1) / (len(draws) + 1)
    return {
        "delta_pp": round(float(observed), 3),
        "ci95_pp": [round(float(lo), 3), round(float(hi), 3)],
        "p_two_sided": round(float(p_value), 4),
        "iterations": len(draws),
        "block_rows": block,
    }


def run(predictions_path, candles_path, output_dir):
    raw = pd.read_csv(predictions_path)
    required = {"model", "row_index", "boundary_utc", "market_outcome", "probability_up"}
    if not required.issubset(raw.columns):
        raise ValueError(f"Missing prediction fields: {sorted(required - set(raw.columns))}")
    frame = raw[raw.model == PRIMARY].copy().sort_values("row_index").reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"Primary model not found: {PRIMARY}")
    frame["boundary_utc"] = pd.to_datetime(frame.boundary_utc, utc=True, errors="raise")
    y = (frame.market_outcome.astype(str).str.upper() == "UP").to_numpy(int)
    p = pd.to_numeric(frame.probability_up, errors="coerce").to_numpy(float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid primary-model probabilities")

    candles = pd.read_csv(candles_path)
    boundary_ms = frame.boundary_utc.map(lambda stamp: int(stamp.timestamp() * 1000)).to_numpy(np.int64)
    regimes = _regimes(candles, boundary_ms)
    if len(regimes) != len(frame):
        raise ValueError("Regime labels are not aligned with prediction rows")

    fold_specs = _folds(len(frame))
    test_y, test_p, global_active, regime_active = [], [], [], []
    fold_reports = []
    regime_threshold_counts = {}

    for fold_no, (vstart, tstart, tend) in enumerate(fold_specs, 1):
        cal_start = max(0, vstart - 500)
        cp, cy = p[cal_start:vstart], y[cal_start:vstart]
        vp, vy = p[vstart:tstart], y[vstart:tstart]
        tp, ty = p[tstart:tend], y[tstart:tend]
        calibrator = _fit_calibrator("platt", cp, cy)
        cv = _apply("platt", calibrator, vp)
        ct = _apply("platt", calibrator, tp)

        global_margin = _choose_threshold(vy, cv, MIN_GLOBAL_SIGNALS)
        val_regimes = regimes[vstart:tstart]
        test_regimes = regimes[tstart:tend]
        regime_margins = {}
        regime_validation_rows = {}
        for regime in sorted(set(val_regimes)):
            mask = np.asarray([r == regime for r in val_regimes], dtype=bool)
            regime_validation_rows["/".join(regime)] = int(mask.sum())
            if mask.sum() >= MIN_REGIME_VALIDATION_ROWS:
                margin = _choose_threshold(vy[mask], cv[mask], MIN_REGIME_SIGNALS)
                if margin is not None:
                    regime_margins[regime] = float(margin)

        global_mask = (np.abs(ct - 0.5) >= global_margin) if global_margin is not None else np.zeros(len(ty), bool)
        regime_mask = np.zeros(len(ty), dtype=bool)
        applied = []
        for i, regime in enumerate(test_regimes):
            margin = regime_margins.get(regime, global_margin)
            if margin is not None and abs(ct[i] - 0.5) >= margin:
                regime_mask[i] = True
            applied.append(None if margin is None else float(margin))

        test_y.extend(ty.tolist())
        test_p.extend(ct.tolist())
        global_active.extend(global_mask.tolist())
        regime_active.extend(regime_mask.tolist())
        fold_reports.append({
            "fold": fold_no,
            "calibration_rows": int(len(cy)),
            "validation_rows": int(len(vy)),
            "test_rows": int(len(ty)),
            "global_threshold": None if global_margin is None else float(global_margin),
            "regime_thresholds": {"/".join(k): v for k, v in regime_margins.items()},
            "regime_validation_rows": regime_validation_rows,
            "regime_specific_threshold_count": len(regime_margins),
            "fallback_rows": int(sum(r not in regime_margins for r in test_regimes)),
            "global_metrics": _metric(ty, ct, global_mask),
            "regime_aware_metrics": _metric(ty, ct, regime_mask),
        })
        for key in regime_margins:
            label = "/".join(key)
            regime_threshold_counts[label] = regime_threshold_counts.get(label, 0) + 1

    yy = np.asarray(test_y, int)
    pp = np.asarray(test_p, float)
    ga = np.asarray(global_active, bool)
    ra = np.asarray(regime_active, bool)
    global_metrics = _metric(yy, pp, ga)
    regime_metrics = _metric(yy, pp, ra)
    test_ranges = [(sum(x[2] for x in fold_specs[:i]), sum(x[2] for x in fold_specs[:i + 1]))
                   for i in range(len(fold_specs))]
    # Each fold has a 200-row test block; ranges are contiguous in the concatenated arrays.
    test_ranges = []
    cursor = 0
    for _, start, end in fold_specs:
        test_ranges.append((cursor, cursor + (end - start)))
        cursor += end - start

    bootstrap = _paired_block_bootstrap(yy, pp, ga, ra, test_ranges)
    report = {
        "experiment": "V7 regime-aware selective threshold experiment",
        "primary_model": PRIMARY,
        "control_model_reference": CONTROL,
        "data_rows": int(len(frame)),
        "test_rows": int(len(yy)),
        "regime_definitions": {
            "volatility": "HIGH_VOL if current 60-candle realized volatility exceeds the median of strictly earlier completed rolling-volatility observations; otherwise LOW_VOL",
            "trend": "TRENDING if absolute 60-candle return >= 0.15%; otherwise RANGE",
        },
        "policy": {
            "calibration": "Platt calibrator fit only on preceding observations",
            "threshold_selection": "Thresholds selected on each preceding validation block",
            "global_min_signals": MIN_GLOBAL_SIGNALS,
            "regime_min_validation_rows": MIN_REGIME_VALIDATION_ROWS,
            "regime_min_signals": MIN_REGIME_SIGNALS,
            "minimum_validation_accuracy_pct": MIN_ACCURACY_PCT,
            "unsupported_regime": "Fallback to validation-supported global threshold; otherwise NO_TRADE",
        },
        "global_baseline": global_metrics,
        "regime_aware": regime_metrics,
        "comparison": {
            "selective_accuracy_delta_pp": round(
                regime_metrics["selective_accuracy_pct"] - global_metrics["selective_accuracy_pct"], 3
            ) if regime_metrics["selective_accuracy_pct"] is not None and global_metrics["selective_accuracy_pct"] is not None else None,
            "coverage_delta_pp": round(regime_metrics["coverage_pct"] - global_metrics["coverage_pct"], 3),
            "paired_block_bootstrap_accuracy_delta": bootstrap,
        },
        "regime_threshold_support_folds": regime_threshold_counts,
        "folds": fold_reports,
        "limitations": [
            "This is a development experiment on the existing historical source window, not independent future-market replication.",
            "Regime thresholds are selected from small validation blocks and are subject to sampling noise.",
            "Fallback to the global threshold is used when a regime-specific threshold lacks validation support.",
            "Coinbase candle regimes may differ from Polymarket settlement-index conditions.",
            "Accuracy and coverage do not establish positive expected value or profitability after execution costs.",
        ],
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "v7_regime_aware_report.json").write_text(json.dumps(report, indent=2))
    (out / "v7_regime_aware_report.md").write_text("# V7 Regime-Aware Experiment\n\n" + json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="v5-results/v5_holdout_predictions.csv")
    parser.add_argument("--candles", default="backtest-results/btc_usd_1m.csv")
    parser.add_argument("--output-dir", default="v7-results")
    args = parser.parse_args()
    run(args.predictions, args.candles, args.output_dir)
