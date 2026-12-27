"""Extended V6 validation: bootstrap sensitivity, calibration, temporal robustness, and data integrity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from v6_statistical_validation import _block_bootstrap, _prepare, _holm
from time_contracts import parse_epoch_milliseconds, parse_utc_epoch_seconds

CONTROL = "v4_logistic_15"
PRIMARY = "logistic_hgb_ensemble"


def _calibration(frame: pd.DataFrame, bins: int = 10) -> dict:
    y = frame.y.to_numpy(dtype=int)
    p = np.clip(frame.p.to_numpy(dtype=float), 1e-7, 1 - 1e-7)
    edges = np.linspace(0, 1, bins + 1)
    rows, ece = [], 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & ((p < edges[i + 1]) if i < bins - 1 else (p <= edges[i + 1]))
        n = int(mask.sum())
        if not n:
            continue
        observed, predicted = float(y[mask].mean()), float(p[mask].mean())
        ece += n / len(y) * abs(observed - predicted)
        rows.append({
            "bin": i + 1, "lower": round(float(edges[i]), 3),
            "upper": round(float(edges[i + 1]), 3), "count": n,
            "mean_predicted_up": round(predicted, 5),
            "observed_up_rate": round(observed, 5),
        })
    # Calibration intercept/slope from logistic recalibration; descriptive only.
    x = logit(p)
    slope, intercept = np.polyfit(x, y, 1) if len(np.unique(x)) > 1 else (float("nan"), float("nan"))
    return {
        "rows": len(y),
        "brier": round(float(np.mean((p - y) ** 2)), 6),
        "log_loss": round(float(-np.mean(y * np.log(p) + (1-y) * np.log(1-p))), 6),
        "expected_calibration_error_10_equal_width_bins": round(float(ece), 6),
        "calibration_slope_descriptive": round(float(slope), 5),
        "calibration_intercept_descriptive": round(float(intercept), 5),
        "reliability_bins": rows,
        "warning": "Bins and recalibration coefficients are descriptive on this holdout; do not tune thresholds on this same holdout."
    }


def _paired_accuracy(a: pd.DataFrame, b: pd.DataFrame) -> tuple[float, float]:
    y = a.y.to_numpy()
    ca = a.pred.to_numpy() == y
    cb = b.pred.to_numpy() == y
    return float(cb.mean() - ca.mean()), float(np.sum(cb & ~ca) + np.sum(ca & ~cb))


def _temporal_robustness(frames: dict[str, pd.DataFrame]) -> dict:
    base = frames[CONTROL].reset_index(drop=True)
    candidate = frames[PRIMARY].reset_index(drop=True)
    y = base.y.to_numpy()
    ca = base.pred.to_numpy() == y
    cb = candidate.pred.to_numpy() == y
    n = len(base)
    quartiles = []
    for name, idx in zip(("q1", "q2", "q3", "q4"), np.array_split(np.arange(n), 4)):
        quartiles.append({
            "period": name, "rows": len(idx),
            "candidate_accuracy_pct": round(float(cb[idx].mean()) * 100, 3),
            "control_accuracy_pct": round(float(ca[idx].mean()) * 100, 3),
            "delta_pp": round(float((cb[idx].mean() - ca[idx].mean()) * 100), 3)
        })
    chunks = []
    for i, idx in enumerate(np.array_split(np.arange(n), 6), start=1):
        chunks.append({
            "chunk": i, "rows": len(idx),
            "candidate_accuracy_pct": round(float(cb[idx].mean()) * 100, 3),
            "control_accuracy_pct": round(float(ca[idx].mean()) * 100, 3),
            "delta_pp": round(float((cb[idx].mean() - ca[idx].mean()) * 100), 3)
        })
    return {
        "chronological_quartiles": quartiles,
        "six_sequential_chunks": chunks,
        "positive_delta_quartiles": sum(x["delta_pp"] > 0 for x in quartiles),
        "positive_delta_chunks": sum(x["delta_pp"] > 0 for x in chunks),
        "interpretation": "Descriptive temporal stability check on one contiguous holdout; not independent regime replication."
    }


def _integrity_audit(candles_path: str, feature_predictions_path: str, holdout: pd.DataFrame) -> dict:
    candles = pd.read_csv(candles_path)
    features = pd.read_csv(feature_predictions_path)
    required_candles = {"timestamp", "open", "high", "low", "close", "volume"}
    required_features = {"boundary_utc", "outcome"}
    missing_c = sorted(required_candles - set(candles.columns))
    missing_f = sorted(required_features - set(features.columns))
    if missing_c or missing_f:
        raise ValueError(f"Integrity audit missing columns: candles={missing_c}, features={missing_f}")
    c = candles.copy()
    original_count = len(c)
    def _safe_epoch_ms(value):
        try:
            return parse_epoch_milliseconds(value, interval_ms=60_000, field="candle timestamp")
        except (TypeError, ValueError, OverflowError):
            return np.nan
    c["timestamp"] = c.timestamp.map(_safe_epoch_ms)
    for col in ("open", "high", "low", "close", "volume"):
        c[col] = pd.to_numeric(c[col], errors="coerce")
    invalid_numeric = int(c[list(required_candles)].isna().any(axis=1).sum())
    c = c.dropna(subset=list(required_candles)).sort_values("timestamp")
    duplicate_timestamps = int(c.timestamp.duplicated().sum())
    c = c.drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    ts = c.timestamp.to_numpy(dtype=np.int64)
    aligned = bool(np.all(ts % 60_000 == 0))
    gaps = int(np.sum(np.diff(ts) != 60_000)) if len(ts) > 1 else 0
    invalid_ohlc = int(((c.high < c[["open", "close"]].max(axis=1)) |
                        (c.low > c[["open", "close"]].min(axis=1)) |
                        (c[["open", "high", "low", "close"]] <= 0).any(axis=1) |
                        (c.volume < 0)).sum())
    lookup = c.set_index("timestamp")
    f = features.copy()
    def _safe_boundary_ms(value):
        try:
            return parse_utc_epoch_seconds(value, interval_seconds=300, field="feature boundary") * 1000
        except (TypeError, ValueError, OverflowError):
            return np.nan
    f["boundary_ms"] = f.boundary_utc.map(_safe_boundary_ms)
    valid_boundary = f.boundary_ms.notna()
    invalid_boundaries = int((~valid_boundary).sum())
    boundary_aligned = int(((f.boundary_ms % 300_000 != 0) & valid_boundary).sum())
    history_failures, outcome_failures, outcome_mismatches = 0, 0, 0
    for row in f.itertuples(index=False):
        if pd.isna(row.boundary_utc):
            continue
        b = int(row.boundary_ms)
        hist = np.arange(b - 300 * 60_000, b, 60_000, dtype=np.int64)
        future = np.arange(b, b + 5 * 60_000, 60_000, dtype=np.int64)
        if not all(int(t) in lookup.index for t in hist):
            history_failures += 1
        if not all(int(t) in lookup.index for t in future):
            outcome_failures += 1
            continue
        op = float(lookup.at[b, "open"])
        cl = float(lookup.at[b + 4 * 60_000, "close"])
        observed = "UP" if cl > op else "DOWN" if cl < op else "FLAT"
        if observed != str(row.outcome).upper():
            outcome_mismatches += 1
    # Per-model holdout alignment, duplicate keys, boundary validity, and chronology.
    per_model = {}
    for model, group in holdout.groupby("model"):
        valid_holdout_boundaries = group.boundary_utc.map(
            lambda value: _safe_boundary_ms(value)
        )
        per_model[str(model)] = {
            "rows": int(len(group)),
            "duplicate_row_indices": int(group.row_index.duplicated().sum()),
            "duplicate_boundaries": int(group.boundary_utc.duplicated().sum()),
            "invalid_or_misaligned_boundaries": int(valid_holdout_boundaries.isna().sum()),
            "training_label_leakage_rows": int((pd.to_numeric(group.max_training_label_index) >= pd.to_numeric(group.row_index)).sum()),
            "training_rows_exceed_prediction_index": int((pd.to_numeric(group.training_rows) > pd.to_numeric(group.row_index)).sum())
        }
    model_boundaries = {name: set(group.boundary_utc.astype(str)) for name, group in holdout.groupby("model")}
    model_indices = {name: set(pd.to_numeric(group.row_index).astype(int)) for name, group in holdout.groupby("model")}
    boundary_sets_match = len({tuple(sorted(v)) for v in model_boundaries.values()}) == 1
    row_index_sets_match = len({tuple(sorted(v)) for v in model_indices.values()}) == 1
    return {
        "candle_source": candles_path,
        "feature_predictions_source": feature_predictions_path,
        "candle_rows_raw": original_count,
        "candle_rows_after_numeric_filter_and_dedup": int(len(c)),
        "invalid_numeric_candle_rows": invalid_numeric,
        "duplicate_candle_timestamps": duplicate_timestamps,
        "minute_timestamp_alignment_pass": aligned,
        "nonconsecutive_minute_gaps": gaps,
        "invalid_ohlc_or_volume_rows": invalid_ohlc,
        "feature_rows": int(len(f)),
        "invalid_feature_boundaries": invalid_boundaries,
        "five_minute_boundary_alignment_failures": boundary_aligned,
        "missing_300_minute_lookback_windows": history_failures,
        "missing_five_minute_outcome_windows": outcome_failures,
        "feature_outcome_vs_candle_mismatches": outcome_mismatches,
        "holdout_models": per_model,
        "holdout_model_boundary_sets_match": boundary_sets_match,
        "holdout_model_row_index_sets_match": row_index_sets_match,
        "pass": bool(
            invalid_numeric == 0 and duplicate_timestamps == 0 and aligned
            and invalid_ohlc == 0 and invalid_boundaries == 0 and boundary_aligned == 0
            and history_failures == 0 and outcome_failures == 0 and outcome_mismatches == 0
            and boundary_sets_match and row_index_sets_match and all(
                v["duplicate_row_indices"] == 0 and v["duplicate_boundaries"] == 0
                and v["invalid_or_misaligned_boundaries"] == 0
                and v["training_label_leakage_rows"] == 0
                and v["training_rows_exceed_prediction_index"] == 0
                for v in per_model.values()
            )
        )
    }


def run(holdout_path: str, candles_path: str, features_path: str, output_dir: str,
        iterations: int = 5000, seed: int = 20261226) -> dict:
    raw = pd.read_csv(holdout_path)
    required = {"model", "row_index", "market_outcome", "probability_up", "boundary_utc",
                "training_rows", "max_training_label_index"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Holdout file missing required fields: {missing}")
    frames = {name: _prepare(group) for name, group in raw.groupby("model")}
    if CONTROL not in frames or PRIMARY not in frames:
        raise ValueError("V4 control and preselected primary ensemble are both required.")
    for name, frame in frames.items():
        if not np.array_equal(frame.row_index.to_numpy(), frames[CONTROL].row_index.to_numpy()):
            raise ValueError(f"Unmatched row indices in {name}.")
    a, b = frames[CONTROL], frames[PRIMARY]
    sensitivity = {}
    for block in (10, 30, 60):
        sensitivity[str(block)] = _block_bootstrap(a, b, block, iterations, seed + block)
    cal = {name: _calibration(frame) for name, frame in frames.items()}
    robustness = _temporal_robustness(frames)
    audit = _integrity_audit(candles_path, features_path, raw)
    delta, discordant = _paired_accuracy(a, b)
    report = {
        "experiment": "V6 extended validation package",
        "sample": {"holdout_rows": int(len(a)), "models": sorted(frames)},
        "test_1_bootstrap_sensitivity": {
            "block_lengths_rows": [10, 30, 60],
            "iterations_per_length": iterations,
            "results": sensitivity,
            "robust_positive_lower_bound": all(v["accuracy_delta_block_bootstrap_95_ci_pp"][0] > 0 for v in sensitivity.values())
        },
        "test_2_probability_calibration": cal,
        "test_3_walk_forward_temporal_robustness": robustness,
        "data_integrity_audit": audit,
        "primary_vs_control": {
            "accuracy_delta_pp": round(delta * 100, 3),
            "discordant_pairs": int(discordant),
            "primary_model": PRIMARY,
            "control_model": CONTROL
        },
        "v6_gate": {
            "integrity_pass": audit["pass"],
            "statistical_improvement_confirmed": bool(
                all(v["accuracy_delta_block_bootstrap_95_ci_pp"][0] > 0 for v in sensitivity.values())
            ),
            "decision": "V6_VALIDATION_COMPLETE_MOVE_TO_V7" if audit["pass"] else "V6_BLOCKED_DATA_INTEGRITY_REVIEW_REQUIRED"
        },
        "limitations": [
            "Bootstrap block lengths are sensitivity checks, not a guarantee of independence.",
            "Calibration metrics are evaluated on a single holdout and must not be used to tune and re-report on that same holdout.",
            "Temporal chunks are descriptive and cannot substitute for independent future regimes.",
            "Coinbase OHLCV remains an exchange proxy and may differ from Polymarket settlement index.",
            "No trade execution, fill, fee, slippage, or profitability validation is included."
        ]
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "v6_extended_report.json").write_text(json.dumps(report, indent=2))
    (out / "v6_extended_report.md").write_text(render_markdown(report))
    return report


def render_markdown(r: dict) -> str:
    lines = [
        "# V6 Extended Validation Report", "",
        f"- Holdout rows: {r['sample']['holdout_rows']}",
        f"- Models: {', '.join(r['sample']['models'])}",
        f"- V6 decision: **{r['v6_gate']['decision']}**", "",
        "## Test 1 — Bootstrap block-length sensitivity", "",
        "| Block length | Accuracy delta (pp) | 95% CI (pp) | Bootstrap p |",
        "|---:|---:|---:|---:|"
    ]
    for block, v in r["test_1_bootstrap_sensitivity"]["results"].items():
        ci = v["accuracy_delta_block_bootstrap_95_ci_pp"]
        lines.append(f"| {block} | {v['accuracy_delta_pp']} | {ci[0]} to {ci[1]} | {v['accuracy_delta_bootstrap_two_sided_p']} |")
    lines += ["", "## Test 2 — Probability calibration", "",
              "| Model | Brier | Log loss | ECE | Slope |",
              "|---|---:|---:|---:|---:|"]
    for model, v in r["test_2_probability_calibration"].items():
        lines.append(f"| {model} | {v['brier']} | {v['log_loss']} | {v['expected_calibration_error_10_equal_width_bins']} | {v['calibration_slope_descriptive']} |")
    lines += ["", "## Test 3 — Temporal robustness", "",
              "| Period | Rows | Candidate accuracy | V4 accuracy | Delta (pp) |",
              "|---|---:|---:|---:|---:|"]
    for v in r["test_3_walk_forward_temporal_robustness"]["chronological_quartiles"]:
        lines.append(f"| {v['period']} | {v['rows']} | {v['candidate_accuracy_pct']}% | {v['control_accuracy_pct']}% | {v['delta_pp']} |")
    lines += ["", "## Data integrity audit", "",
              f"- Audit pass: **{r['data_integrity_audit']['pass']}**",
              f"- Minute gaps: {r['data_integrity_audit']['nonconsecutive_minute_gaps']}",
              f"- Duplicate candle timestamps: {r['data_integrity_audit']['duplicate_candle_timestamps']}",
              f"- Invalid OHLC rows: {r['data_integrity_audit']['invalid_ohlc_or_volume_rows']}",
              f"- Missing lookback windows: {r['data_integrity_audit']['missing_300_minute_lookback_windows']}",
              f"- Missing outcome windows: {r['data_integrity_audit']['missing_five_minute_outcome_windows']}",
              f"- Candle/label mismatches: {r['data_integrity_audit']['feature_outcome_vs_candle_mismatches']}",
              "", "## Limitations", ""]
    lines += [f"- {x}" for x in r["limitations"]]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--holdout", default="v5-results/v5_holdout_predictions.csv")
    p.add_argument("--candles", default="backtest-results/btc_usd_1m.csv")
    p.add_argument("--features", default="backtest-results/predictions.csv")
    p.add_argument("--output-dir", default="v6-results")
    p.add_argument("--iterations", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20261226)
    a = p.parse_args()
    if a.iterations < 1000:
        raise ValueError("At least 1,000 bootstrap iterations are required.")
    print(json.dumps(run(a.holdout, a.candles, a.features, a.output_dir, a.iterations, a.seed), indent=2))


if __name__ == "__main__":
    main()
