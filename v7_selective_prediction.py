"""V7 chronological probability calibration and selective-prediction research."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

PRIMARY = "logistic_hgb_ensemble"  # Preselected by V6 validation.
CONTROL = "v4_logistic_15"
REQUIRED = {"model", "row_index", "market_outcome", "probability_up", "boundary_utc"}
DEFAULT_THRESHOLDS = (0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15)


def wilson_interval(hits, total, z=1.96):
    if total <= 0:
        return None
    p = hits / total
    den = 1 + z*z/total
    center = (p + z*z/(2*total))/den
    margin = z*np.sqrt((p*(1-p)+z*z/(4*total))/total)/den
    return [round(max(0, center-margin)*100, 3), round(min(1, center+margin)*100, 3)]


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-5, 1-1e-5)
    return np.log(p/(1-p)).reshape(-1, 1)


def fit_platt(probabilities, labels):
    p, y = np.asarray(probabilities, float), np.asarray(labels, int)
    if len(p) < 100 or len(np.unique(y)) != 2 or not np.isfinite(p).all():
        raise ValueError("Calibration block needs 100 finite predictions and both outcomes.")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilities must be in [0, 1].")
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000).fit(_logit(p), y)
    if float(model.coef_[0, 0]) <= 0:
        raise ValueError("Non-monotonic calibration mapping; refusing to invert confidence.")
    return model


def calibration_metrics(labels, probabilities):
    y = np.asarray(labels, int)
    p = np.clip(np.asarray(probabilities, float), 1e-7, 1-1e-7)
    if not len(y):
        raise ValueError("Cannot score an empty calibration segment.")
    bins, ece = [], 0.0
    for lo in np.linspace(0, .9, 10):
        hi = lo + .1
        mask = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        count = int(mask.sum())
        if count:
            pred, obs = float(p[mask].mean()), float(y[mask].mean())
            ece += count/len(y)*abs(pred-obs)
            bins.append({"lower": round(float(lo), 2), "upper": round(float(hi), 2),
                         "count": count, "mean_predicted_up": round(pred, 5),
                         "observed_up_rate": round(obs, 5)})
    return {"rows": len(y), "brier_score": round(float(np.mean((p-y)**2)), 6),
            "log_loss": round(float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))), 6),
            "ece_10_equal_width_bins": round(float(ece), 6),
            "mean_predicted_up_probability": round(float(p.mean()), 6),
            "observed_up_rate": round(float(y.mean()), 6), "reliability_bins": bins}


def selective_metrics(labels, probabilities, margin):
    y, p = np.asarray(labels, int), np.asarray(probabilities, float)
    active = np.abs(p-.5) >= margin
    n = int(active.sum())
    hits = int(((p[active] >= .5).astype(int) == y[active]).sum()) if n else 0
    acc = hits/n if n else None
    return {"margin_from_50": round(float(margin), 3), "signals": n,
            "coverage_pct": round(n/len(y)*100, 3) if len(y) else 0,
            "correct": hits, "accuracy_pct": round(acc*100, 3) if acc is not None else None,
            "accuracy_wilson_95_pct": wilson_interval(hits, n)}


def select_threshold(labels, probabilities, thresholds=DEFAULT_THRESHOLDS,
                     min_signals=100, min_accuracy_pct=55.0):
    curve = [selective_metrics(labels, probabilities, t) for t in thresholds]
    eligible = [x for x in curve if x["signals"] >= min_signals
                and x["accuracy_pct"] is not None
                and x["accuracy_pct"] >= min_accuracy_pct
                and x["accuracy_wilson_95_pct"][0] > 50.0]
    if not eligible:
        return None, curve
    best = max(eligible, key=lambda x: (x["coverage_pct"], x["margin_from_50"]))
    return float(best["margin_from_50"]), curve


def prepare(path):
    raw = pd.read_csv(path)
    missing = sorted(REQUIRED-set(raw.columns))
    if missing:
        raise ValueError(f"Input missing required columns: {missing}")
    raw = raw.copy()
    raw["probability_up"] = pd.to_numeric(raw.probability_up, errors="coerce")
    raw["row_index"] = pd.to_numeric(raw.row_index, errors="coerce")
    raw["market_outcome"] = raw.market_outcome.astype(str).str.upper()
    raw["boundary_utc"] = pd.to_datetime(raw.boundary_utc, utc=True, errors="coerce")
    if raw[["probability_up", "row_index", "boundary_utc"]].isna().any().any():
        raise ValueError("Invalid probability, row index, or timestamp.")
    if not raw.market_outcome.isin(["UP", "DOWN"]).all() or not raw.probability_up.between(0, 1).all():
        raise ValueError("Only resolved UP/DOWN outcomes and probabilities in [0, 1] are allowed.")
    frames = {}
    for name, group in raw.groupby("model"):
        frame = group.sort_values("row_index").reset_index(drop=True)
        if frame.row_index.duplicated().any() or frame.boundary_utc.duplicated().any():
            raise ValueError(f"Duplicate prediction index or boundary for {name}.")
        if not frame.row_index.is_monotonic_increasing or not frame.boundary_utc.is_monotonic_increasing:
            raise ValueError(f"Non-chronological predictions for {name}.")
        frames[str(name)] = frame
    if PRIMARY not in frames or CONTROL not in frames:
        raise ValueError("Required V6 primary and V4 control models are missing.")
    keys = frames[PRIMARY][["row_index", "boundary_utc", "market_outcome"]].reset_index(drop=True)
    for name in (PRIMARY, CONTROL):
        if not keys.equals(frames[name][["row_index", "boundary_utc", "market_outcome"]].reset_index(drop=True)):
            raise ValueError(f"Primary/control rows are not aligned: {name}.")
    return frames


def evaluate_model(frame, calibration_fraction=.40, selection_fraction=.30,
                   min_signals=100, min_accuracy_pct=55.0):
    n = len(frame)
    if not .25 <= calibration_fraction <= .60 or not .15 <= selection_fraction <= .40:
        raise ValueError("Calibration/selection fractions outside safe ranges.")
    cal_end = int(n*calibration_fraction)
    select_end = int(n*(calibration_fraction+selection_fraction))
    if cal_end < 100 or select_end-cal_end < min_signals or n-select_end < 100:
        raise ValueError(f"Insufficient rows for chronological V7 split: {n}.")
    y = (frame.market_outcome.to_numpy() == "UP").astype(int)
    p = frame.probability_up.to_numpy(float)
    calibrator = fit_platt(p[:cal_end], y[:cal_end])
    calibrated = calibrator.predict_proba(_logit(p))[:, 1]
    margin, curve = select_threshold(y[cal_end:select_end], calibrated[cal_end:select_end],
                                     min_signals=min_signals, min_accuracy_pct=min_accuracy_pct)
    raw_margin, raw_curve = select_threshold(y[cal_end:select_end], p[cal_end:select_end],
                                             min_signals=min_signals, min_accuracy_pct=min_accuracy_pct)
    final_y, final_p, final_raw = y[select_end:], calibrated[select_end:], p[select_end:]
    if margin is None:
        decisions = np.full(len(final_p), "NO_TRADE", dtype=object)
        final_selective = {"margin_from_50": None, "signals": 0, "coverage_pct": 0.0,
                           "correct": 0, "accuracy_pct": None, "accuracy_wilson_95_pct": None}
    else:
        decisions = np.where(final_p >= .5, "UP", "DOWN").astype(object)
        decisions[np.abs(final_p-.5) < margin] = "NO_TRADE"
        final_selective = selective_metrics(final_y, final_p, margin)
    if raw_margin is None:
        raw_selective = {"margin_from_50": None, "signals": 0, "coverage_pct": 0.0,
                         "correct": 0, "accuracy_pct": None, "accuracy_wilson_95_pct": None}
    else:
        raw_selective = selective_metrics(final_y, final_raw, raw_margin)
    final_rows = frame.iloc[select_end:][["row_index", "boundary_utc", "market_outcome"]].copy()
    final_rows["probability_up_raw"] = final_raw
    final_rows["probability_up_calibrated"] = final_p
    final_rows["decision"] = decisions
    final_rows["threshold_margin"] = margin
    return {"model": str(frame.model.iloc[0]),
            "split": {"total_rows": n, "calibration_rows": cal_end,
                      "threshold_selection_rows": select_end-cal_end,
                      "untouched_final_rows": n-select_end},
            "calibrator": {"type": "Platt logistic calibration on logit(probability)",
                           "intercept": round(float(calibrator.intercept_[0]), 6),
                           "slope": round(float(calibrator.coef_[0, 0]), 6), "fit_rows": cal_end},
            "threshold_rule": {"selection": "Highest validation coverage among fixed margins with >=55% accuracy, >=100 signals, and Wilson 95% lower bound >50%.",
                               "minimum_validation_signals": min_signals,
                               "minimum_validation_accuracy_pct": min_accuracy_pct,
                               "calibrated_margin": margin, "raw_margin": raw_margin,
                               "calibrated_validation_curve": curve, "raw_validation_curve": raw_curve},
            "final_calibration_metrics_raw": calibration_metrics(final_y, final_raw),
            "final_calibration_metrics_calibrated": calibration_metrics(final_y, final_p),
            "final_selective_metrics_calibrated": final_selective,
            "final_selective_metrics_raw": raw_selective,
            "final_directional_accuracy_all_rows_pct": round(float(np.mean((final_p >= .5) == (final_y == 1)))*100, 3),
            "final_no_trade_rate_pct": round(float(np.mean(decisions == "NO_TRADE"))*100, 3),
            "final_prediction_rows": final_rows}


def run(input_path, output_dir, calibration_fraction=.40, selection_fraction=.30,
        min_signals=100, min_accuracy_pct=55.0):
    frames = prepare(input_path)
    evaluated = {name: evaluate_model(frames[name], calibration_fraction, selection_fraction,
                                      min_signals, min_accuracy_pct) for name in (PRIMARY, CONTROL)}
    report = {"experiment": "V7 chronological selective prediction and probability calibration",
              "primary_model_preselected_by_v6": PRIMARY, "control_model": CONTROL,
              "model_results": {}, "selection_protocol": "Chronological 40/30/30 split: fit calibrator on first 40%; choose abstention threshold on next 30%; report only on final 30%.",
              "interpretation": "Predictive selectivity only; contract prices, fees, spreads, slippage, fills, and profitability are not modeled.",
              "limitations": ["V7 reuses V6's prequential holdout; this is a development-stage secondary split, not a fresh independent market period.",
                             "Threshold selection is conditional on this validation segment and may not transfer to future regimes.",
                             "Platt calibration is fitted on the earliest calibration segment; online recalibration needs separate walk-forward validation.",
                             "Coinbase OHLCV may differ from the Polymarket settlement price source.",
                             "Directional accuracy is not an expected-value or profitability gate."]}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, result in evaluated.items():
        result["final_prediction_rows"].to_csv(out/f"v7_{name}_final_predictions.csv", index=False)
        report["model_results"][name] = {k:v for k,v in result.items() if k != "final_prediction_rows"}
    primary, control = report["model_results"][PRIMARY], report["model_results"][CONTROL]
    report["comparison"] = {"primary_final_selective_accuracy_pct": primary["final_selective_metrics_calibrated"]["accuracy_pct"],
                            "control_final_selective_accuracy_pct": control["final_selective_metrics_calibrated"]["accuracy_pct"],
                            "primary_final_coverage_pct": primary["final_selective_metrics_calibrated"]["coverage_pct"],
                            "control_final_coverage_pct": control["final_selective_metrics_calibrated"]["coverage_pct"],
                            "primary_calibrated_brier": primary["final_calibration_metrics_calibrated"]["brier_score"],
                            "control_calibrated_brier": control["final_calibration_metrics_calibrated"]["brier_score"]}
    report["v7_gate"] = {"primary_has_usable_validation_threshold": primary["threshold_rule"]["calibrated_margin"] is not None,
                         "primary_final_has_at_least_100_signals": primary["final_selective_metrics_calibrated"]["signals"] >= 100,
                         "decision": "V7_SELECTIVE_EVALUATION_COMPLETE" if primary["threshold_rule"]["calibrated_margin"] is not None else "V7_NO_TRADE_THRESHOLD_SUPPORTED"}
    (out/"v7_report.json").write_text(json.dumps(report, indent=2))
    (out/"v7_report.md").write_text(render_markdown(report))
    return report


def render_markdown(report):
    lines = ["# V7 Selective Prediction and Calibration Report", "",
             f"- Primary: `{PRIMARY}` (preselected by V6)", f"- Control: `{CONTROL}`", "",
             "| Model | Calibrated Brier | Selective accuracy | Coverage | Signals | No-trade |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, r in report["model_results"].items():
        s = r["final_selective_metrics_calibrated"]
        lines.append(f"| {name} | {r['final_calibration_metrics_calibrated']['brier_score']} | {s['accuracy_pct']} | {s['coverage_pct']}% | {s['signals']} | {r['final_no_trade_rate_pct']}% |")
    lines += ["", "## Validation-selected thresholds", ""]
    for name, r in report["model_results"].items():
        lines.append(f"- {name}: calibrated margin = {r['threshold_rule']['calibrated_margin']}; raw margin = {r['threshold_rule']['raw_margin']}")
    lines += ["", "## Limitations", ""]
    lines.extend(f"- {x}" for x in report["limitations"])
    lines += ["", f"**V7 gate:** `{report['v7_gate']['decision']}`", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="v5-results/v5_holdout_predictions.csv")
    parser.add_argument("--output-dir", default="v7-results")
    parser.add_argument("--calibration-fraction", type=float, default=.40)
    parser.add_argument("--selection-fraction", type=float, default=.30)
    parser.add_argument("--min-signals", type=int, default=100)
    parser.add_argument("--min-accuracy-pct", type=float, default=55.0)
    args = parser.parse_args()
    report = run(args.input, args.output_dir, args.calibration_fraction,
                 args.selection_fraction, args.min_signals, args.min_accuracy_pct)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
