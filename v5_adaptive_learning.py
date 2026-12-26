"""V5 research-only model comparison against resolved Polymarket BTC 5m labels."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from adaptive_learning import AdaptiveLogisticModel, FEATURE_COLUMNS as V4_FEATURE_COLUMNS
from v5_features import V5_FEATURE_COLUMNS
from polymarket_forward_backtest import fetch_closed_events, utc_epoch_seconds

MODEL_NAMES = ("v4_logistic_15", "v5_logistic", "hist_gradient_boosting", "extra_trees", "logistic_hgb_ensemble")


def _columns(name):
    return list(V4_FEATURE_COLUMNS if name == "v4_logistic_15" else V5_FEATURE_COLUMNS)


def _new_model(name):
    if name == "v4_logistic_15":
        return AdaptiveLogisticModel()
    if name == "v5_logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.15, max_iter=1000, solver="lbfgs"))
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            learning_rate=0.04, max_iter=100, max_leaf_nodes=7,
            min_samples_leaf=35, l2_regularization=3.0,
            early_stopping=False, random_state=41,
        )
    if name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=120, max_depth=5, min_samples_leaf=30,
            max_features=0.8, n_jobs=1, random_state=41,
        )
    raise ValueError(f"Unknown model: {name}")


def _fit(name, data, labels):
    x = data[_columns(name)].to_numpy(dtype=float)
    y = np.asarray(labels, dtype=int)
    if not np.isfinite(x).all() or len(np.unique(y)) != 2:
        raise ValueError(f"Invalid training block for {name}.")
    if name == "v4_logistic_15":
        return _new_model(name).fit(x, y.astype(float))
    if name == "logistic_hgb_ensemble":
        return {
            "logistic": _new_model("v5_logistic").fit(x, y),
            "boosting": _new_model("hist_gradient_boosting").fit(x, y),
        }
    return _new_model(name).fit(x, y)


def _predict(name, model, data):
    x = data[_columns(name)].to_numpy(dtype=float)
    if name == "v4_logistic_15":
        return np.asarray(model.predict_proba(x)[:, 1], dtype=float)
    if name == "logistic_hgb_ensemble":
        return np.asarray((model["logistic"].predict_proba(x)[:, 1] + model["boosting"].predict_proba(x)[:, 1]) / 2, dtype=float)
    return np.asarray(model.predict_proba(x)[:, 1], dtype=float)


def wilson_interval(hits, total):
    if total == 0:
        return None
    z, p = 1.96, hits / total
    den = 1 + z*z/total
    center = (p + z*z/(2*total)) / den
    margin = z * np.sqrt((p*(1-p) + z*z/(4*total))/total) / den
    return [round(max(0, center-margin)*100, 2), round(min(1, center+margin)*100, 2)]


def metrics(labels, probabilities):
    y = np.asarray(labels, dtype=int)
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-7, 1-1e-7)
    if len(y) == 0:
        raise ValueError("Cannot score an empty block.")
    predicted = (p >= 0.5).astype(int)
    accuracy = float(np.mean(predicted == y))
    brier = float(np.mean((p-y)**2))
    logloss = float(-np.mean(y*np.log(p) + (1-y)*np.log(1-p)))
    n_up, n_down = int(y.sum()), int(len(y)-y.sum())
    sensitivity = float(np.sum((predicted==1)&(y==1))/n_up) if n_up else None
    specificity = float(np.sum((predicted==0)&(y==0))/n_down) if n_down else None
    balanced = (sensitivity+specificity)/2 if sensitivity is not None and specificity is not None else None
    slices = {}
    for threshold in (0.52, 0.55, 0.60, 0.65):
        active = (p >= threshold) | (p <= 1-threshold)
        count = int(active.sum())
        hits = int(np.sum((p[active] >= 0.5) == (y[active] == 1))) if count else 0
        slices[f"threshold_{threshold:.2f}"] = {
            "signals": count,
            "coverage_pct": round(count/len(y)*100, 2),
            "accuracy_pct": round(hits/count*100, 2) if count else None,
            "accuracy_wilson_95_pct": wilson_interval(hits, count),
        }
    return {
        "rows": int(len(y)), "up_rate_pct": round(float(y.mean())*100, 2),
        "accuracy_at_50_pct": round(accuracy*100, 2),
        "balanced_accuracy_pct": round(float(balanced)*100, 2) if balanced is not None else None,
        "brier_score": round(brier, 6), "log_loss": round(logloss, 6),
        "mean_predicted_up_probability": round(float(p.mean()), 6),
        "confidence_slices": slices,
    }


def _walk_forward_score(rows, labels, name, start, stop, retrain_every):
    output = []
    for block_start in range(start, stop, retrain_every):
        block_stop = min(block_start + retrain_every, stop)
        # Every fit sees only outcomes strictly before this prediction block.
        model = _fit(name, rows.iloc[:block_start], labels[:block_start])
        p = _predict(name, model, rows.iloc[block_start:block_stop])
        for offset, probability in enumerate(p):
            idx = block_start + offset
            output.append({
                "row_index": idx,
                "boundary_utc": rows.iloc[idx]["boundary_utc"],
                "market_outcome": "UP" if labels[idx] == 1 else "DOWN",
                "probability_up": float(probability),
                "prediction": "UP" if probability >= 0.5 else "DOWN",
                "training_rows": block_start,
                "max_training_label_index": block_start-1,
            })
    return pd.DataFrame(output)


def run_comparison(joined, validation_fraction=0.20, test_fraction=0.20, retrain_every=250):
    if not 0 < validation_fraction < 0.4 or not 0 < test_fraction < 0.4 or validation_fraction+test_fraction >= 0.6:
        raise ValueError("Invalid validation/test fractions; leave at least 40% for initial training.")
    if retrain_every < 25:
        raise ValueError("Retrain interval must be at least 25 rows.")
    required = set(V4_FEATURE_COLUMNS) | set(V5_FEATURE_COLUMNS) | {"market_outcome", "boundary_utc", "start_epoch", "return_5m_bps"}
    missing = required.difference(joined.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    data = joined.sort_values("start_epoch").reset_index(drop=True).copy()
    labels = (data["market_outcome"].astype(str).to_numpy() == "UP").astype(int)
    n = len(data)
    initial_end = int(n*(1-validation_fraction-test_fraction))
    test_start = int(n*(1-test_fraction))
    if initial_end < 500 or n-test_start < 200 or test_start <= initial_end:
        raise ValueError(f"Insufficient matched markets for train/validation/test split: {n}.")
    if len(np.unique(labels[:initial_end])) != 2:
        raise ValueError("Initial training block does not contain both market outcomes.")

    validation_metrics = {}
    for name in MODEL_NAMES:
        scored = _walk_forward_score(data, labels, name, initial_end, test_start, retrain_every)
        validation_metrics[name] = metrics((scored.market_outcome == "UP").astype(int), scored.probability_up)

    selected = min(validation_metrics, key=lambda name: validation_metrics[name]["brier_score"])
    holdout_metrics, output_frames = {}, []
    for name in MODEL_NAMES:
        scored = _walk_forward_score(data, labels, name, test_start, n, retrain_every)
        holdout_metrics[name] = metrics((scored.market_outcome == "UP").astype(int), scored.probability_up)
        scored.insert(1, "model", name)
        output_frames.append(scored)

    output = pd.concat(output_frames, ignore_index=True)
    output["selected_by_validation"] = output.model.eq(selected)
    y_test = labels[test_start:]
    prior = np.full(len(y_test), float(labels[:test_start].mean()))
    momentum = np.where(pd.to_numeric(data.iloc[test_start:].return_5m_bps).to_numpy() >= 0, 0.55, 0.45)
    baselines = {
        "expanding_class_prior": metrics(y_test, prior),
        "last_5m_direction": metrics(y_test, momentum),
    }
    report = {
        "experiment": "V5 short-sample Polymarket-resolved directional model comparison",
        "target": "Resolved Polymarket BTC Up/Down 5-minute market outcome",
        "feature_source": "Completed Coinbase BTC-USD 1m OHLCV candles before each contract boundary",
        "matched_resolved_markets": n,
        "initial_training_rows": initial_end,
        "validation_rows": test_start-initial_end,
        "untouched_test_rows": n-test_start,
        "initial_training_fraction": round(initial_end/n, 4),
        "validation_fraction": round((test_start-initial_end)/n, 4),
        "untouched_test_fraction": round((n-test_start)/n, 4),
        "retrain_every_rows": retrain_every,
        "selection_rule": "Choose model by lowest chronological validation Brier score; never use holdout metrics to select or tune.",
        "selected_model_by_validation_brier": selected,
        "validation_metrics": validation_metrics,
        "final_holdout_metrics": holdout_metrics,
        "baseline_metrics": baselines,
        "leakage_control": "Each block is trained only on rows strictly earlier than that block; only already-resolved prior outcomes enter the next fit.",
        "execution_scope": "Directional accuracy and probability calibration only; no trade-price reconstruction, fees, or profitability claim.",
        "interpretation_warning": "Coinbase OHLCV is an exchange proxy and may differ from the price oracle/index used by Polymarket settlement.",
    }
    return report, output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="backtest-results/predictions.csv")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--output-dir", default="v5-results")
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--test-fraction", type=float, default=0.20)
    parser.add_argument("--retrain-every", type=int, default=250)
    args = parser.parse_args()
    if args.days < 7:
        raise ValueError("Use at least 7 days for a short-sample experiment.")
    predictions = pd.read_csv(args.input)
    if "boundary_utc" not in predictions:
        raise ValueError("Input CSV is missing boundary_utc.")
    predictions["start_epoch"] = utc_epoch_seconds(predictions.boundary_utc)
    if (predictions.start_epoch % 300 != 0).any():
        raise RuntimeError("Prediction timestamps are not aligned to five-minute boundaries.")
    duplicates = predictions.duplicated("start_epoch", keep=False)
    if duplicates.any():
        keys = predictions.loc[duplicates].groupby("start_epoch").nunique(dropna=False)
        if (keys > 1).any(axis=1).any():
            raise RuntimeError("Conflicting feature rows share a contract timestamp.")
        predictions = predictions.drop_duplicates("start_epoch", keep="first")
    session = requests.Session()
    session.headers.update({"User-Agent": "Bitcoin-Polymarket-V5-Research/1.0"})
    events = fetch_closed_events(args.days, session)
    if not events:
        raise RuntimeError("No resolved Polymarket BTC 5m events were returned.")
    event_frame = pd.DataFrame(events.values()).rename(columns={"outcome": "market_outcome"})
    joined = predictions.merge(event_frame, left_on="start_epoch", right_on="start", how="inner", validate="one_to_one")
    joined = joined.sort_values("start_epoch").reset_index(drop=True)
    if len(joined) < 1500:
        raise RuntimeError(f"Only {len(joined)} resolved markets matched feature rows; need at least 1,500.")
    report, scored = run_comparison(
        joined, validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction, retrain_every=args.retrain_every,
    )
    report["requested_window_days"] = args.days
    report["source_predictions"] = args.input
    report["evaluated_at_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out/"v5_report.json").write_text(json.dumps(report, indent=2))
    scored.to_csv(out/"v5_holdout_predictions.csv", index=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
