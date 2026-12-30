"""V8 Phase 1: leakage-aware stacking of prequential V5 model predictions.

The V8 meta-model is trained only on earlier rows of out-of-fold/base-model
predictions. Final test rows are never used for fitting or model selection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_MODELS = (
    "v4_logistic_15",
    "v5_logistic",
    "hist_gradient_boosting",
    "extra_trees",
    "logistic_hgb_ensemble",
)
REQUIRED = {"model", "row_index", "boundary_utc", "market_outcome", "probability_up"}


def prepare(path: str | Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    raw = pd.read_csv(path)
    missing = sorted(REQUIRED - set(raw.columns))
    if missing:
        raise ValueError(f"Input missing required columns: {missing}")
    raw = raw.copy()
    raw["row_index"] = pd.to_numeric(raw.row_index, errors="coerce")
    raw["probability_up"] = pd.to_numeric(raw.probability_up, errors="coerce")
    raw["boundary_utc"] = pd.to_datetime(raw.boundary_utc, utc=True, errors="coerce")
    raw["market_outcome"] = raw.market_outcome.astype(str).str.upper()
    if raw[["row_index", "probability_up", "boundary_utc"]].isna().any().any():
        raise ValueError("Invalid row index, probability, or timestamp.")
    if not raw.market_outcome.isin(["UP", "DOWN"]).all():
        raise ValueError("Only resolved UP/DOWN outcomes are allowed.")
    if not raw.probability_up.between(0, 1).all():
        raise ValueError("Probabilities must be in [0, 1].")
    if not np.equal(raw.row_index, np.floor(raw.row_index)).all():
        raise ValueError("row_index must contain integers.")
    if not set(BASE_MODELS).issubset(set(raw.model.unique())):
        raise ValueError("Input must contain all five V5 base models.")
    if raw.duplicated(["model", "row_index"]).any():
        raise ValueError("Duplicate model/row_index pair.")
    wide = raw.pivot(index="row_index", columns="model", values="probability_up")
    wide = wide.reindex(columns=list(BASE_MODELS)).sort_index()
    if wide.isna().any().any():
        raise ValueError("Base-model predictions are not complete and aligned.")
    metadata = raw[raw.model == BASE_MODELS[0]].set_index("row_index").sort_index()
    if not wide.index.equals(metadata.index):
        raise ValueError("Base predictions and metadata are not aligned.")
    for name in BASE_MODELS[1:]:
        other = raw[raw.model == name].set_index("row_index").sort_index()
        if not metadata[["boundary_utc", "market_outcome"]].equals(
            other[["boundary_utc", "market_outcome"]]
        ):
            raise ValueError(f"Base-model outcome/timestamp alignment mismatch: {name}")
    if not metadata.boundary_utc.is_monotonic_increasing or metadata.boundary_utc.duplicated().any():
        raise ValueError("Rows must have unique chronological timestamps.")
    y = (metadata.market_outcome.to_numpy() == "UP").astype(int)
    return wide.reset_index(drop=True), y, metadata.boundary_utc.to_numpy()


def score(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    y = np.asarray(y, dtype=int)
    pred = (p >= 0.5).astype(int)
    return {
        "rows": int(len(y)),
        "accuracy_pct": round(float(np.mean(pred == y)) * 100, 3),
        "balanced_accuracy_pct": round(float((
            np.mean(pred[y == 1] == 1) + np.mean(pred[y == 0] == 0)
        ) / 2) * 100, 3) if len(np.unique(y)) == 2 else None,
        "brier_score": round(float(np.mean((p - y) ** 2)), 6),
        "log_loss": round(float(-np.mean(y * np.log(p) + (1-y) * np.log(1-p))), 6),
        "mean_probability_up": round(float(np.mean(p)), 6),
    }


def selective_score(y: np.ndarray, p: np.ndarray, margin: float = 0.05) -> dict:
    active = np.abs(np.asarray(p) - 0.5) >= margin
    count = int(active.sum())
    return {
        "margin_from_50": margin,
        "signals": count,
        "coverage_pct": round(count / len(y) * 100, 3) if len(y) else 0.0,
        "accuracy_pct": round(float(np.mean((p[active] >= 0.5) == (y[active] == 1))) * 100, 3)
        if count else None,
    }


def run(input_path: str | Path, output_dir: str | Path, train_fraction: float = 0.50,
        validation_fraction: float = 0.25, c: float = 0.5) -> dict:
    if not 0.40 <= train_fraction <= 0.70 or not 0.15 <= validation_fraction <= 0.35:
        raise ValueError("Split fractions are outside the supported ranges.")
    if train_fraction + validation_fraction >= 0.90 or c <= 0:
        raise ValueError("Invalid split or regularization setting.")
    x, y, timestamps = prepare(input_path)
    n = len(y)
    train_end = int(n * train_fraction)
    validation_end = int(n * (train_fraction + validation_fraction))
    if train_end < 300 or validation_end - train_end < 100 or n - validation_end < 100:
        raise ValueError(f"Insufficient rows for chronological V8 split: {n}.")
    if len(np.unique(y[:train_end])) != 2:
        raise ValueError("Meta-training segment must contain both outcomes.")

    # Fixed, regularized logistic stacker. Validation is diagnostic only;
    # no hyperparameter or feature selection is performed on the final test.
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c, max_iter=2000, solver="lbfgs", random_state=83),
    )
    model.fit(x.iloc[:train_end].to_numpy(), y[:train_end])
    p_meta = model.predict_proba(x.to_numpy())[:, 1]

    test_y = y[validation_end:]
    test_x = x.iloc[validation_end:]
    test_meta = p_meta[validation_end:]
    baselines = {
        "individual_models": {
            name: score(test_y, test_x[name].to_numpy()) for name in BASE_MODELS
        },
        "equal_weight_average": score(test_y, test_x.mean(axis=1).to_numpy()),
        "median_probability": score(test_y, test_x.median(axis=1).to_numpy()),
    }
    meta_metrics = score(test_y, test_meta)
    best_single = max(
        baselines["individual_models"],
        key=lambda name: baselines["individual_models"][name]["accuracy_pct"],
    )
    report = {
        "experiment": "MAGI V8 Phase 1 leakage-aware prequential prediction stacker",
        "input_rows": n,
        "base_models": list(BASE_MODELS),
        "split": {
            "meta_training_rows": train_end,
            "validation_diagnostic_rows": validation_end - train_end,
            "untouched_final_test_rows": n - validation_end,
            "chronological_order": True,
        },
        "meta_model": "StandardScaler + regularized LogisticRegression",
        "regularization_C": c,
        "meta_model_final_test": meta_metrics,
        "meta_model_selective_5pct_margin": selective_score(test_y, test_meta, 0.05),
        "baselines_final_test": baselines,
        "best_single_by_final_test_accuracy_diagnostic_only": best_single,
        "comparison_note": "Best-single label is descriptive only; it is not used to select or tune the meta-model.",
        "leakage_controls": [
            "Input base-model predictions are prequential V5 predictions, not in-sample fitted predictions.",
            "Meta-model is fit only on the earliest chronological segment.",
            "Validation and final test outcomes are not used to fit the meta-model.",
            "Final test is evaluated once after fixed model specification.",
        ],
        "limitations": [
            "Coinbase feature data is a proxy and may differ from the Polymarket settlement index.",
            "This is retrospective validation, not independent live-forward replication.",
            "No contract entry prices, fills, fees, spread, slippage, or profitability are modeled.",
            "A stacking gain must be assessed against the strongest baseline with uncertainty intervals and repeated forward-time validation before promotion.",
        ],
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "boundary_utc": timestamps[validation_end:],
        "market_outcome": np.where(test_y == 1, "UP", "DOWN"),
        "probability_up_meta": test_meta,
        "probability_up_equal_average": test_x.mean(axis=1).to_numpy(),
    }).to_csv(out / "v8_final_predictions.csv", index=False)
    (out / "v8_report.json").write_text(json.dumps(report, indent=2))
    (out / "v8_report.md").write_text(render_markdown(report))
    return report


def render_markdown(report: dict) -> str:
    lines = [
        "# MAGI V8 Phase 1 — Meta-model research report", "",
        f"- Input rows: {report['input_rows']}",
        f"- Base models: {', '.join(report['base_models'])}",
        f"- Chronological split: {report['split']}",
        "", "## Untouched final test",
        "", "| Candidate | Accuracy | Balanced accuracy | Brier | Log loss |",
        "|---|---:|---:|---:|---:|",
    ]
    m = report["meta_model_final_test"]
    lines.append(f"| V8 meta-model | {m['accuracy_pct']}% | {m['balanced_accuracy_pct']}% | {m['brier_score']} | {m['log_loss']} |")
    for name, result in report["baselines_final_test"]["individual_models"].items():
        lines.append(f"| {name} | {result['accuracy_pct']}% | {result['balanced_accuracy_pct']}% | {result['brier_score']} | {result['log_loss']} |")
    for name in ("equal_weight_average", "median_probability"):
        result = report["baselines_final_test"][name]
        lines.append(f"| {name} | {result['accuracy_pct']}% | {result['balanced_accuracy_pct']}% | {result['brier_score']} | {result['log_loss']} |")
    lines += ["", "## Selective evaluation", "", str(report["meta_model_selective_5pct_margin"]),
              "", "## Limitations", ""]
    lines.extend(f"- {item}" for item in report["limitations"])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="v5-results/v5_holdout_predictions.csv")
    parser.add_argument("--output-dir", default="v8-results")
    parser.add_argument("--train-fraction", type=float, default=0.50)
    parser.add_argument("--validation-fraction", type=float, default=0.25)
    parser.add_argument("--c", type=float, default=0.5)
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.output_dir, args.train_fraction,
                         args.validation_fraction, args.c), indent=2))


if __name__ == "__main__":
    main()
