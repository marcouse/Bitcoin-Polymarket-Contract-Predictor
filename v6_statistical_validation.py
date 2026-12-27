"""V6 statistical validation for chronological V5 holdout predictions.

The holdout is never used to select a model. The validation-selected V5 model is
the primary comparison; all other candidates are exploratory and Holm-adjusted.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

REQUIRED = {"model", "row_index", "market_outcome", "probability_up"}
CONTROL = "v4_logistic_15"
PRIMARY = "logistic_hgb_ensemble"


def wilson(hits: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return None
    p = hits / n
    den = 1 + z*z/n
    center = (p + z*z/(2*n))/den
    margin = z*np.sqrt((p*(1-p)+z*z/(4*n))/n)/den
    return [round(100*max(0, center-margin), 3), round(100*min(1, center+margin), 3)]


def _holm(pvalues):
    ordered = sorted(pvalues.items(), key=lambda item: item[1])
    adjusted, running = {}, 0.0
    m = len(ordered)
    for i, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (m-i)*p))
        adjusted[name] = running
    return adjusted


def _block_bootstrap(a, b, block_length=30, iterations=5000, seed=20261226):
    """Paired moving-block bootstrap; preserves short-range serial dependence."""
    n = len(a)
    if n < block_length * 2:
        raise ValueError("Holdout must contain at least two bootstrap blocks.")
    rng = np.random.default_rng(seed)
    blocks_needed = int(np.ceil(n / block_length))
    starts = np.arange(0, n - block_length + 1)
    deltas, brier_deltas = np.empty(iterations), np.empty(iterations)
    correct_a, correct_b = (a["pred"].to_numpy(), b["pred"].to_numpy())
    y = a["y"].to_numpy()
    pa, pb = a["p"].to_numpy(), b["p"].to_numpy()
    for k in range(iterations):
        chosen = rng.choice(starts, size=blocks_needed, replace=True)
        idx = np.concatenate([np.arange(s, s+block_length) for s in chosen])[:n]
        deltas[k] = np.mean(correct_b[idx] == y[idx]) - np.mean(correct_a[idx] == y[idx])
        brier_deltas[k] = np.mean((pb[idx]-y[idx])**2) - np.mean((pa[idx]-y[idx])**2)
    ci = np.quantile(deltas, [0.025, 0.975])
    bci = np.quantile(brier_deltas, [0.025, 0.975])
    p_boot = min(1.0, 2*min(np.mean(deltas <= 0), np.mean(deltas >= 0)))
    return {
        "accuracy_delta_pp": round(float(np.mean(deltas))*100, 3),
        "accuracy_delta_block_bootstrap_95_ci_pp": [round(float(ci[0])*100, 3), round(float(ci[1])*100, 3)],
        "accuracy_delta_bootstrap_two_sided_p": round(float(p_boot), 6),
        "brier_delta_candidate_minus_control": round(float(np.mean(brier_deltas)), 6),
        "brier_delta_block_bootstrap_95_ci": [round(float(bci[0]), 6), round(float(bci[1]), 6)],
    }


def _prepare(frame):
    frame = frame.sort_values("row_index").reset_index(drop=True).copy()
    if frame.row_index.duplicated().any():
        raise ValueError("Duplicate row_index values within a model.")
    y = (frame.market_outcome.astype(str).str.upper() == "UP").astype(int).to_numpy()
    p = pd.to_numeric(frame.probability_up, errors="coerce").to_numpy(float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be finite and in [0, 1].")
    frame["y"], frame["p"] = y, p
    frame["pred"] = (p >= 0.5).astype(int)
    return frame


def evaluate(csv_path, block_length=30, iterations=5000, seed=20261226):
    raw = pd.read_csv(csv_path)
    missing = REQUIRED.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    frames = {name: _prepare(group) for name, group in raw.groupby("model")}
    if CONTROL not in frames:
        raise ValueError("V4 control predictions are required.")
    if PRIMARY not in frames:
        raise ValueError(f"Validation-selected primary model {PRIMARY} is missing.")
    base = frames[CONTROL]
    results, pvalues = {}, {}
    for name, candidate in frames.items():
        if name == CONTROL:
            continue
        paired = base[["row_index", "y"]].merge(
            candidate[["row_index", "y", "p", "pred"]],
            on="row_index", suffixes=("_control", "_candidate"), validate="one_to_one"
        )
        # Require exact same chronological rows and labels for paired inference.
        if len(paired) != len(base) or len(paired) != len(candidate):
            raise ValueError(f"Unmatched holdout rows for {name}.")
        if not np.array_equal(paired.y_control, paired.y_candidate):
            raise ValueError(f"Outcome labels differ for {name}.")
        a = base[["row_index", "y", "p", "pred"]].reset_index(drop=True)
        b = candidate[["row_index", "y", "p", "pred"]].reset_index(drop=True)
        # Recheck row alignment after merge.
        if not np.array_equal(a.row_index, b.row_index):
            raise ValueError(f"Chronology differs for {name}.")
        ca, cb = a.pred.to_numpy() == a.y.to_numpy(), b.pred.to_numpy() == b.y.to_numpy()
        b_only, a_only = int(np.sum(cb & ~ca)), int(np.sum(ca & ~cb))
        discordant = b_only + a_only
        p_mc = float(binomtest(b_only, discordant, 0.5, alternative="two-sided").pvalue) if discordant else 1.0
        pvalues[name] = p_mc
        stats = _block_bootstrap(a, b, block_length, iterations, seed)
        hits = int(cb.sum())
        stats.update({
            "rows": int(len(a)), "accuracy_pct": round(float(cb.mean())*100, 3),
            "accuracy_wilson_95_ci_pct": wilson(hits, len(a)),
            "brier_score": round(float(np.mean((b.p-b.y)**2)), 6),
            "control_accuracy_pct": round(float(ca.mean())*100, 3),
            "control_brier_score": round(float(np.mean((a.p-a.y)**2)), 6),
            "discordant_candidate_only_correct": b_only,
            "discordant_control_only_correct": a_only,
            "mcnemar_exact_two_sided_p": round(p_mc, 6),
            "temporal_quartiles": {},
        })
        for q, idx in enumerate(np.array_split(np.arange(len(a)), 4), start=1):
            stats["temporal_quartiles"][f"q{q}"] = {
                "rows": int(len(idx)),
                "accuracy_pct": round(float(cb[idx].mean())*100, 3),
                "control_accuracy_pct": round(float(ca[idx].mean())*100, 3),
            }
        results[name] = stats
    adjusted = _holm(pvalues)
    for name in results:
        results[name]["mcnemar_holm_adjusted_p"] = round(adjusted[name], 6)
        results[name]["primary_model"] = name == PRIMARY
        results[name]["statistical_accuracy_pass"] = bool(
            name == PRIMARY
            and results[name]["accuracy_delta_block_bootstrap_95_ci_pp"][0] > 0
            and adjusted[name] < 0.05
        )
    return {
        "experiment": "V6 paired statistical validation of V5 chronological holdout",
        "holdout_rows": int(len(base)),
        "control_model": CONTROL,
        "primary_model_preselected_on_validation": PRIMARY,
        "selection_policy": "The validation-selected ensemble is primary; holdout results are not used to select or tune models.",
        "inference": {
            "paired_test": "Exact two-sided McNemar test on discordant correctness pairs.",
            "multiple_comparisons": "Holm adjustment across all candidate-vs-control McNemar tests.",
            "bootstrap": "Paired moving-block bootstrap over chronological rows.",
            "block_length_rows": block_length,
            "bootstrap_iterations": iterations,
            "random_seed": seed,
            "pass_rule": "Primary model only: 95% block-bootstrap accuracy-difference CI lower bound > 0 and Holm-adjusted McNemar p < 0.05.",
        },
        "comparisons_vs_v4": results,
        "limitations": [
            "This tests directional predictions, not trading profitability or fill quality.",
            "Coinbase OHLCV features are an exchange proxy, not the Polymarket settlement oracle/index.",
            "A 30-row block is a declared dependence assumption; results should be checked at multiple block lengths.",
            "The holdout is one contiguous recent sample; temporal quartiles expose but do not eliminate regime risk.",
            "No statistical test makes a small sample representative of future market regimes."
        ],
        "conclusion": "PASS" if results[PRIMARY]["statistical_accuracy_pass"] else "NO_CONFIRMED_STATISTICAL_IMPROVEMENT",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="v5-results/v5_holdout_predictions.csv")
    parser.add_argument("--output-dir", default="v6-results")
    parser.add_argument("--block-length", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261226)
    args = parser.parse_args()
    if args.block_length < 5 or args.iterations < 1000:
        raise ValueError("Use block length >= 5 and at least 1,000 bootstrap iterations.")
    report = evaluate(args.input, args.block_length, args.iterations, args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out/"v6_statistical_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
