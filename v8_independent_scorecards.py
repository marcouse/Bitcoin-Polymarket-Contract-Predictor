"""Independent MAGI computer and council scorecards.

Input is one row per computer and five-minute contract boundary. Directional
scores are never interpreted as probabilities. Brier/log-loss are reported
only for rows explicitly marked as calibrated probabilities.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COMPUTERS = ("MELCHIOR", "BALTHASAR", "CASPER")
REQUIRED = {"computer", "boundary_utc", "market_outcome", "direction", "abstain"}


def _bool_series(values: pd.Series) -> pd.Series:
    mapping = {True: True, False: False, "true": True, "false": False,
               "1": True, "0": False, 1: True, 0: False}
    result = values.map(lambda x: mapping.get(x if isinstance(x, (bool, int)) else str(x).lower()))
    if result.isna().any():
        raise ValueError("abstain/is_probability must contain explicit boolean values.")
    return result.astype(bool)


def load_predictions(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    frame = frame.copy()
    frame["computer"] = frame.computer.astype(str).str.upper()
    frame["market_outcome"] = frame.market_outcome.astype(str).str.upper()
    frame["direction"] = frame.direction.astype(str).str.upper()
    frame["boundary_utc"] = pd.to_datetime(frame.boundary_utc, utc=True, errors="coerce")
    if frame.boundary_utc.isna().any():
        raise ValueError("Invalid boundary_utc values.")
    if not set(frame.computer).issubset(COMPUTERS):
        raise ValueError("Unknown computer name in predictions.")
    if not set(frame.market_outcome).issubset({"UP", "DOWN"}):
        raise ValueError("market_outcome must be UP or DOWN.")
    if not set(frame.direction).issubset({"UP", "DOWN", "NO TRADE"}):
        raise ValueError("direction must be UP, DOWN, or NO TRADE.")
    frame["abstain"] = _bool_series(frame.abstain)
    if "is_probability" not in frame:
        frame["is_probability"] = False
    else:
        frame["is_probability"] = _bool_series(frame.is_probability)
    if frame.duplicated(["computer", "boundary_utc"]).any():
        raise ValueError("Duplicate computer/contract prediction rows.")
    if "probability_up" not in frame:
        frame["probability_up"] = np.nan
    frame["probability_up"] = pd.to_numeric(frame.probability_up, errors="coerce")
    valid_prob = frame.is_probability
    if frame.loc[valid_prob, "probability_up"].isna().any():
        raise ValueError("Rows marked as probabilities must provide probability_up.")
    if not frame.loc[valid_prob, "probability_up"].between(0, 1).all():
        raise ValueError("Calibrated probability values must be in [0, 1].")
    frame.loc[~valid_prob, "probability_up"] = np.nan
    return frame.sort_values(["boundary_utc", "computer"]).reset_index(drop=True)


def wilson_interval(hits: int, n: int, z: float = 1.96):
    if n == 0:
        return None
    p = hits / n
    den = 1 + z*z/n
    center = (p + z*z/(2*n))/den
    half = z*np.sqrt((p*(1-p)+z*z/(4*n))/n)/den
    return [round(max(0, center-half)*100, 2), round(min(1, center+half)*100, 2)]


def _classification_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    n = len(y)
    hits = int(np.sum(y == pred))
    up = y == "UP"
    down = y == "DOWN"
    up_recall = float(np.mean(pred[up] == "UP")) if up.any() else None
    down_recall = float(np.mean(pred[down] == "DOWN")) if down.any() else None
    balanced = (up_recall + down_recall)/2 if up_recall is not None and down_recall is not None else None
    return {
        "signals": n,
        "correct": hits,
        "accuracy_pct": round(hits/n*100, 3) if n else None,
        "balanced_accuracy_pct": round(balanced*100, 3) if balanced is not None else None,
        "accuracy_wilson_95_pct": wilson_interval(hits, n),
    }


def score_computer(frame: pd.DataFrame, name: str) -> dict:
    part = frame[frame.computer == name].sort_values("boundary_utc")
    active = part[~part.abstain & part.direction.isin(["UP", "DOWN"])]
    y = active.market_outcome.to_numpy()
    pred = active.direction.to_numpy()
    result = _classification_metrics(y, pred)
    result.update({
        "computer": name,
        "contracts_seen": int(len(part)),
        "coverage_pct": round(len(active)/len(part)*100, 3) if len(part) else 0.0,
        "abstentions": int(len(part)-len(active)),
    })
    prob_rows = active[active.is_probability]
    if len(prob_rows):
        p = prob_rows.probability_up.to_numpy(dtype=float)
        py = (prob_rows.market_outcome.to_numpy() == "UP").astype(int)
        result["calibrated_probability_metrics"] = {
            "rows": int(len(p)),
            "brier_score": round(float(np.mean((p-py)**2)), 6),
            "log_loss": round(float(-np.mean(py*np.log(np.clip(p,1e-7,1-1e-7)) +
                (1-py)*np.log(np.clip(1-p,1e-7,1-1e-7)))), 6),
        }
    else:
        result["calibrated_probability_metrics"] = None
    return result


def build_council(frame: pd.DataFrame) -> pd.DataFrame:
    wide = frame.pivot(index="boundary_utc", columns="computer", values=["direction", "abstain", "market_outcome"])
    for name in COMPUTERS:
        if ("direction", name) not in wide or ("abstain", name) not in wide:
            raise ValueError(f"Council evaluation requires predictions from {name}.")
    if wide[[("market_outcome", name) for name in COMPUTERS]].nunique(axis=1).max() != 1:
        raise ValueError("Computer outcome labels do not agree at every boundary.")
    records = []
    for ts, row in wide.iterrows():
        votes = []
        for name in COMPUTERS:
            direction = row[("direction", name)]
            abstain = bool(row[("abstain", name)])
            if not abstain and direction in ("UP", "DOWN"):
                votes.append(direction)
        up, down = votes.count("UP"), votes.count("DOWN")
        majority = "UP" if up >= 2 else "DOWN" if down >= 2 else "NO TRADE"
        unanimous = votes[0] if len(votes) == 3 and len(set(votes)) == 1 else "NO TRADE"
        outcome = row[("market_outcome", COMPUTERS[0])]
        records.append({
            "boundary_utc": ts, "market_outcome": outcome,
            "active_votes": len(votes), "up_votes": up, "down_votes": down,
            "majority_direction": majority, "unanimous_direction": unanimous,
            "disagreement": up > 0 and down > 0,
        })
    return pd.DataFrame(records)


def score_council(council: pd.DataFrame) -> dict:
    result = {"contracts_seen": int(len(council)), "disagreement_rate_pct":
              round(float(council.disagreement.mean())*100, 3) if len(council) else 0.0}
    for strategy, col in (("two_of_three", "majority_direction"),
                          ("unanimous_only", "unanimous_direction")):
        active = council[council[col].isin(["UP", "DOWN"])]
        metrics = _classification_metrics(active.market_outcome.to_numpy(), active[col].to_numpy())
        metrics["coverage_pct"] = round(len(active)/len(council)*100, 3) if len(council) else 0.0
        result[strategy] = metrics
    return result


def moving_block_lift(candidate: pd.DataFrame, baseline: pd.DataFrame,
                      block_size: int = 12, iterations: int = 1000, seed: int = 83) -> dict:
    joined = candidate.merge(baseline, on="boundary_utc", suffixes=("_candidate", "_baseline"))
    joined = joined[joined.direction_candidate.isin(["UP", "DOWN"]) &
                    joined.direction_baseline.isin(["UP", "DOWN"])]
    if len(joined) < block_size * 3:
        return {"available": False, "reason": "Insufficient paired active rows for block bootstrap."}
    a = (joined.direction_candidate == joined.market_outcome_candidate).to_numpy(float)
    b = (joined.direction_baseline == joined.market_outcome_baseline).to_numpy(float)
    diff = a-b
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(len(diff)/block_size))
    starts = np.arange(max(1, len(diff)-block_size+1))
    samples = np.empty(iterations)
    for i in range(iterations):
        indices = np.concatenate([np.arange(s, s+block_size) for s in
            rng.choice(starts, size=n_blocks, replace=True)])[:len(diff)]
        samples[i] = diff[indices].mean()*100
    return {
        "available": True, "paired_rows": int(len(diff)),
        "observed_accuracy_lift_pp": round(float(diff.mean()*100), 3),
        "block_size": block_size, "iterations": iterations,
        "bootstrap_95_pct_interval_pp": [round(float(x), 3) for x in np.quantile(samples,[0.025,0.975])],
        "probability_lift_positive": round(float(np.mean(samples > 0)), 4),
        "note": "Paired moving-block bootstrap; overlapping markets and regime dependence remain limitations.",
    }


def run(input_path: str | Path, output_dir: str | Path) -> dict:
    frame = load_predictions(input_path)
    counts = frame.groupby("computer").size().to_dict()
    if set(counts) != set(COMPUTERS):
        raise ValueError("All three MAGI computers must be represented.")
    council_frame = build_council(frame)
    scorecards = {name: score_computer(frame, name) for name in COMPUTERS}
    council = score_council(council_frame)
    # Compare council against the best individual by accuracy among active predictions.
    best = max(COMPUTERS, key=lambda n: scorecards[n]["accuracy_pct"] if scorecards[n]["accuracy_pct"] is not None else -1)
    base = frame[frame.computer == best]
    majority = council_frame[["boundary_utc", "market_outcome", "majority_direction"]].rename(columns={"majority_direction":"direction"})
    baseline = base[["boundary_utc", "market_outcome", "direction"]]
    council_lift = moving_block_lift(majority.rename(columns={"market_outcome":"market_outcome_candidate"}),
        baseline.rename(columns={"market_outcome":"market_outcome_baseline"}))
    report = {
        "experiment": "MAGI V8 independent computer and council scorecards",
        "contracts": int(council_frame.boundary_utc.nunique()),
        "computer_scorecards": scorecards,
        "council": council,
        "best_individual_by_accuracy": best,
        "council_vs_best_individual_paired_block_bootstrap": council_lift,
        "interpretation_guardrails": [
            "Directional score is not a probability.",
            "Only explicitly marked calibrated probability rows receive Brier/log-loss metrics.",
            "Council consensus is diagnostic, not a trade authorization.",
            "Coverage and accuracy must be read together.",
            "Overlapping five-minute labels may create serial dependence; block bootstrap is descriptive.",
        ],
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out/"v8_independent_scorecards.json").write_text(json.dumps(report, indent=2))
    council_frame.to_csv(out/"v8_council_predictions.csv", index=False)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Long-form predictions CSV")
    parser.add_argument("--output-dir", default="v8-results")
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
