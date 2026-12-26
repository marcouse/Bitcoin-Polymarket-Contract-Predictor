"""Train and evaluate the experimental adaptive model on validated backtest rows.

Predictions must be chronologically sorted and contain only verified proxy outcomes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd

from adaptive_learning import run_walk_forward_learning


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="backtest-results/predictions.csv")
    parser.add_argument("--output-dir", default="learning-results")
    parser.add_argument("--min-train", type=int, default=500)
    parser.add_argument("--retrain-every", type=int, default=100)
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--test-fraction", type=float, default=0.5)
    args = parser.parse_args()
    rows = pd.read_csv(args.input)
    report, scored = run_walk_forward_learning(
        rows, min_train=args.min_train,
        retrain_every=args.retrain_every, threshold=args.threshold,
        test_fraction=args.test_fraction,
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report["source_predictions"] = args.input
    (out / "learning_report.json").write_text(json.dumps(report, indent=2))
    scored.to_csv(out / "learning_predictions.csv", index=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
