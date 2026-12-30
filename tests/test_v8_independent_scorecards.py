import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from v8_independent_scorecards import (
    build_council, load_predictions, run, score_computer, score_council,
)


class V8IndependentScorecardTests(unittest.TestCase):
    def frame(self, n=120):
        rows = []
        for i in range(n):
            outcome = "UP" if i % 2 == 0 else "DOWN"
            for name, offset in (("MELCHIOR", 0), ("BALTHASAR", 1), ("CASPER", 2)):
                # Distinct systems with intentionally different error patterns.
                correct = (i + offset) % 5 != 0
                direction = outcome if correct else ("DOWN" if outcome == "UP" else "UP")
                rows.append({
                    "computer": name,
                    "boundary_utc": (pd.Timestamp("2026-01-01", tz="UTC") +
                                     pd.Timedelta(minutes=5*i)).isoformat(),
                    "market_outcome": outcome,
                    "direction": direction,
                    "abstain": False,
                    "probability_up": np.nan,
                    "is_probability": False,
                })
        return pd.DataFrame(rows)

    def test_scorecards_separate_computers(self):
        frame = self.frame()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"predictions.csv"
            frame.to_csv(path, index=False)
            loaded = load_predictions(path)
        mel = score_computer(loaded, "MELCHIOR")
        cas = score_computer(loaded, "CASPER")
        self.assertEqual(mel["contracts_seen"], 120)
        self.assertEqual(cas["contracts_seen"], 120)
        self.assertEqual(mel["coverage_pct"], 100.0)
        self.assertIsNone(mel["calibrated_probability_metrics"])

    def test_council_reports_disagreement_and_consensus(self):
        council = build_council(self.frame())
        report = score_council(council)
        self.assertEqual(report["contracts_seen"], 120)
        self.assertIn("two_of_three", report)
        self.assertIn("unanimous_only", report)

    def test_run_writes_artifacts(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d)/"input.csv"
            self.frame().to_csv(source, index=False)
            report = run(source, Path(d)/"out")
            self.assertEqual(report["contracts"], 120)
            self.assertTrue((Path(d)/"out"/"v8_independent_scorecards.json").exists())
            self.assertTrue((Path(d)/"out"/"v8_council_predictions.csv").exists())

    def test_rejects_duplicate_computer_boundary(self):
        frame = self.frame()
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"bad.csv"
            frame.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_predictions(path)

    def test_rejects_unmarked_probability_claim(self):
        frame = self.frame()
        frame.loc[0, "is_probability"] = True
        frame.loc[0, "probability_up"] = 1.2
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"bad.csv"
            frame.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_predictions(path)


if __name__ == "__main__":
    unittest.main()
