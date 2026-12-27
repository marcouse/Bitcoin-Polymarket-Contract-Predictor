import unittest
import pandas as pd
from v6_extended_validation import _calibration, _temporal_robustness
from v6_statistical_validation import _prepare


class V6ExtendedValidationTests(unittest.TestCase):
    def test_calibration_reports_all_core_metrics(self):
        frame = _prepare(pd.DataFrame({
            "row_index": range(20),
            "market_outcome": ["UP", "DOWN"] * 10,
            "probability_up": [0.7, 0.3] * 10,
        }))
        result = _calibration(frame)
        self.assertIn("brier", result)
        self.assertIn("log_loss", result)
        self.assertIn("expected_calibration_error_10_equal_width_bins", result)
        self.assertAlmostEqual(result["brier"], 0.09, places=5)

    def test_temporal_robustness_compares_candidate_to_control(self):
        rows = []
        for i in range(40):
            outcome = "UP" if i % 2 else "DOWN"
            for model in ("v4_logistic_15", "logistic_hgb_ensemble"):
                pred = outcome if model == "logistic_hgb_ensemble" or i % 4 else ("DOWN" if outcome == "UP" else "UP")
                rows.append({
                    "model": model, "row_index": i, "market_outcome": outcome,
                    "probability_up": 0.7 if pred == "UP" else 0.3
                })
        frames = {name: _prepare(group) for name, group in pd.DataFrame(rows).groupby("model")}
        result = _temporal_robustness(frames)
        self.assertEqual(len(result["chronological_quartiles"]), 4)
        self.assertEqual(len(result["six_sequential_chunks"]), 6)
        self.assertGreater(result["positive_delta_quartiles"], 0)


if __name__ == "__main__":
    unittest.main()
