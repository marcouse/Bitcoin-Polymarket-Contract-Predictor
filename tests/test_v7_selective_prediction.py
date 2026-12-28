import unittest
import numpy as np
import pandas as pd

from v7_selective_prediction import selective_metrics, fit_platt, select_threshold, evaluate_model


class V7SelectivePredictionTests(unittest.TestCase):
    def test_selective_metrics_count_only_accepted_signals(self):
        y = np.array([1, 0, 1, 0, 1, 0])
        p = np.array([0.80, 0.20, 0.54, 0.46, 0.52, 0.48])
        result = selective_metrics(y, p, 0.10)
        self.assertEqual(result["signals"], 2)
        self.assertEqual(result["coverage_pct"], 33.333)

    def test_threshold_requires_minimum_sample_and_accuracy(self):
        y = np.array([1, 0] * 80)
        p = np.array([0.7, 0.3] * 80)
        threshold, curve = select_threshold(y, p, thresholds=(0.1,), min_signals=100)
        self.assertEqual(threshold, 0.1)
        self.assertEqual(curve[0]["accuracy_pct"], 100.0)

    def test_no_threshold_when_validation_is_not_strong_enough(self):
        y = np.array([1, 0] * 100)
        p = np.array([0.51, 0.49] * 100)
        threshold, _ = select_threshold(y, p, thresholds=(0.02,), min_signals=100)
        self.assertIsNone(threshold)

    def test_platt_calibrator_is_monotonic(self):
        rng = np.random.default_rng(17)
        p = rng.uniform(0.25, 0.75, 500)
        y = (p + rng.normal(0, 0.12, len(p)) > 0.5).astype(int)
        model = fit_platt(p, y)
        ordered = np.sort(p)
        calibrated = model.predict_proba(np.log(ordered/(1-ordered)).reshape(-1, 1))[:, 1]
        self.assertTrue(np.all(np.diff(calibrated) >= 0))

    def test_final_no_trade_rate_matches_abstentions(self):
        n = 1000
        rng = np.random.default_rng(9)
        p = rng.uniform(0.2, 0.8, n)
        y = (rng.random(n) < p).astype(int)
        frame = pd.DataFrame({
            "model": "demo", "row_index": np.arange(n),
            "boundary_utc": pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC"),
            "market_outcome": np.where(y == 1, "UP", "DOWN"),
            "probability_up": p,
        })
        result = evaluate_model(frame, min_signals=100, min_accuracy_pct=50)
        observed = float((result["final_prediction_rows"].decision == "NO_TRADE").mean() * 100)
        self.assertAlmostEqual(observed, result["final_no_trade_rate_pct"], places=3)


if __name__ == "__main__":
    unittest.main()
