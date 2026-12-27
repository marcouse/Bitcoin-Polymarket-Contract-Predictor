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


    def test_integrity_audit_normalizes_microsecond_timestamps_and_scopes_gaps(self):
        import tempfile
        from pathlib import Path
        from v6_extended_validation import _integrity_audit

        boundary = 1_800_000_000_000  # exact UTC 5-minute boundary, milliseconds
        timestamps = list(range(boundary - 300 * 60_000, boundary + 5 * 60_000, 60_000))
        # An unrelated older candle gap must be reported, but must not reject
        # feature rows whose required lookback/outcome windows are complete.
        timestamps = [boundary - 400 * 60_000] + timestamps
        candles = pd.DataFrame({
            "timestamp": timestamps, "open": [100.0] * len(timestamps),
            "high": [102.0] * len(timestamps), "low": [99.0] * len(timestamps),
            "close": [101.0] * len(timestamps), "volume": [1.0] * len(timestamps),
        })
        boundary_text = pd.Timestamp(boundary, unit="ms", tz="UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        features = pd.DataFrame({"boundary_utc": [boundary_text], "outcome": ["UP"]})
        holdout = pd.DataFrame([
            {"model": model, "row_index": 300, "boundary_utc": boundary_text,
             "training_rows": 300, "max_training_label_index": 299}
            for model in ("v4_logistic_15", "logistic_hgb_ensemble")
        ])
        with tempfile.TemporaryDirectory() as tmp:
            candles_path = Path(tmp) / "candles.csv"
            features_path = Path(tmp) / "features.csv"
            candles.to_csv(candles_path, index=False)
            features.to_csv(features_path, index=False)
            result = _integrity_audit(str(candles_path), str(features_path), holdout)

        self.assertEqual(result["five_minute_boundary_alignment_failures"], 0)
        self.assertEqual(result["missing_300_minute_lookback_windows"], 0)
        self.assertEqual(result["missing_five_minute_outcome_windows"], 0)
        self.assertEqual(result["feature_outcome_vs_candle_mismatches"], 0)
        self.assertGreater(result["nonconsecutive_minute_gaps"], 0)
        self.assertTrue(result["pass"])
if __name__ == "__main__":
    unittest.main()
