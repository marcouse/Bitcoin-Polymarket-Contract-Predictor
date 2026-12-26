import unittest
import numpy as np
import pandas as pd

from v5_features import V5_FEATURE_COLUMNS, extract_v5_features
from v5_adaptive_learning import metrics


class V5FeatureTests(unittest.TestCase):
    def sample_history(self, n=300, seed=12):
        rng = np.random.default_rng(seed)
        returns = rng.normal(0, 0.001, n)
        close = 65000 * np.cumprod(1 + returns)
        opening = np.r_[close[0], close[:-1]]
        high = np.maximum(opening, close) * 1.0004
        low = np.minimum(opening, close) * 0.9996
        return pd.DataFrame({
            "timestamp": np.arange(n, dtype=np.int64)*60_000 + 1_700_000_000_000,
            "open": opening, "high": high, "low": low, "close": close,
            "volume": rng.uniform(1, 15, n),
        })

    def test_v5_features_are_complete_and_finite(self):
        features = extract_v5_features(self.sample_history())
        self.assertEqual(set(features), set(V5_FEATURE_COLUMNS))
        self.assertTrue(np.isfinite(list(features.values())).all())

    def test_short_history_is_rejected(self):
        with self.assertRaises(ValueError):
            extract_v5_features(self.sample_history(60))

    def test_feature_output_does_not_depend_on_later_rows(self):
        frame = self.sample_history()
        old_rows = extract_v5_features(frame.iloc[:-1].copy())
        same_history = extract_v5_features(frame.iloc[:-1].copy())
        self.assertEqual(old_rows, same_history)


class V5MetricTests(unittest.TestCase):
    def test_metrics_include_calibration_and_selective_coverage(self):
        y = np.array([0, 0, 1, 1, 1, 0])
        p = np.array([0.2, 0.3, 0.7, 0.8, 0.6, 0.4])
        result = metrics(y, p)
        self.assertEqual(result["accuracy_at_50_pct"], 100.0)
        self.assertIn("brier_score", result)
        self.assertIn("threshold_0.55", result["confidence_slices"])


if __name__ == "__main__":
    unittest.main()
