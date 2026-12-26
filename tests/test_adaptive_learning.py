import unittest
import numpy as np
import pandas as pd

from adaptive_learning import (
    AdaptiveLogisticModel, FEATURE_COLUMNS, extract_features,
    run_walk_forward_learning,
)


class AdaptiveLearningTests(unittest.TestCase):
    def sample_candles(self, n=100, seed=7):
        rng = np.random.default_rng(seed)
        returns = rng.normal(0.0001, 0.001, n)
        close = 50000 * np.cumprod(1 + returns)
        open_ = np.r_[close[0], close[:-1]]
        high = np.maximum(open_, close) * 1.0005
        low = np.minimum(open_, close) * 0.9995
        return pd.DataFrame({
            "open": open_, "high": high, "low": low, "close": close,
            "volume": rng.uniform(1, 10, n),
        })

    def test_feature_extraction_is_finite_and_complete(self):
        f = extract_features(self.sample_candles())
        self.assertEqual(set(f), set(FEATURE_COLUMNS))
        self.assertTrue(np.isfinite(list(f.values())).all())

    def test_feature_extraction_rejects_short_history(self):
        with self.assertRaises(ValueError):
            extract_features(self.sample_candles(40))

    def test_logistic_model_learns_separable_data(self):
        x = np.array([[-2.], [-1.], [1.], [2.]])
        y = np.array([0., 0., 1., 1.])
        model = AdaptiveLogisticModel(learning_rate=0.1, epochs=1000).fit(x, y)
        p = model.predict_proba(np.array([[-3.], [3.]]))
        self.assertLess(p[0, 1], 0.2)
        self.assertGreater(p[1, 1], 0.8)

    def test_walk_forward_uses_only_prior_labels(self):
        rng = np.random.default_rng(3)
        n = 130
        feature = rng.normal(size=(n, len(FEATURE_COLUMNS)))
        label = (feature[:, 0] > 0).astype(int)
        frame = pd.DataFrame(feature, columns=FEATURE_COLUMNS)
        frame["outcome"] = np.where(label == 1, "UP", "DOWN")
        frame["boundary_utc"] = pd.date_range("2026-01-01", periods=n, freq="5min").astype(str)
        report, scored = run_walk_forward_learning(frame, min_train=100, retrain_every=10)
        self.assertEqual(report["evaluated_rows"], 30)
        self.assertTrue((scored["model_training_rows"] == scored["row_index"]).all())
        self.assertTrue((scored["max_training_label_index"] < scored["row_index"]).all())
        self.assertTrue(scored["probability_up"].between(0, 1).all())

    def test_walk_forward_rejects_nonfinite_features(self):
        frame = pd.DataFrame(np.zeros((101, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
        frame["outcome"] = ["UP", "DOWN"] * 50 + ["UP"]
        frame["boundary_utc"] = pd.date_range("2026-01-01", periods=101, freq="5min").astype(str)
        frame.loc[100, FEATURE_COLUMNS[0]] = np.nan
        with self.assertRaises(ValueError):
            run_walk_forward_learning(frame, min_train=100)


if __name__ == "__main__":
    unittest.main()
