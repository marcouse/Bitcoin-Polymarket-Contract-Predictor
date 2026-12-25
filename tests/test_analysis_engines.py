import unittest
import pandas as pd
import numpy as np
from analysis_engines import analyze_engines


def sample_frame(n=100, trend=1):
    x = np.arange(n, dtype=float)
    close = 50000 + trend * x * 8 + np.sin(x / 3) * 20
    return pd.DataFrame({
        "open": close - 3, "high": close + 12, "low": close - 12,
        "close": close, "volume": 100 + (x % 7) * 5,
    })


class AnalysisEngineTests(unittest.TestCase):
    def test_all_engines_return_bounded_scores(self):
        result = analyze_engines(sample_frame())
        self.assertEqual(len(result["engines"]), 8)
        for score in result["scores"].values():
            self.assertGreaterEqual(score, -100)
            self.assertLessEqual(score, 100)

    def test_ensemble_is_not_probability(self):
        result = analyze_engines(sample_frame())
        self.assertFalse(result["is_probability"])
        self.assertIn(result["decision"], {"UP", "DOWN", "NEUTRAL", "NO TRADE"})

    def test_rejects_short_history(self):
        with self.assertRaises(ValueError):
            analyze_engines(sample_frame(20))

    def test_rejects_missing_columns(self):
        with self.assertRaises(ValueError):
            analyze_engines(pd.DataFrame({"close": [1] * 60}))


if __name__ == "__main__":
    unittest.main()
