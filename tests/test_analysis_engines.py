import unittest
import numpy as np
import pandas as pd

from analysis_engines import analyze_engines


def sample_frame(n=100, trend=1):
    x = np.arange(n, dtype=float)
    close = 50000 + trend * x * 8 + np.sin(x / 3) * 20
    return pd.DataFrame({
        "open": close - 3, "high": close + 12, "low": close - 12,
        "close": close, "volume": 100 + (x % 7) * 5,
    })


def monotonic_frame(n=100, direction=1):
    close = 50000 + direction * np.arange(n, dtype=float) * 10
    open_price = close - 2 if direction > 0 else close + 2
    candle_high = np.maximum(open_price, close) + 3
    candle_low = np.minimum(open_price, close) - 3
    return pd.DataFrame({
        "open": open_price, "high": candle_high, "low": candle_low,
        "close": close, "volume": np.full(n, 100.0),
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

    def test_rsi_handles_uninterrupted_uptrend(self):
        result = analyze_engines(monotonic_frame(direction=1))
        self.assertEqual(result["rsi"], 100.0)

    def test_rsi_handles_uninterrupted_downtrend(self):
        result = analyze_engines(monotonic_frame(direction=-1))
        self.assertEqual(result["rsi"], 0.0)

    def test_flat_market_is_neutral_not_bearish(self):
        price = np.full(100, 50000.0)
        flat = pd.DataFrame({
            "open": price, "high": price, "low": price,
            "close": price, "volume": np.full(100, 100.0),
        })
        result = analyze_engines(flat)
        self.assertEqual(result["scores"]["Trend"], 0.0)
        self.assertEqual(result["scores"]["Momentum"], 0.0)
        self.assertEqual(result["scores"]["Support / resistance"], 0.0)
        self.assertEqual(result["decision"], "NO TRADE")
        self.assertNotEqual(result["volatility_regime"], "HIGH")

    def test_rejects_short_history(self):
        with self.assertRaises(ValueError):
            analyze_engines(sample_frame(20))

    def test_rejects_missing_columns(self):
        with self.assertRaises(ValueError):
            analyze_engines(pd.DataFrame({"close": [1] * 60}))

    def test_rejects_invalid_candle_range(self):
        frame = sample_frame()
        frame.loc[frame.index[-1], "high"] = frame.loc[frame.index[-1], "low"] - 1
        with self.assertRaises(ValueError):
            analyze_engines(frame)

    def test_rejects_infinite_values(self):
        frame = sample_frame()
        frame.loc[frame.index[-1], "close"] = np.inf
        with self.assertRaises(ValueError):
            analyze_engines(frame)


if __name__ == "__main__":
    unittest.main()
