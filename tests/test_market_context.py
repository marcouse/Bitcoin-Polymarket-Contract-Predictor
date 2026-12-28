import unittest
import numpy as np
import pandas as pd

from market_context import analyze_market_context


def frame(n=140, trend=1.0, noise=0.0):
    x = np.arange(n, dtype=float)
    close = 50000 + trend * x * 8 + np.sin(x / 3) * noise
    return pd.DataFrame({
        "open": close - 2,
        "high": close + 5,
        "low": close - 5,
        "close": close,
        "volume": np.full(n, 100.0),
    })


class MarketContextTests(unittest.TestCase):
    def test_returns_descriptive_context_not_probability(self):
        result = analyze_market_context(frame())
        self.assertFalse(result["is_probability"])
        self.assertIn(result["regime"], {"BULL_TREND", "BEAR_TREND", "RANGE", "TRANSITION"})
        self.assertIn(result["confirmation_mode"], {"STRICT", "CAUTIOUS", "STANDARD"})

    def test_monotonic_uptrend_is_bullish(self):
        result = analyze_market_context(frame(trend=1.0))
        self.assertEqual(result["trend_alignment"], "BULLISH")
        self.assertEqual(result["regime"], "BULL_TREND")

    def test_monotonic_downtrend_is_bearish(self):
        result = analyze_market_context(frame(trend=-1.0))
        self.assertEqual(result["trend_alignment"], "BEARISH")
        self.assertEqual(result["regime"], "BEAR_TREND")

    def test_flat_market_is_range(self):
        price = np.full(140, 50000.0)
        flat = pd.DataFrame({
            "open": price, "high": price, "low": price,
            "close": price, "volume": np.full(140, 100.0),
        })
        result = analyze_market_context(flat)
        self.assertEqual(result["regime"], "RANGE")
        self.assertEqual(result["momentum_state"], "FLAT")

    def test_rejects_short_history(self):
        with self.assertRaises(ValueError):
            analyze_market_context(frame(n=20))

    def test_rejects_invalid_candle(self):
        data = frame()
        data.loc[data.index[-1], "high"] = data.loc[data.index[-1], "low"] - 1
        with self.assertRaises(ValueError):
            analyze_market_context(data)


if __name__ == "__main__":
    unittest.main()
