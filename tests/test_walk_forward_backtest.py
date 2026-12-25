import unittest
import pandas as pd

from walk_forward_backtest import (\n    has_complete_outcome_window, has_contiguous_history,\n    v3_confirmation_gate, wilson_interval,\n)


class WalkForwardBacktestTests(unittest.TestCase):
    def test_v3_requires_standard_confirmation(self):
        context = {"confirmation_mode": "STRICT", "trend_alignment": "BULLISH",
                   "momentum_state": "UPSIDE_ACCELERATING"}
        self.assertEqual(v3_confirmation_gate("UP", context), "NO TRADE")

    def test_v3_requires_trend_alignment(self):
        context = {"confirmation_mode": "STANDARD", "trend_alignment": "BEARISH",
                   "momentum_state": "UPSIDE_ACCELERATING"}
        self.assertEqual(v3_confirmation_gate("UP", context), "NO TRADE")

    def test_v3_requires_momentum_confirmation(self):
        context = {"confirmation_mode": "STANDARD", "trend_alignment": "BULLISH",
                   "momentum_state": "DOWNSIDE_ACCELERATING"}
        self.assertEqual(v3_confirmation_gate("UP", context), "NO TRADE")

    def test_v3_passes_confirmed_up_and_down(self):
        up = {"confirmation_mode": "STANDARD", "trend_alignment": "BULLISH",
              "momentum_state": "UPSIDE_SLOWING_OR_STEADY"}
        down = {"confirmation_mode": "STANDARD", "trend_alignment": "BEARISH",
                "momentum_state": "DOWNSIDE_ACCELERATING"}
        self.assertEqual(v3_confirmation_gate("UP", up), "UP")
        self.assertEqual(v3_confirmation_gate("DOWN", down), "DOWN")

    def test_no_trade_stays_no_trade(self):
        context = {"confirmation_mode": "STANDARD", "trend_alignment": "BULLISH",
                   "momentum_state": "UPSIDE_ACCELERATING"}
        self.assertEqual(v3_confirmation_gate("NO TRADE", context), "NO TRADE")

    def test_wilson_interval_bounds(self):
        low, high = wilson_interval(8, 10)
        self.assertLess(low, 0.8)
        self.assertGreater(high, 0.8)

    def test_empty_interval_is_nan(self):
        low, high = wilson_interval(0, 0)
        self.assertNotEqual(low, low)
        self.assertNotEqual(high, high)

    def test_contiguous_history_requires_every_minute(self):
        import numpy as np
        from walk_forward_backtest import CANDLE_MS
        boundary = 2_000_000_000_000
        good = pd.DataFrame({"timestamp": np.arange(boundary - 300 * CANDLE_MS, boundary, CANDLE_MS)})
        self.assertTrue(has_contiguous_history(good, boundary))
        gap = good.drop(index=100)
        self.assertFalse(has_contiguous_history(gap, boundary))

    def test_outcome_window_requires_all_five_minutes(self):
        from walk_forward_backtest import CANDLE_MS
        boundary = 2_000_000_000_000
        full = pd.DataFrame(index=range(boundary, boundary + 300_000, CANDLE_MS))
        self.assertTrue(has_complete_outcome_window(full, boundary))
        missing = full.drop(index=boundary + 120_000)
        self.assertFalse(has_complete_outcome_window(missing, boundary))


if __name__ == "__main__":
    unittest.main()
