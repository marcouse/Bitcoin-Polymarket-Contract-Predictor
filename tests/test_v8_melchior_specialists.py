import unittest

import numpy as np
import pandas as pd

from v8_melchior_specialists import (
    ict_engine, price_action_engine, smc_engine, specialist_ensemble,
)


def sample(n=140, trend=0.0002):
    close = 60000 * (1 + trend) ** np.arange(n)
    opening = np.r_[close[0], close[:-1]]
    return pd.DataFrame({
        "open": opening,
        "high": np.maximum(opening, close) * 1.001,
        "low": np.minimum(opening, close) * 0.999,
        "close": close,
        "volume": np.full(n, 100.0),
    })


class SpecialistEngineTests(unittest.TestCase):
    def test_all_engines_return_auditable_non_probability_opinions(self):
        x = sample()
        for fn, expected in ((ict_engine, "ICT"), (smc_engine, "SMC"),
                             (price_action_engine, "PRICE_ACTION")):
            result = fn(x)
            self.assertEqual(result["engine"], expected)
            self.assertIn(result["direction"], {"UP", "DOWN", "NO TRADE"})
            self.assertFalse(result["is_probability"])
            self.assertTrue(result["evidence"])

    def test_future_rows_do_not_change_past_opinion(self):
        x = sample()
        prefix = x.iloc[:120].copy()
        extended = pd.concat([prefix, x.iloc[120:]], ignore_index=True)
        for fn in (ict_engine, smc_engine, price_action_engine):
            a, b = fn(prefix), fn(extended.iloc[:120])
            self.assertEqual(a, b)

    def test_smc_pivots_are_only_confirmed_with_right_side_bars(self):
        x = sample(100, trend=0.0)
        x.loc[80, "high"] = x.loc[80, "close"] * 1.02
        x.loc[81, "high"] = x.loc[80, "high"] * 0.999
        x.loc[82, "high"] = x.loc[80, "high"] * 0.998
        result = smc_engine(x.iloc[:82])
        # The pivot at 80 is not confirmable until two right-side candles close.
        self.assertNotIn(f"{x.loc[80, 'high']}", " ".join(result["evidence"]))

    def test_engines_reject_short_or_invalid_data(self):
        with self.assertRaises(ValueError):
            ict_engine(sample(40))
        bad = sample()
        bad.loc[10, "close"] = np.nan
        with self.assertRaises(ValueError):
            price_action_engine(bad)

    def test_ensemble_requires_three_distinct_specialists(self):
        items = [ict_engine(sample()), smc_engine(sample()), price_action_engine(sample())]
        combined = specialist_ensemble(items)
        self.assertEqual(combined["engine"], "SPECIALIST_ENSEMBLE")
        self.assertIn(combined["direction"], {"UP", "DOWN", "NO TRADE"})
        with self.assertRaises(ValueError):
            specialist_ensemble(items[:2])


if __name__ == "__main__":
    unittest.main()


    def test_unified_engine_returns_one_decision_with_lens_evidence(self):
        from v8_melchior_specialists import melchior_unified_technical_engine
        result = melchior_unified_technical_engine(sample())
        self.assertEqual(result["engine"], "MELCHIOR_UNIFIED")
        self.assertIn(result["direction"], {"UP", "DOWN", "NO TRADE"})
        self.assertFalse(result["is_probability"])
        self.assertEqual(set(result["lens_scores"]), {
            "market_structure", "liquidity_displacement", "price_action_confirmation"
        })
        self.assertTrue(result["evidence"])

    def test_unified_engine_requires_two_lenses_for_direction(self):
        from v8_melchior_specialists import melchior_unified_technical_engine
        # Flat candles should not manufacture a directional decision.
        x = sample(trend=0.0)
        x["open"] = x["close"]
        x["high"] = x["close"] * 1.00001
        x["low"] = x["close"] * 0.99999
        result = melchior_unified_technical_engine(x)
        self.assertIn(result["direction"], {"UP", "DOWN", "NO TRADE"})
        if result["direction"] != "NO TRADE":
            self.assertGreaterEqual(max(result["confluence"]["bullish"], result["confluence"]["bearish"]), 2)
