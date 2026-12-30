import unittest

import numpy as np
import pandas as pd

from v8_computers import (
    balthasar_quantitative, casper_external, magi_council, melchior_technical,
)


def candles(n=100, trend=0.0005):
    close = 60000 * (1 + trend) ** np.arange(n)
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * 1.001
    low = np.minimum(open_, close) * 0.999
    return pd.DataFrame({
        "open": open_, "high": high, "low": low,
        "close": close, "volume": np.full(n, 100.0),
    })


class V8ComputersTests(unittest.TestCase):
    def test_melchior_returns_standard_auditable_opinion(self):
        opinion = melchior_technical(candles())
        self.assertEqual(opinion.computer, "MELCHIOR")
        self.assertIn(opinion.direction, {"UP", "DOWN", "NO TRADE"})
        self.assertFalse(opinion.is_probability)
        self.assertTrue(opinion.evidence)

    def test_balthasar_uses_meta_score_without_claiming_calibration(self):
        opinion = balthasar_quantitative(
            {"logistic": 0.68, "boosting": 0.64, "trees": 0.66},
            meta_probability_up=0.67,
        )
        self.assertEqual(opinion.computer, "BALTHASAR")
        self.assertAlmostEqual(opinion.probability_up, 0.67)
        self.assertFalse(opinion.is_probability)

    def test_balthasar_rejects_invalid_probability(self):
        with self.assertRaises(ValueError):
            balthasar_quantitative({"bad": 1.2})

    def test_casper_abstains_when_external_coverage_is_insufficient(self):
        opinion = casper_external({"funding_rate_bps": 1.0})
        self.assertTrue(opinion.abstain)
        self.assertEqual(opinion.direction, "NO TRADE")

    def test_casper_uses_only_supplied_external_inputs(self):
        opinion = casper_external({
            "cross_exchange_returns_bps": {"coinbase": 8.0, "kraken": 7.0},
            "news_sentiment": 0.6,
            "macro_event_risk": 0.1,
        })
        self.assertIn("cross-exchange median return", " ".join(opinion.evidence).lower())
        self.assertFalse(opinion.is_probability)

    def test_council_does_not_force_consensus(self):
        m = melchior_technical(candles())
        b = balthasar_quantitative({"a": 0.70, "b": 0.72}, 0.71)
        c = casper_external({
            "cross_exchange_returns_bps": {"a": -10.0, "b": -9.0},
            "news_sentiment": -0.6,
        })
        result = magi_council([m, b, c])
        self.assertIn(result["decision"], {"UP", "DOWN", "NO TRADE"})
        self.assertFalse(result["is_trade_authorization"])

    def test_council_requires_all_three_distinct_computers(self):
        op = balthasar_quantitative({"a": 0.6, "b": 0.62}, 0.61)
        with self.assertRaises(ValueError):
            magi_council([op, op, op])


if __name__ == "__main__":
    unittest.main()
