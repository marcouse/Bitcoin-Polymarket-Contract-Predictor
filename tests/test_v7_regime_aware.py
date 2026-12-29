import unittest

import numpy as np

from v7_regime_aware import _metric, _paired_block_bootstrap, _choose_threshold


class V7RegimeAwareTests(unittest.TestCase):
    def test_metric_reports_no_trade_when_no_rows_accepted(self):
        result = _metric(
            np.array([0, 1, 0]),
            np.array([0.2, 0.8, 0.4]),
            np.array([False, False, False]),
        )
        self.assertEqual(result["signals"], 0)
        self.assertEqual(result["coverage_pct"], 0.0)
        self.assertIsNone(result["selective_accuracy_pct"])

    def test_threshold_requires_minimum_validation_signals(self):
        y = np.array([0, 1] * 20)
        p = np.array([0.1, 0.9] * 20)
        self.assertIsNone(_choose_threshold(y, p, min_signals=50))

    def test_bootstrap_compares_strategies_on_paired_rows(self):
        y = np.array([0, 1] * 100)
        p = np.where(y == 1, 0.8, 0.2)
        global_active = np.ones(200, dtype=bool)
        regime_active = np.array([True] * 100 + [False] * 100)
        result = _paired_block_bootstrap(
            y, p, global_active, regime_active, [(0, 200)],
            iterations=100, block=10, seed=9,
        )
        self.assertIsNotNone(result["delta_pp"])
        self.assertIsNotNone(result["ci95_pp"])
        self.assertEqual(result["iterations"], 100)


if __name__ == "__main__":
    unittest.main()
