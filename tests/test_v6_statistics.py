import unittest
import numpy as np
import pandas as pd
from v6_statistical_validation import evaluate, wilson, _holm


class V6StatisticsTests(unittest.TestCase):
    def test_wilson_interval(self):
        lo, hi = wilson(55, 100)
        self.assertLess(lo, 55)
        self.assertGreater(hi, 55)

    def test_holm_adjustment_is_monotone(self):
        adjusted = _holm({"a": 0.01, "b": 0.03, "c": 0.2})
        self.assertGreaterEqual(adjusted["a"], 0.01)
        self.assertLessEqual(adjusted["a"], adjusted["b"])
        self.assertLessEqual(adjusted["b"], adjusted["c"])

    def test_evaluator_rejects_unmatched_rows(self):
        import tempfile, os
        rows = []
        for model in ("v4_logistic_15", "logistic_hgb_ensemble"):
            for i in range(100):
                if model == "logistic_hgb_ensemble" and i == 99:
                    continue
                rows.append({"model": model, "row_index": i,
                             "market_outcome": "UP" if i%2 else "DOWN",
                             "probability_up": 0.6 if i%2 else 0.4})
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            pd.DataFrame(rows).to_csv(f.name, index=False)
            path = f.name
        try:
            with self.assertRaises(ValueError):
                evaluate(path, block_length=10, iterations=1000)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
