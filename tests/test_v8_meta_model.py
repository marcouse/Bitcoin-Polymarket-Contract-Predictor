import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from v8_meta_model import BASE_MODELS, prepare, run


class V8MetaModelTests(unittest.TestCase):
    def make_frame(self, n=1200):
        rng = np.random.default_rng(31)
        latent = rng.normal(size=n)
        y = (latent + rng.normal(0, 0.8, n) > 0).astype(int)
        rows = []
        for model_i, name in enumerate(BASE_MODELS):
            noise = rng.normal(0, 0.7 + model_i * 0.05, n)
            p = 1 / (1 + np.exp(-(latent + noise)))
            for i in range(n):
                rows.append({
                    "model": name, "row_index": i,
                    "boundary_utc": pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(minutes=5*i),
                    "market_outcome": "UP" if y[i] else "DOWN",
                    "probability_up": float(p[i]),
                })
        return pd.DataFrame(rows)

    def test_prepare_aligns_all_base_models(self):
        frame = self.make_frame(400)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "predictions.csv"
            frame.to_csv(path, index=False)
            x, y, stamps = prepare(path)
        self.assertEqual(x.shape, (400, len(BASE_MODELS)))
        self.assertEqual(len(y), 400)
        self.assertEqual(len(stamps), 400)

    def test_prepare_rejects_missing_model_predictions(self):
        frame = self.make_frame(400)
        frame = frame[~((frame.model == BASE_MODELS[-1]) & (frame.row_index == 7))]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "predictions.csv"
            frame.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                prepare(path)

    def test_run_creates_report_and_final_predictions(self):
        frame = self.make_frame(1200)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "predictions.csv"
            frame.to_csv(path, index=False)
            report = run(path, Path(d) / "out")
            self.assertEqual(report["split"]["meta_training_rows"], 600)
            self.assertEqual(report["split"]["validation_diagnostic_rows"], 300)
            self.assertEqual(report["split"]["untouched_final_test_rows"], 300)
            self.assertTrue((Path(d) / "out" / "v8_report.json").exists())
            self.assertTrue((Path(d) / "out" / "v8_final_predictions.csv").exists())


if __name__ == "__main__":
    unittest.main()
