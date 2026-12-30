import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from v8_build_computer_predictions import BASE_MODELS, build


class V8PredictionBuilderTests(unittest.TestCase):
    def test_builds_aligned_computer_opinions_and_casper_abstains_without_archive(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            timestamps = np.arange(0, 312, dtype=np.int64) * 60_000
            close = 60000 * (1.0001 ** np.arange(len(timestamps)))
            candles = pd.DataFrame({
                "timestamp": timestamps,
                "open": np.r_[close[0], close[:-1]],
                "high": close * 1.001,
                "low": close * 0.999,
                "close": close,
                "volume": np.full(len(close), 100.0),
            })
            candles.to_csv(root/"candles.csv", index=False)
            boundaries = [300*60_000, 305*60_000, 310*60_000]
            rows = []
            meta = []
            for i, boundary in enumerate(boundaries):
                stamp = pd.Timestamp(boundary, unit="ms", tz="UTC")
                outcome = "UP" if i % 2 == 0 else "DOWN"
                meta.append({
                    "boundary_utc": stamp.isoformat(),
                    "market_outcome": outcome,
                    "probability_up_meta": 0.62 if outcome == "UP" else 0.38,
                })
                for model in BASE_MODELS:
                    rows.append({
                        "model": model,
                        "boundary_utc": stamp.isoformat(),
                        "market_outcome": outcome,
                        "probability_up": 0.62 if outcome == "UP" else 0.38,
                    })
            pd.DataFrame(rows).to_csv(root/"v5.csv", index=False)
            pd.DataFrame(meta).to_csv(root/"meta.csv", index=False)
            output = root/"opinions.csv"
            result = build(str(root/"candles.csv"), str(root/"v5.csv"),
                           str(root/"meta.csv"), str(output))
            self.assertTrue(output.exists())
            self.assertEqual(len(result), 9)
            self.assertEqual(result.boundary_utc.nunique(), 3)
            casper = result[result.computer == "CASPER"]
            self.assertTrue(casper.abstain.all())
            self.assertFalse(casper.data_available.any())


if __name__ == "__main__":
    unittest.main()
