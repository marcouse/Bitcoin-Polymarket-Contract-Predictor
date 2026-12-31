import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from v8_melchior_specialist_research import run_research


class SpecialistResearchTests(unittest.TestCase):
    def test_research_runner_writes_predictions_and_report(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            n = 700
            ts = np.arange(n, dtype=np.int64) * 60_000
            close = 60000 * (1.0001 ** np.arange(n))
            opening = np.r_[close[0], close[:-1]]
            candles = pd.DataFrame({
                "timestamp": ts, "open": opening,
                "high": np.maximum(opening, close)*1.001,
                "low": np.minimum(opening, close)*0.999,
                "close": close, "volume": np.full(n, 100.0),
            })
            candles.to_csv(root/"candles.csv", index=False)
            boundaries = [300, 305, 310, 315, 320, 325, 330, 335, 340, 345, 350, 355]
            rows = []
            for b in boundaries:
                rows.append({"boundary_utc": pd.Timestamp(b*60_000, unit="ms", tz="UTC").isoformat(),
                             "outcome": "UP" if b % 2 else "DOWN"})
            pd.DataFrame(rows).to_csv(root/"predictions.csv", index=False)
            report = run_research(str(root/"candles.csv"), str(root/"predictions.csv"), str(root/"out"))
            self.assertEqual(report["status"], "standalone research only; not integrated into MELCHIOR")
            self.assertTrue((root/"out"/"specialist_predictions.csv").exists())
            self.assertTrue((root/"out"/"specialist_report.json").exists())


if __name__ == "__main__":
    unittest.main()
