import tempfile, unittest
from pathlib import Path
import numpy as np, pandas as pd
from v8_melchior_reevaluation import run

class MelchiorReevaluationTests(unittest.TestCase):
    def test_horizon_and_setup_scorecards_are_written(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); n=700
            ts=np.arange(n,dtype=np.int64)*60000
            close=60000*(1.0001**np.arange(n))
            opening=np.r_[close[0],close[:-1]]
            candles=pd.DataFrame({"timestamp":ts,"open":opening,
                "high":np.maximum(opening,close)*1.001,"low":np.minimum(opening,close)*.999,
                "close":close,"volume":np.full(n,100.)})
            candles.to_csv(root/"candles.csv",index=False)
            rows=[{"boundary_utc":pd.Timestamp(b*60000,unit="ms",tz="UTC").isoformat(),"outcome":"UP"}
                  for b in (350,400,450)]
            pd.DataFrame(rows).to_csv(root/"pred.csv",index=False)
            report=run(str(root/"candles.csv"),str(root/"pred.csv"),str(root/"out"))
            self.assertEqual(report["evaluated_boundaries"],3)
            self.assertTrue((root/"out"/"melchior_horizon_scorecards.csv").exists())
            scores=pd.read_csv(root/"out"/"melchior_horizon_scorecards.csv")
            self.assertIn("MELCHIOR_FAST_1M",set(scores.engine))
            self.assertIn("accuracy_wilson_95_pct",set(scores.columns))
            self.assertIn("paired_comparisons_vs_current_wrapper",report)
            self.assertIn("1",report["paired_comparisons_vs_current_wrapper"])
if __name__=="__main__": unittest.main()
