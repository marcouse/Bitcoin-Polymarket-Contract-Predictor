import unittest
import numpy as np
import pandas as pd
from v7_robustness_validation import _fit_calibrator, _apply, _folds, _regimes

class V7RobustnessTests(unittest.TestCase):
    def test_rolling_folds_are_chronological_and_disjoint(self):
        folds=_folds(1600)
        self.assertGreaterEqual(len(folds),2)
        for i,(v,t,e) in enumerate(folds):
            self.assertLess(v,t); self.assertLess(t,e)
            if i: self.assertGreaterEqual(v,folds[i-1][2]-200)

    def test_calibration_methods_return_probabilities(self):
        rng=np.random.default_rng(7)
        p=rng.uniform(.1,.9,600); y=(rng.random(600)<p).astype(int)
        for kind in ("none","platt","isotonic"):
            model=_fit_calibrator(kind,p[:400],y[:400])
            out=_apply(kind,model,p[400:])
            self.assertEqual(len(out),200)
            self.assertTrue(np.isfinite(out).all())
            self.assertTrue(((out>=0)&(out<=1)).all())

    def test_regimes_use_past_candles_and_return_labels(self):
        ts=np.arange(1000,dtype=np.int64)*60000
        close=100*np.exp(np.cumsum(np.random.default_rng(3).normal(0,.001,1000)))
        c=pd.DataFrame({"timestamp":ts,"close":close})
        r=_regimes(c,[int(ts[800]+60000),int(ts[900]+60000)])
        self.assertEqual(len(r),2)
        self.assertTrue(all(x[0] in ("HIGH_VOL","LOW_VOL","UNKNOWN") for x in r))
        self.assertTrue(all(x[1] in ("TRENDING","RANGE","UNKNOWN") for x in r))

if __name__=="__main__": unittest.main()
