import unittest
import numpy as np
import pandas as pd
from v7_robustness_validation import _fit_calibrator, _apply, _folds, _regimes, _selective_lift_block_bootstrap, _supported_regime_rows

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
        base=1_766_000_000_000
        ts=base+np.arange(1000,dtype=np.int64)*60000
        close=100*np.exp(np.cumsum(np.random.default_rng(3).normal(0,.001,1000)))
        c=pd.DataFrame({"timestamp":ts,"close":close})
        r=_regimes(c,[int(ts[800]+60000),int(ts[900]+60000)])
        self.assertEqual(len(r),2)
        self.assertTrue(all(x[0] in ("HIGH_VOL","LOW_VOL","UNKNOWN") for x in r))
        self.assertTrue(all(x[1] in ("TRENDING","RANGE","UNKNOWN") for x in r))


    def test_regimes_normalize_epoch_seconds(self):
        base=1_766_000_000
        ts=base+np.arange(1000,dtype=np.int64)*60
        close=100*np.exp(np.cumsum(np.random.default_rng(4).normal(0,.001,1000)))
        c=pd.DataFrame({"timestamp":ts,"close":close})
        out=_regimes(c,[int((ts[800]+60)*1000)])
        self.assertNotEqual(out[0],("UNKNOWN","UNKNOWN"))

    def test_future_candles_do_not_change_prior_regime(self):
        base=1_766_000_000_000
        ts=base+np.arange(1000,dtype=np.int64)*60000
        rng=np.random.default_rng(11)
        close=100*np.exp(np.cumsum(rng.normal(0,.001,1000)))
        c=pd.DataFrame({"timestamp":ts,"close":close})
        boundary=int(ts[800]+60000)
        first=_regimes(c,[boundary])[0]
        c.loc[801:,"close"]=c.loc[801:,"close"]*5
        second=_regimes(c,[boundary])[0]
        self.assertEqual(first,second)

    def test_bootstrap_uses_only_supported_threshold_folds(self):
        y=np.array([1,0]*100); pred=np.array([1,0]*100); active=np.array([True]*100+[False]*100)
        result=_selective_lift_block_bootstrap([
            {"y":y,"pred":pred,"active":active,"threshold_supported":True},
            {"y":y,"pred":pred,"active":np.zeros(200,dtype=bool),"threshold_supported":False}
        ],iterations=100,block=10)
        self.assertEqual(result["folds"],1)
        self.assertEqual(result["accepted_signals"],100)
        self.assertIsNotNone(result["ci95_pp"])


    def test_regime_rows_exclude_folds_without_supported_threshold(self):
        y=np.array([1,0,1,0])
        pred=np.array([1,1,1,0])
        active=np.array([True,True,False,True])
        decisions={
            1:{"y":y[:2],"p":np.array([.7,.6]),"active":active[:2],"pred":pred[:2],
               "threshold_supported":True,"start":0,"end":2},
            2:{"y":y[2:],"p":np.array([.4,.8]),"active":active[2:],"pred":pred[2:],
               "threshold_supported":False,"start":2,"end":4}
        }
        rows=_supported_regime_rows(decisions,[("LOW_VOL","RANGE")]*4)
        self.assertEqual(len(rows),2)
        self.assertEqual({r["fold"] for r in rows},{1})

if __name__=="__main__": unittest.main()
