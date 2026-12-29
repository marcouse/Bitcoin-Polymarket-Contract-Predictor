"""V7 robustness suite: calibration, rolling selective validation, and past-only regimes."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from v7_selective_prediction import PRIMARY, CONTROL, _logit, calibration_metrics, selective_metrics, select_threshold

def _fit_calibrator(kind, p, y):
    if kind == "none": return None
    if len(p) < 100 or len(np.unique(y)) < 2: raise ValueError("Insufficient calibration data")
    if kind == "platt":
        m=LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000).fit(_logit(p), y)
        if m.coef_[0,0] <= 0: raise ValueError("Non-monotonic Platt fit")
        return m
    m=IsotonicRegression(out_of_bounds="clip").fit(p,y)
    return m

def _apply(kind, model, p):
    if kind == "none": return np.asarray(p,float)
    if kind == "platt": return model.predict_proba(_logit(p))[:,1]
    return np.clip(model.predict(p),1e-6,1-1e-6)

def _regimes(candles, boundaries):
    c=candles.copy()
    need={"timestamp","close"}
    if not need.issubset(c.columns): raise ValueError("Candles need timestamp and close")
    c["timestamp"]=pd.to_numeric(c.timestamp,errors="coerce")
    c["close"]=pd.to_numeric(c.close,errors="coerce")
    c=c.dropna(subset=["timestamp","close"]).copy()
    # Normalize common epoch units to milliseconds. Coinbase's collector writes
    # ms, while older cached exports may contain seconds or nanoseconds.
    scale=float(c["timestamp"].abs().median()) if len(c) else 0.0
    if scale and scale < 1e11:
        c["timestamp"]=c["timestamp"]*1000.0
    elif scale > 1e14:
        c["timestamp"]=c["timestamp"]/1_000_000.0
    c=c.drop_duplicates("timestamp").sort_values("timestamp")
    c["lr"]=np.log(c.close).diff()
    c["rv60"]=c.lr.rolling(60,min_periods=60).std(ddof=0)
    c["trend60"]=c.close/c.close.shift(60)-1
    ts=c.timestamp.to_numpy(dtype=np.int64); rv=c.rv60.to_numpy(float); tr=c.trend60.to_numpy(float)
    rows=[]
    for b in boundaries:
        # strictly candles ending before the contract boundary
        j=np.searchsorted(ts,int(b)-60000,side="right")-1
        if j<0: rows.append(("UNKNOWN","UNKNOWN")); continue
        v=rv[j]; t=tr[j]
        if not np.isfinite(v) or not np.isfinite(t): rows.append(("UNKNOWN","UNKNOWN")); continue
        # Rolling values are classified against expanding past-only distributions.
        # Exclude the current observation from its own volatility reference
        # distribution: the cutoff is built strictly from earlier completed
        # rolling-volatility observations.
        hist=rv[:j]; hist=hist[np.isfinite(hist)]
        if not len(hist): rows.append(("UNKNOWN","UNKNOWN")); continue
        med=float(np.median(hist))
        vol="HIGH_VOL" if v>med else "LOW_VOL"
        trend="TRENDING" if abs(t)>=0.0015 else "RANGE"
        rows.append((vol,trend))
    return rows

def _folds(n, min_train=400, val_size=200, test_size=200):
    starts=list(range(min_train, n-val_size-test_size+1, test_size))
    if len(starts)<2: raise ValueError(f"Need >=2 chronological test folds; got {len(starts)} for {n} rows")
    return [(s,s+val_size,s+val_size+test_size) for s in starts]

def _boot_delta(a,b,iterations=4000,seed=20261228,block=10):
    # paired moving-block bootstrap of hit-rate difference on identical accepted rows
    a=np.asarray(a,bool); b=np.asarray(b,bool)
    if len(a)<100: return {"ci95_pp":None,"p_two_sided":None,"n":len(a)}
    d=(a.astype(float)-b.astype(float)); rng=np.random.default_rng(seed); n=len(d); k=int(np.ceil(n/block))
    vals=np.empty(iterations)
    for i in range(iterations):
        ix=np.concatenate([rng.integers(0,n,size=block) for _ in range(k)])[:n]
        vals[i]=d[ix].mean()*100
    obs=d.mean()*100
    return {"delta_pp":round(float(obs),3),"ci95_pp":[round(float(x),3) for x in np.quantile(vals,[.025,.975])],
            "p_two_sided":round(float((np.sum(np.abs(vals)>=abs(obs))+1)/(iterations+1)),4),"n":n,
            "block_rows":block,"iterations":iterations}

def _selective_lift_block_bootstrap(fold_data,iterations=2000,block=10,seed=20261228):
    """Paired moving-block CI for accepted accuracy minus all-row accuracy.

    Resampling stays within each chronological test fold; only folds with a
    threshold selected on their own validation block are eligible.
    """
    usable=[d for d in fold_data if d.get("threshold_supported") and np.asarray(d["active"]).any()]
    if not usable:
        return {"delta_pp":None,"ci95_pp":None,"p_two_sided":None,"accepted_signals":0,"folds":0}
    def metric(sampled):
        ys=np.concatenate([x[0] for x in sampled])
        preds=np.concatenate([x[1] for x in sampled])
        active=np.concatenate([x[2] for x in sampled])
        if not active.any(): return np.nan
        return (np.mean(preds[active]==ys[active])-np.mean(preds==ys))*100
    arrays=[(np.asarray(d["y"],int),np.asarray(d["pred"],int),np.asarray(d["active"],bool)) for d in usable]
    observed=metric(arrays)
    rng=np.random.default_rng(seed); draws=[]
    for _ in range(iterations):
        sampled=[]
        for y,p,a in arrays:
            n=len(y); chunks=[]
            while sum(len(z) for z in chunks)<n:
                start=int(rng.integers(0,max(1,n-block+1)))
                chunks.append(np.arange(start,min(start+block,n)))
            ix=np.concatenate(chunks)[:n]
            sampled.append((y[ix],p[ix],a[ix]))
        value=metric(sampled)
        if np.isfinite(value): draws.append(value)
    if not draws:
        return {"delta_pp":round(float(observed),3),"ci95_pp":None,"p_two_sided":None,
                "accepted_signals":int(sum(d["active"].sum() for d in usable)),"folds":len(usable)}
    lo,hi=np.quantile(draws,[.025,.975])
    # Center the bootstrap distribution under the null before estimating p.
    null_deviations=np.asarray(draws)-observed
    pval=(np.sum(np.abs(null_deviations)>=abs(observed))+1)/(len(draws)+1)
    return {"delta_pp":round(float(observed),3),"ci95_pp":[round(float(lo),3),round(float(hi),3)],
            "p_two_sided":round(float(pval),4),
            "accepted_signals":int(sum(d["active"].sum() for d in usable)),
            "folds":len(usable),"iterations":len(draws),"block_rows":block}

def _supported_regime_rows(all_decisions, regimes):
    """Return regime observations only for folds with validation-supported thresholds."""
    rows=[]
    for fold_no,d in all_decisions.items():
        if not d.get("threshold_supported"):
            continue
        s,e=d["start"],d["end"]
        for i in range(s,e):
            vol,tr=regimes[i]
            rows.append({"fold":fold_no,"volatility":vol,"trend":tr,
                "y":int(d["y"][i-s]),"p":float(d["p"][i-s]),
                "active":bool(d["active"][i-s]),"pred":int(d["pred"][i-s])})
    return rows


def run(pred_path,candle_path,out_dir):
    raw=pd.read_csv(pred_path)
    candles=pd.read_csv(candle_path)
    req={"model","row_index","boundary_utc","market_outcome","probability_up"}
    if not req.issubset(raw.columns): raise ValueError(f"Missing prediction fields: {sorted(req-set(raw.columns))}")
    results={}; all_decisions={}
    for name in (PRIMARY,CONTROL):
        f=raw[raw.model==name].copy().sort_values("row_index").reset_index(drop=True)
        f["boundary_utc"]=pd.to_datetime(f.boundary_utc,utc=True)
        y=(f.market_outcome.astype(str).str.upper()=="UP").to_numpy(int)
        p=pd.to_numeric(f.probability_up,errors="coerce").to_numpy(float)
        if len(p)!=len(y) or not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise ValueError("Invalid prediction series")
        folds=_folds(len(f)); fold_rows=[]; cal_aggregate={k:[] for k in ("none","platt","isotonic")}
        for fold_no,(vstart,tstart,tend) in enumerate(folds,1):
            # Calibration uses only observations before threshold-selection period.
            cal_start=max(0,vstart-500); cp=p[cal_start:vstart]; cy=y[cal_start:vstart]
            vp=p[vstart:tstart]; vy=y[vstart:tstart]
            tp=p[tstart:tend]; ty=y[tstart:tend]
            for kind in ("none","platt","isotonic"):
                try:
                    model=_fit_calibrator(kind,cp,cy); cv=_apply(kind,model,vp); ct=_apply(kind,model,tp)
                    margin,_=select_threshold(vy,cv,min_signals=50,min_accuracy_pct=52.0)
                    if margin is None: continue
                    active=np.abs(ct-.5)>=margin
                    pred=(ct>=.5).astype(int)
                    metrics=selective_metrics(ty,ct,margin)
                    cal_aggregate[kind].append({"brier":calibration_metrics(ty,ct)["brier_score"],
                        "log_loss":calibration_metrics(ty,ct)["log_loss"],
                        "ece":calibration_metrics(ty,ct)["ece_10_equal_width_bins"],
                        "signals":int(active.sum()),"correct":int((pred[active]==ty[active]).sum()),
                        "total":len(ty),"margin":margin,"fold":fold_no})
                except ValueError: continue
            # Canonical Platt selection for threshold-stability/regime evaluation.
            model=_fit_calibrator("platt",cp,cy); cv=_apply("platt",model,vp); ct=_apply("platt",model,tp)
            margin,_=select_threshold(vy,cv,min_signals=50,min_accuracy_pct=52.0)
            threshold_supported=margin is not None
            # Keep a conservative fallback for diagnostics only. It is never
            # counted as a validation-selected threshold or milestone evidence.
            applied_margin=float(margin) if threshold_supported else 0.15
            pred=(ct>=.5).astype(int)
            active=(np.abs(ct-.5)>=applied_margin) if threshold_supported else np.zeros(len(ct),dtype=bool)
            fold_rows.append({"fold":fold_no,"calibration_rows":len(cp),"selection_rows":len(vy),"test_rows":len(ty),
                "threshold_supported":bool(threshold_supported),"selected_margin":float(margin) if threshold_supported else None,
                "applied_fallback_margin":None if threshold_supported else applied_margin,
                "signals":int(active.sum()),"coverage_pct":round(float(active.mean()*100),2),
                "selective_accuracy_pct":round(float((pred[active]==ty[active]).mean()*100),2) if active.any() else None,
                "all_row_accuracy_pct":round(float((pred==ty).mean()*100),2),
                "selective_brier":round(float(np.mean((ct[active]-ty[active])**2)),6) if active.any() else None,
                "test_start":str(f.boundary_utc.iloc[tstart]),"test_end":str(f.boundary_utc.iloc[tend-1])})
            if name==PRIMARY:
                all_decisions.setdefault(fold_no,{"y":ty,"p":ct,"active":active,"pred":pred,
                    "threshold_supported":bool(threshold_supported),"start":tstart,"end":tend})
        cal_summary={}
        for kind,rows in cal_aggregate.items():
            total=sum(x["total"] for x in rows); signals=sum(x["signals"] for x in rows); correct=sum(x["correct"] for x in rows)
            cal_summary[kind]={"folds_with_threshold":len(rows),"mean_brier":round(float(np.mean([x["brier"] for x in rows])),6) if rows else None,
                "mean_log_loss":round(float(np.mean([x["log_loss"] for x in rows])),6) if rows else None,
                "mean_ece":round(float(np.mean([x["ece"] for x in rows])),6) if rows else None,
                "pooled_selective_accuracy_pct":round(correct/signals*100,3) if signals else None,
                "pooled_coverage_pct":round(signals/total*100,3) if total else None,"fold_detail":rows}
        supported=[x for x in fold_rows if x["threshold_supported"]]
        results[name]={"calibration_comparison":cal_summary,"rolling_selective_folds":fold_rows,
            "threshold_stability":{"folds":len(fold_rows),"validated_threshold_folds":len(supported),
                "margins":[x["selected_margin"] for x in supported],
                "margin_range":round(max(x["selected_margin"] for x in supported)-min(x["selected_margin"] for x in supported),3) if supported else None,
                "positive_selective_lift_folds":sum(x["selective_accuracy_pct"] is not None and x["selective_accuracy_pct"]>x["all_row_accuracy_pct"] for x in supported)}}
    # Regime stratification on primary model's held-out rolling test predictions.
    f=raw[raw.model==PRIMARY].copy().sort_values("row_index").reset_index(drop=True)
    f["boundary_utc"]=pd.to_datetime(f.boundary_utc,utc=True)
    # Convert timezone-aware timestamps through Unix seconds explicitly:
    # pandas may store datetime64 at second, microsecond, or nanosecond resolution.
    boundary_ms=f.boundary_utc.map(lambda stamp:int(stamp.timestamp()*1000)).to_numpy(dtype=np.int64)
    regimes=_regimes(candles,boundary_ms)
    regime_rows=_supported_regime_rows(all_decisions,regimes)
    regime_summary={}
    rr=pd.DataFrame(regime_rows)
    for key,group in rr.groupby(["volatility","trend"]):
        a=group[group.active]
        regime_summary["/".join(key)]={"rows":len(group),"signals":len(a),
            "coverage_pct":round(len(a)/len(group)*100,2),
            "selective_accuracy_pct":round(float((a.pred==a.y).mean()*100),2) if len(a) else None,
            "all_row_accuracy_pct":round(float((group.pred==group.y).mean()*100),2),
            "selective_brier":round(float(np.mean((a.p-a.y)**2)),6) if len(a) else None}
    primary=results[PRIMARY]; v4=results[CONTROL]
    pacc=primary["calibration_comparison"]["platt"]["pooled_selective_accuracy_pct"]
    coverage=primary["calibration_comparison"]["platt"]["pooled_coverage_pct"]
    platt_folds=primary["calibration_comparison"]["platt"]["folds_with_threshold"]
    lifts=primary["threshold_stability"]["positive_selective_lift_folds"]
    supported=primary["threshold_stability"]["validated_threshold_folds"]
    threshold_range=primary["threshold_stability"]["margin_range"]
    signal_folds=sum(v["threshold_supported"] and v["signals"]>=30 for v in primary["rolling_selective_folds"])
    lift_inference=_selective_lift_block_bootstrap(list(all_decisions.values()))
    lift_ci=lift_inference["ci95_pp"]
    criteria={
        "at_least_2_platt_threshold_folds":platt_folds>=2,
        "selective_accuracy_at_least_55_pct":pacc is not None and pacc>=55,
        "coverage_at_least_20_pct":coverage is not None and coverage>=20,
        "selective_lift_in_at_least_2_folds":lifts>=2,
        "block_bootstrap_lift_ci_lower_gt_zero":lift_ci is not None and lift_ci[0]>0,
        "threshold_range_at_most_0_10":threshold_range is not None and threshold_range<=0.10,
        "at_least_2_test_folds_with_30_signals":signal_folds>=2,
        "at_least_2_observed_market_regimes":len(regime_summary)>=2
    }
    # Milestone means repeatable out-of-sample selectivity, not V4 superiority.
    passed=all(criteria.values())
    report={"experiment":"V7 three-part robustness validation","data_rows":len(f),
      "test_1_calibration_comparison":{name:results[name]["calibration_comparison"] for name in (PRIMARY,CONTROL)},
      "test_2_threshold_stability":{name:results[name]["threshold_stability"] for name in (PRIMARY,CONTROL)},
      "test_3_regime_robustness":{"groups":regime_summary,
        "classification_counts":{str(k):int(v) for k,v in pd.Series([f"{a}/{b}" for a,b in regimes]).value_counts().items()},
        "candle_timestamp_min":int(pd.to_numeric(candles.timestamp,errors="coerce").min()),
        "candle_timestamp_max":int(pd.to_numeric(candles.timestamp,errors="coerce").max()),
        "boundary_min_ms":int(boundary_ms.min()),
        "boundary_max_ms":int(boundary_ms.max())},
      "folds":{name:results[name]["rolling_selective_folds"] for name in (PRIMARY,CONTROL)},
      "milestone_gate":{"decision":"V7_SELECTIVE_ROBUSTNESS_MILESTONE_PASSED" if passed else "V7_SELECTIVE_ROBUSTNESS_MILESTONE_NOT_MET",
        "passed":bool(passed),"criteria":criteria,
        "observed":{"platt_folds":platt_folds,"pooled_selective_accuracy_pct":pacc,
        "pooled_coverage_pct":coverage,"positive_lift_folds":lifts,
        "block_bootstrap_selective_lift":lift_inference,
        "validated_threshold_folds":supported,"threshold_range":threshold_range,
        "test_folds_with_30_signals":signal_folds,"regime_groups":len(regime_summary)}},
      "limitations":["Rolling folds reuse one historical source window and are not independent future-market replication.",
        "Regime performance includes only test folds whose thresholds were selected successfully on preceding validation data; volatility baselines exclude the current observation. Coinbase remains an exchange proxy.",
        "Calibration method comparison is descriptive across fold test blocks; no method is declared superior absent consistent metric improvement.",
        "This milestone validates a selective research mechanism, not V4 superiority, profitable execution, or live trading readiness.",
        "No Polymarket fills, contract prices, fees, spread, slippage, or settlement-oracle equivalence are modeled."]}
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    (out/"v7_robustness_report.json").write_text(json.dumps(report,indent=2))
    (out/"v7_robustness_report.md").write_text("# V7 Robustness Validation\n\n"+json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2)); return report

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--predictions",default="v5-results/v5_holdout_predictions.csv")
    p.add_argument("--candles",default="backtest-results/btc_usd_1m.csv"); p.add_argument("--output-dir",default="v7-results")
    a=p.parse_args(); run(a.predictions,a.candles,a.output_dir)
