"""Four leakage-aware investigations of MELCHIOR and BALTHASAR.

1) Technical ablation: remove one MELCHIOR component at a time.
2) BALTHASAR decomposition: compare each base model, all-model stack and
   leave-one-model-out stacks.
3) Disagreement analysis on exactly matched contracts.
4) Hybrid stack: add point-in-time MELCHIOR features to the five base forecasts.

All models are fitted on the earliest 50% of the V5 prequential holdout,
the middle 25% is threshold-selection/diagnostic only, and the final 25%
is held untouched until evaluation. No test-set threshold tuning.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analysis_engines import analyze_engines, analyze_multi_timeframe

BASE = ["v4_logistic_15", "v5_logistic", "hist_gradient_boosting",
        "extra_trees", "logistic_hgb_ensemble"]
CANDLE_MS = 60_000
TECH = ["mel_score", "mel_strength", "fast_score", "slow_score",
        "fast_trend", "fast_momentum", "fast_volume", "fast_support_resistance",
        "fast_reversal", "fast_pattern", "fast_sweep", "fast_rsi",
        "fast_roc5", "fast_relative_volume", "fast_atr_pct",
        "slow_rsi", "slow_roc5", "slow_relative_volume", "slow_atr_pct"]


def wilson(hits: int, n: int) -> list[float] | None:
    if not n:
        return None
    z=1.96; p=hits/n; den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    half=z*np.sqrt((p*(1-p)+z*z/(4*n))/n)/den
    return [round(max(0,mid-half)*100,2),round(min(1,mid+half)*100,2)]


def metrics(y: np.ndarray, pred: np.ndarray, active: np.ndarray | None=None) -> dict:
    """Score UP/DOWN predictions against either string or binary outcomes.

    The original implementation compared string predictions with integer
    labels (0/1), silently producing zero hits. Normalize labels before every
    comparison so all accuracy and balanced-accuracy fields are meaningful.
    """
    y = np.asarray(y)
    pred = np.asarray(pred)
    if y.ndim != 1 or pred.ndim != 1 or len(y) != len(pred):
        raise ValueError("y and pred must be one-dimensional arrays of equal length.")
    if np.issubdtype(y.dtype, np.number):
        if not np.isin(y, [0, 1]).all():
            raise ValueError("Numeric outcomes must be binary 0/1.")
        target = np.where(y == 1, "UP", "DOWN")
    else:
        target = np.char.upper(y.astype(str))
    if not np.isin(target, ["UP", "DOWN"]).all():
        raise ValueError("Outcomes must be UP/DOWN or binary 0/1.")
    pred = np.char.upper(pred.astype(str))
    if active is None:
        active = np.ones(len(target), dtype=bool)
    active = np.asarray(active, dtype=bool)
    if len(active) != len(target):
        raise ValueError("active mask must match outcome length.")
    ok = active & np.isin(pred, ["UP", "DOWN"])
    n = int(ok.sum())
    hits = int(np.sum(pred[ok] == target[ok]))
    if n:
        up = target[ok] == "UP"
        down = target[ok] == "DOWN"
        uprec = float(np.mean(pred[ok][up] == "UP")) if up.any() else np.nan
        dnrec = float(np.mean(pred[ok][down] == "DOWN")) if down.any() else np.nan
        bal = (uprec + dnrec) / 2 if np.isfinite(uprec) and np.isfinite(dnrec) else None
    else:
        bal = None
    return {"signals": n, "coverage_pct": round(n / len(target) * 100, 3) if len(target) else 0,
            "correct": hits, "accuracy_pct": round(hits / n * 100, 3) if n else None,
            "balanced_accuracy_pct": round(bal * 100, 3) if bal is not None else None,
            "wilson_95_pct": wilson(hits, n)}


def technical_row(history: pd.DataFrame, boundary: pd.Timestamp) -> dict:
    fast=analyze_engines(history)
    layers=analyze_multi_timeframe(history,now=boundary)
    combined=layers["combined"]; slow=layers["5m"]
    scores=fast["scores"]
    return {
        "mel_score":float(combined["ensemble_score"]),
        "mel_strength":float(combined["signal_strength"]),
        "mel_direction":combined["decision"] if combined["decision"] in ("UP","DOWN") and combined["signal_strength"]>=22 else "NO TRADE",
        "fast_score":float(fast["ensemble_score"]),
        "slow_score":float(slow["ensemble_score"]),
        "fast_direction":fast["decision"],
        "slow_direction":slow["decision"],
        "fast_strength":float(fast["signal_strength"]),
        "slow_strength":float(slow["signal_strength"]),
        "fast_trend":float(scores["Trend"]),
        "fast_momentum":float(scores["Momentum"]),
        "fast_volume":float(scores["Volume"]),
        "fast_support_resistance":float(scores["Support / resistance"]),
        "fast_reversal":float(scores["Reversal"]),
        "fast_pattern":float(scores["Pattern"]),
        "fast_sweep":float(scores["Liquidity sweep proxy"]),
        "fast_rsi":float(fast["rsi"]),
        "fast_roc5":float(fast["roc5_pct"]),
        "fast_relative_volume":float(fast["relative_volume"]),
        "fast_atr_pct":float(fast["atr_pct"]),
        "slow_rsi":float(slow["rsi"]),
        "slow_roc5":float(slow["roc5_pct"]),
        "slow_relative_volume":float(slow["relative_volume"]),
        "slow_atr_pct":float(slow["atr_pct"]),
    }


def build_aligned(v5_path: str, candles_path: str) -> pd.DataFrame:
    raw=pd.read_csv(v5_path)
    needed={"model","boundary_utc","market_outcome","probability_up"}
    if needed-set(raw): raise ValueError(f"V5 input missing {sorted(needed-set(raw))}")
    raw=raw[raw.model.isin(BASE)].copy()
    raw["boundary_utc"]=pd.to_datetime(raw.boundary_utc,utc=True)
    wide=raw.pivot(index="boundary_utc",columns="model",values="probability_up").reindex(columns=BASE).sort_index()
    if wide.isna().any().any(): raise ValueError("Base model predictions incomplete or misaligned.")
    labels=raw.drop_duplicates("boundary_utc").set_index("boundary_utc").market_outcome.reindex(wide.index).astype(str).str.upper()
    if not labels.isin(["UP","DOWN"]).all(): raise ValueError("Invalid market outcomes.")
    candles=pd.read_csv(candles_path)
    candles["timestamp"]=pd.to_numeric(candles.timestamp,errors="raise").astype("int64")
    candles=candles.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    ts=candles.timestamp.to_numpy(dtype="int64")
    rows=[]
    for i,boundary in enumerate(wide.index):
        ms=int(boundary.timestamp()*1000)
        left=np.searchsorted(ts,ms-300*CANDLE_MS,side="left")
        right=np.searchsorted(ts,ms,side="left")
        hist=candles.iloc[left:right]
        expected=np.arange(ms-300*CANDLE_MS,ms,CANDLE_MS,dtype="int64")
        if len(hist)!=300 or not np.array_equal(hist.timestamp.to_numpy(dtype="int64"),expected):
            raise ValueError(f"Missing contiguous closed 1m history at {boundary}.")
        feats=technical_row(hist,boundary)
        rows.append(feats)
        if (i+1)%500==0: print(f"Technical replay {i+1}/{len(wide)}",flush=True)
    tech=pd.DataFrame(rows,index=wide.index)
    out=wide.join(tech)
    out["market_outcome"]=labels
    return out


def fit_model(xtrain: pd.DataFrame,ytrain: np.ndarray):
    model=make_pipeline(StandardScaler(),LogisticRegression(C=0.5,max_iter=3000,solver="lbfgs",random_state=83))
    model.fit(xtrain.to_numpy(dtype=float),ytrain)
    return model


def prob_metrics(y: np.ndarray,p: np.ndarray) -> dict:
    pred=np.where(p>=0.5,"UP","DOWN")
    return {**metrics(y,pred),"brier":round(float(np.mean((p-y)**2)),6),
            "log_loss":round(float(-np.mean(y*np.log(np.clip(p,1e-7,1-1e-7))+
            (1-y)*np.log(np.clip(1-p,1e-7,1-1e-7)))),6)}


def threshold_from_validation(y: np.ndarray,p: np.ndarray,min_coverage: float) -> dict:
    margins=np.unique(np.abs(p-0.5))
    best=None
    for margin in margins:
        active=np.abs(p-0.5)>=margin
        n=int(active.sum())
        if n < max(30,int(len(y)*min_coverage)): continue
        acc=float(np.mean((p[active]>=.5)==(y[active]==1)))
        candidate=(acc,n,float(margin))
        if best is None or candidate[0]>best[0] or (candidate[0]==best[0] and candidate[1]>best[1]): best=candidate
    if best is None: return {"margin":0.0,"validation_accuracy_pct":None,"validation_coverage_pct":0.0}
    return {"margin":best[2],"validation_accuracy_pct":round(best[0]*100,3),
            "validation_coverage_pct":round(best[1]/len(y)*100,3)}


def selective_test(y: np.ndarray,p: np.ndarray,margin:float)->dict:
    active=np.abs(p-.5)>=margin
    return metrics(y,np.where(p>=.5,"UP","DOWN"),active)


def run(v5_path: str,candles_path: str,out_dir: str) -> dict:
    frame=build_aligned(v5_path,candles_path)
    n=len(frame); tr=int(n*.50); va=int(n*.75)
    if n-va<300: raise ValueError("Final test segment too small.")
    y=(frame.market_outcome.to_numpy()=="UP").astype(int)
    x=frame[BASE]
    tech=frame[TECH]
    ytr,yva,yt=y[:tr],y[tr:va],y[va:]
    xtr,xva,xt=x.iloc[:tr],x.iloc[tr:va],x.iloc[va:]
    ttr,tva,tt=tech.iloc[:tr],tech.iloc[tr:va],tech.iloc[va:]
    report={"experiment":"MAGI V8 four investigations","rows":n,
            "chronological_split":{"train":tr,"validation":va-tr,"untouched_test":n-va},
            "data_note":"Coinbase OHLCV proxy; not official BRTI or Polymarket settlement.",
            "technical_ablation":{},"balthasar_decomposition":{},
            "disagreement_analysis":{},"hybrid_testing":{}}
    # MELCHIOR component ablation: each component omitted from the fixed technical score.
    # This is a deterministic contribution diagnostic, not refitting to outcomes.
    groups={"Trend":["Trend"],"Momentum":["Momentum"],"Volume":["Volume"],
            "SupportResistance":["Support / resistance"],"Reversal":["Reversal"],
            "Pattern":["Pattern"],"LiquiditySweep":["Liquidity sweep proxy"]}
    weights={"Trend":.22,"Momentum":.22,"Volume":.16,"Support / resistance":.14,
             "Reversal":.10,"Pattern":.08,"Liquidity sweep proxy":.08}
    names={"Trend":"fast_trend","Momentum":"fast_momentum","Volume":"fast_volume",
           "Support / resistance":"fast_support_resistance","Reversal":"fast_reversal",
           "Pattern":"fast_pattern","Liquidity sweep proxy":"fast_sweep"}
    base_score=frame.mel_score.to_numpy()
    # Remove one fast component at a time and preserve slow-timeframe confirmation.
    for g,comp in groups.items():
        w=weights[comp[0]]
        fast_adj=(frame.fast_score.to_numpy()-frame[names[comp[0]]].to_numpy()*w)/(1-w)
        slow_score=frame.slow_score.to_numpy()
        fast_side=np.where(fast_adj>=18,"UP",np.where(fast_adj<=-18,"DOWN","NO TRADE"))
        slow_side=frame.slow_direction.to_numpy()
        combined_score=.4*fast_adj+.6*slow_score
        combined_strength=np.minimum(frame.fast_strength.to_numpy(),frame.slow_strength.to_numpy())
        confirmed=(fast_side==slow_side)&np.isin(fast_side,["UP","DOWN"])&(np.abs(combined_score)>=18)&(combined_strength>=22)
        pred=np.where(confirmed,fast_side,"NO TRADE")
        report["technical_ablation"][g]=metrics(yt,pred[va:]) | {
            "method":"remove one weighted fast technical component; preserve slow-timeframe confirmation",
            "component_weight":w
        }
    # Exact current MELCHIOR baseline, as replayed on same final test rows.
    mel_pred=frame.mel_direction.to_numpy()
    report["technical_ablation"]["MELCHIOR_current"]=metrics(yt,mel_pred[va:])
    # BALTHASAR decomposition: independent single-model, full stack, leave-one-out.
    for name in BASE:
        p=xt[name].to_numpy()
        report["balthasar_decomposition"][name]=prob_metrics(yt,p)
    full=fit_model(xtr,ytr); pfull=full.predict_proba(xt.to_numpy())[:,1]
    report["balthasar_decomposition"]["five_model_stack"]=prob_metrics(yt,pfull)
    for omit in BASE:
        keep=[z for z in BASE if z!=omit]
        mdl=fit_model(xtr[keep],ytr); p=mdl.predict_proba(xt[keep].to_numpy())[:,1]
        report["balthasar_decomposition"][f"leave_out_{omit}"]=prob_metrics(yt,p)
    # Disagreement: compare actual live-style abstention outputs on same test segment.
    bpred=np.where(pfull>=.5,"UP","DOWN")
    mel=mel_pred[va:]
    base_test=xt.to_numpy(dtype=float)
    dispersion=np.std(base_test,axis=1)
    direction_score=(pfull-.5)*200
    agreement=1-np.minimum(1,dispersion/.25)
    vote_agreement=np.mean((base_test>=.5)==(pfull[:,None]>=.5),axis=1)
    b_confidence=np.abs(direction_score)*(.45+.35*agreement+.20*vote_agreement)
    # Reproduce BALTHASAR's actual abstention policy, not a looser substitute.
    b_active=(np.abs(direction_score)>=8)&(b_confidence>=12)&(dispersion<.20)&(vote_agreement>=.60)
    mel_active=np.isin(mel,["UP","DOWN"])
    both=b_active & mel_active
    disagree=both & (bpred!=mel)
    agree=both & (bpred==mel)
    report["disagreement_analysis"]={
        "test_contracts":len(yt),"balthasar_active":int(b_active.sum()),
        "melchior_active":int(mel_active.sum()),"matched_active":int(both.sum()),
        "matched_agree":int(agree.sum()),"matched_disagree":int(disagree.sum()),
        "balthasar_on_matched":metrics(yt,bpred,both),
        "melchior_on_matched":metrics(yt,mel,both),
        "balthasar_when_disagree":metrics(yt,bpred,disagree),
        "melchior_when_disagree":metrics(yt,mel,disagree),
        "agreement_when_both_active":metrics(yt,bpred,agree),
        "note":"BALTHASAR active status reproduces the current V8 abstention rule; matched sets are identical."
    }
    # Hybrid: same five base predictions plus technical features. Train-only fit.
    hybrid=fit_model(pd.concat([xtr,ttr],axis=1),ytr)
    ph=hybrid.predict_proba(pd.concat([xt,tt],axis=1).to_numpy())[:,1]
    tech_model=fit_model(ttr,ytr); pt=tech_model.predict_proba(tt.to_numpy())[:,1]
    report["hybrid_testing"]={
        "balthasar_five_model_stack":prob_metrics(yt,pfull),
        "melchior_technical_only_stack":prob_metrics(yt,pt),
        "hybrid_five_models_plus_melchior":prob_metrics(yt,ph),
        "hybrid_vs_balthasar_accuracy_lift_pp":round(float(np.mean((ph>=.5)==yt)-np.mean((pfull>=.5)==yt))*100,3),
        "hybrid_vs_balthasar_brier_lift":round(float(np.mean((pfull-yt)**2)-np.mean((ph-yt)**2)),6),
        "confidence_thresholds_selected_on_validation":{}
    }
    for cov in [.05,.10,.20,.30,.50]:
        sel=threshold_from_validation(yva,fit_model(pd.concat([xtr,ttr],axis=1),ytr).predict_proba(pd.concat([xva,tva],axis=1).to_numpy())[:,1],cov)
        bsel=threshold_from_validation(yva,full.predict_proba(xva.to_numpy())[:,1],cov)
        report["hybrid_testing"]["confidence_thresholds_selected_on_validation"][str(cov)]={
            "hybrid_validation_selection":sel,
            "hybrid_final_test":selective_test(yt,ph,sel["margin"]),
            "balthasar_validation_selection":bsel,
            "balthasar_final_test":selective_test(yt,pfull,bsel["margin"])
        }
    # Persist every final-test prediction for independent audit.
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    pred=pd.DataFrame({"boundary_utc":frame.index[va:],"market_outcome":frame.market_outcome.iloc[va:].to_numpy(),
        "melchior_direction":mel,"balthasar_probability":pfull,"hybrid_probability":ph,
        "technical_only_probability":pt})
    pred.to_csv(out/"four_investigations_predictions.csv",index=False)
    frame.reset_index(names="boundary_utc").to_csv(out/"four_investigations_aligned_inputs.csv",index=False)
    (out/"four_investigations_report.json").write_text(json.dumps(report,indent=2))
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--v5",default="v5-results/v5_holdout_predictions.csv")
    p.add_argument("--candles",default="backtest-results/btc_usd_1m.csv")
    p.add_argument("--output-dir",default="v8-four-results")
    a=p.parse_args()
    print(json.dumps(run(a.v5,a.candles,a.output_dir),indent=2))


if __name__=="__main__": main()
