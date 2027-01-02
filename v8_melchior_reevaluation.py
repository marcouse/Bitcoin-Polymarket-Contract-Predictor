"""MELCHIOR diagnostic reevaluation across horizons and setup families.

Uses only the 300 completed 1m candles before each contract boundary. It
separates fast, closed-5m and existing multi-timeframe reads, reports component
scores and tags continuation/reversal/breakout/sweep contexts. No tuning occurs.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from analysis_engines import analyze_engines, resample_ohlcv_5m, combine_timeframe_results
from v8_computers import melchior_technical

CANDLE_MS=60_000
HORIZONS=(1,3,5,10,15)
COMPONENTS=("Trend","Momentum","Volume","Support / resistance","Reversal","Pattern","Liquidity sweep proxy")


def _stats(frame):
    active=frame[frame.signal.isin(["UP","DOWN"])]
    n=len(active); hits=int((active.signal==active.outcome).sum())
    recalls=[]
    for side in ("UP","DOWN"):
        group=active[active.outcome==side]
        if len(group): recalls.append(float((group.signal==side).mean()))
    if n:
        p=hits/n; z=1.96; den=1+z*z/n
        center=(p+z*z/(2*n))/den
        half=z*np.sqrt((p*(1-p)+z*z/(4*n))/n)/den
        wilson=[round(max(0,center-half)*100,2),round(min(1,center+half)*100,2)]
    else: wilson=None
    return {"observations":int(len(frame)),"signals":n,
            "coverage_pct":round(100*n/len(frame),3) if len(frame) else 0,
            "accuracy_pct":round(100*hits/n,3) if n else None,
            "accuracy_wilson_95_pct":wilson,
            "balanced_accuracy_pct":round(100*float(np.mean(recalls)),3) if len(recalls)==2 else None,
            "correct":hits,"abstentions":int(len(frame)-n)}



def _paired_lift(frame, candidate, baseline="MELCHIOR_CURRENT_WRAPPER",
                 reps=500, block=12, seed=917):
    pivot=frame.pivot(index="boundary_utc",columns="engine",values="signal").sort_index()
    labels=frame.drop_duplicates("boundary_utc").set_index("boundary_utc").outcome.reindex(pivot.index)
    if candidate not in pivot or baseline not in pivot:
        return {"matched_signals":0,"lift_pp":None,"ci_95_pp":None}
    base=pivot[baseline].to_numpy(); cand=pivot[candidate].to_numpy()
    y=labels.to_numpy()
    mask=np.isin(base,["UP","DOWN"]) & np.isin(cand,["UP","DOWN"])
    n=int(mask.sum())
    if n < max(36,block*3):
        return {"matched_signals":n,"lift_pp":None,"ci_95_pp":None,
                "note":"Insufficient matched active signals for block bootstrap."}
    diff=(cand==y).astype(float)-(base==y).astype(float)
    observed=float(np.mean(diff[mask])*100)
    rng=np.random.default_rng(seed); total=len(diff); blocks=int(np.ceil(total/block))
    starts=np.arange(max(1,total-block+1)); samples=[]
    for _ in range(reps):
        idx=np.concatenate([np.arange(st,st+block) for st in rng.choice(starts,blocks)])[:total]
        selected=mask[idx]
        if selected.any(): samples.append(float(np.mean(diff[idx][selected])*100))
    ci=[round(float(np.quantile(samples,.025)),3),round(float(np.quantile(samples,.975)),3)] if samples else None
    return {"matched_signals":n,"lift_pp":round(observed,3),"ci_95_pp":ci,
            "bootstrap_reps":reps,"block_length_contracts":block,
            "note":"Paired block bootstrap over chronological boundaries; overlapping forward horizons remain dependent."}


def _signal(score, threshold=18):
    return "UP" if score>=threshold else "DOWN" if score<=-threshold else "NO TRADE"


def _setup_tags(fast):
    scores=fast["scores"]
    # Recompute only from the same point-in-time window; tags are descriptive strata.
    trend=scores["Trend"]; momentum=scores["Momentum"]; reversal=scores["Reversal"]
    tags=[]
    if abs(trend)>=18 and np.sign(trend)==np.sign(momentum) and abs(momentum)>=18:
        tags.append("TREND_CONTINUATION")
    if abs(reversal)>=35 and abs(trend)>=18 and np.sign(reversal)!=np.sign(trend):
        tags.append("REVERSAL_AGAINST_TREND")
    if abs(scores["Support / resistance"])>=45:
        tags.append("RANGE_BREAKOUT_OR_EDGE")
    if abs(scores["Liquidity sweep proxy"])>=50:
        tags.append("LIQUIDITY_SWEEP_RECLAIM")
    if not tags: tags.append("MIXED_OR_UNCLEAR")
    return tags


def run(candles_path,predictions_path,output_dir):
    candles=pd.read_csv(candles_path)
    required={"timestamp","open","high","low","close","volume"}
    if required-set(candles): raise ValueError(f"Missing candle fields: {sorted(required-set(candles))}")
    candles["timestamp"]=pd.to_numeric(candles.timestamp,errors="raise").astype("int64")
    candles=candles.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    pred=pd.read_csv(predictions_path)
    if not {"boundary_utc","outcome"}.issubset(pred): raise ValueError("Predictions need boundary_utc/outcome.")
    pred["boundary_utc"]=pd.to_datetime(pred.boundary_utc,utc=True,errors="coerce")
    pred["outcome"]=pred.outcome.astype(str).str.upper()
    pred=pred.dropna(subset=["boundary_utc"])
    pred=pred[pred.outcome.isin(["UP","DOWN"])].sort_values("boundary_utc")
    ts=candles.timestamp.to_numpy(dtype="int64")
    rows=[]; skipped=0
    for item in pred.itertuples(index=False):
        boundary=int(item.boundary_utc.timestamp()*1000)
        end=int(np.searchsorted(ts,boundary,side="left"))
        hist=candles.iloc[max(0,end-300):end].copy()
        expected=np.arange(boundary-300*CANDLE_MS,boundary,CANDLE_MS,dtype="int64")
        if len(hist)!=300 or not np.array_equal(hist.timestamp.to_numpy(dtype="int64"),expected):
            skipped+=1; continue
        try:
            fast=analyze_engines(hist)
            slow_bars=resample_ohlcv_5m(hist,now=item.boundary_utc)
            slow=analyze_engines(slow_bars)
            multi=combine_timeframe_results(fast,slow)
            baseline=melchior_technical(hist,now=item.boundary_utc)
        except (ValueError,KeyError,IndexError,FloatingPointError):
            skipped+=1; continue
        close=float(hist.close.iloc[-1])
        tags=_setup_tags(fast)
        signals={"MELCHIOR_MULTI":multi["decision"],
                 "MELCHIOR_FAST_1M":fast["decision"],
                 "MELCHIOR_SLOW_5M":slow["decision"],
                 "MELCHIOR_CURRENT_WRAPPER":baseline.direction}
        for component in COMPONENTS:
            signals["COMPONENT_"+component.upper().replace(" ","_").replace("/","_")]=_signal(float(fast["scores"][component]))
        for horizon in HORIZONS:
            future_index=end+horizon-1
            if future_index>=len(candles): continue
            future=float(candles.close.iloc[future_index])
            ret=(future/close-1)*100
            outcome="UP" if ret>0 else "DOWN" if ret<0 else "FLAT"
            if outcome=="FLAT": continue
            for engine,signal in signals.items():
                rows.append({"boundary_utc":item.boundary_utc.isoformat(),"horizon_minutes":horizon,
                             "engine":engine,"signal":signal,"outcome":outcome,
                             "forward_return_pct":ret,"setup_tags":"|".join(tags),
                             "volatility_regime":fast["volatility_regime"],
                             "rsi":fast["rsi"],"atr_pct":fast["atr_pct"],
                             "trend_score":fast["scores"]["Trend"],
                             "momentum_score":fast["scores"]["Momentum"],
                             "reversal_score":fast["scores"]["Reversal"]})
    if not rows: raise ValueError("No eligible forward-horizon observations.")
    frame=pd.DataFrame(rows)
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    frame.to_csv(out/"melchior_horizon_predictions.csv",index=False)
    scorecards=[]
    for (h,e),g in frame.groupby(["horizon_minutes","engine"]):
        scorecards.append({"horizon_minutes":int(h),"engine":e,**_stats(g)})
    score=pd.DataFrame(scorecards)
    score.to_csv(out/"melchior_horizon_scorecards.csv",index=False)
    paired={}
    for horizon in HORIZONS:
        subset=frame[frame.horizon_minutes==horizon]
        paired[str(horizon)]={
            engine:_paired_lift(subset,engine)
            for engine in ("MELCHIOR_FAST_1M","MELCHIOR_SLOW_5M")
        }
    setup=[]
    for (h,e,tag),g in frame.assign(tag=frame.setup_tags.str.split("|")).explode("tag").groupby(["horizon_minutes","engine","tag"]):
        setup.append({"horizon_minutes":int(h),"engine":e,"setup":tag,**_stats(g)})
    pd.DataFrame(setup).to_csv(out/"melchior_setup_scorecards.csv",index=False)
    report={"title":"MELCHIOR horizon and setup-family reevaluation",
            "status":"diagnostic research; no changes to live MELCHIOR",
            "source":"Coinbase BTC-USD 1m OHLCV proxy; labels are future close direction",
            "boundary_control":"Exactly 300 contiguous, completed 1m candles strictly before each boundary.",
            "horizons_minutes":list(HORIZONS),"evaluated_boundaries":int(frame.boundary_utc.nunique()),
            "skipped_boundaries":int(skipped),"rows":len(frame),
            "important":"Forward-horizon direction is not identical to Polymarket settlement; flat outcomes are excluded. Overlapping observations are dependent.",
            "paired_comparisons_vs_current_wrapper":paired,
            "promotion":"No component or timeframe promotion based on a single aggregate accuracy. Require chronological replication, useful coverage, balanced accuracy, uncertainty intervals and no leakage.",
            "scorecards":scorecards}
    (out/"melchior_horizon_report.json").write_text(json.dumps(report,indent=2))
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--candles",default="backtest-results/btc_usd_1m.csv")
    p.add_argument("--predictions",default="backtest-results/predictions.csv")
    p.add_argument("--output-dir",default="melchior-reevaluation")
    a=p.parse_args(); print(json.dumps(run(a.candles,a.predictions,a.output_dir),indent=2))
if __name__=="__main__": main()
