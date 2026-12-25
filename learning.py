"""Evaluate recorded predictions against manually verified official outcomes.

This is transparent statistical evaluation, not autonomous model training.
Only one row per contract_id is counted. Do not label proxy-derived results official.
"""
import csv, math, sys
from collections import defaultdict
from pathlib import Path

PATH=Path("data/settled_outcomes.csv")
FIELDS=["contract_id","horizon","prediction","official_outcome","source_verified","confidence_band","notes"]

def wilson_lower(wins,n,z=1.96):
    if n==0: return 0.0
    p=wins/n; den=1+z*z/n
    center=p+z*z/(2*n)
    spread=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)
    return (center-spread)/den

def main():
    if not PATH.exists():
        PATH.parent.mkdir(exist_ok=True)
        with PATH.open("w",newline="") as f: csv.DictWriter(f,fieldnames=FIELDS).writeheader()
    by=defaultdict(list); seen=set(); skipped=0
    with PATH.open(newline="") as f:
        for r in csv.DictReader(f):
            cid=(r.get("contract_id") or "").strip()
            pred=(r.get("prediction") or "").upper()
            outcome=(r.get("official_outcome") or "").upper()
            if not cid or cid in seen: skipped+=1; continue
            if pred not in ("UP","DOWN") or outcome not in ("UP","DOWN") or (r.get("source_verified") or "").lower() not in ("yes","true","1"):
                skipped+=1; continue
            seen.add(cid); by[r.get("horizon") or "unknown"].append(pred==outcome)
    print("Verified outcome performance (one row per contract)")
    if not by: print("No verified outcomes yet. Add rows to data/settled_outcomes.csv after checking the official market result.")
    for h,vals in sorted(by.items()):
        n=len(vals); wins=sum(vals)
        print(f"{h}: {wins}/{n} correct ({wins/n:.1%}); 95% Wilson lower bound {wilson_lower(wins,n):.1%}")
    print(f"Rows skipped/duplicate/unverified: {skipped}")
    print("This report evaluates past predictions; it does not produce a calibrated live probability.")

if __name__=="__main__": main()
