"""Scheduled collector for BTC BRTI-indexed UP/DOWN markets.
Stores observations only. It does NOT claim proxy candles are official settlement ticks.
"""
import json, os, time, urllib.parse, urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE="https://gateway.polymarket.us"
OUT=Path("data/background_observations.jsonl")
HEADERS={"User-Agent":"BTC-Prediction-Lab/1.5","Accept":"application/json"}

def get_json(url):
    req=urllib.request.Request(url,headers=HEADERS)
    with urllib.request.urlopen(req,timeout=25) as r:
        return json.loads(r.read().decode())

def rows(payload):
    if isinstance(payload,list): return payload
    if isinstance(payload,dict):
        for k in ("markets","data","results","items"):
            v=payload.get(k)
            if isinstance(v,list): return v
            if isinstance(v,dict):
                for kk in ("markets","items","results"):
                    if isinstance(v.get(kk),list): return v[kk]
    return []

def iso_ts(v):
    if not v: return None
    try: return int(datetime.fromisoformat(str(v).replace("Z","+00:00")).timestamp())
    except Exception: return None

def markets():
    found=[]
    for off in range(0,1600,200):
        q=urllib.parse.urlencode({"categories":"crypto","active":"true","closed":"false","archived":"false","limit":200,"offset":off})
        batch=rows(get_json(f"{BASE}/v1/markets?{q}"))
        found.extend(batch)
        if len(batch)<200: break
    out=[]
    for m in found:
        t=m.get("assetPriceTerms") or {}; a=t.get("asset") or {}
        if str(a.get("symbol","")).lower()=="btc" and "UP_DOWN" in str(t.get("marketType","")).upper() and str(t.get("indexSymbol","")).upper()=="BRTI":
            out.append(m)
    return out

def price_history(start,end):
    if start>=end: return []
    q=urllib.parse.urlencode({"assets":"crypto:btc","from":int(start),"to":int(end),"bucket":"ASSET_PRICE_BUCKET_1S"})
    p=get_json(f"{BASE}/v1/asset-prices/history?{q}")
    for s in (p.get("series",[]) if isinstance(p,dict) else []):
        if str((s.get("asset") or {}).get("symbol","")).lower()=="btc":
            out=[]
            for c in s.get("candles",[]) or []:
                try: out.append({"timestamp":int(c["timestamp"]),"close":float(c["close"]),"tick_count":int(c.get("tickCount",c.get("tick_count",0)) or 0)})
                except (KeyError,TypeError,ValueError): pass
            return out
    return []

def main():
    now=int(time.time()); now_iso=datetime.now(timezone.utc).isoformat()
    found=markets(); new=[]
    for m in found:
        t=m.get("assetPriceTerms") or {}
        start=iso_ts(t.get("windowStart")); end=iso_ts(t.get("windowEnd"))
        if start is None or end is None or not start<=now<end: continue
        opening=t.get("priceToBeat")
        if isinstance(opening,dict): opening=opening.get("value")
        try: opening=float(opening)
        except (TypeError,ValueError): opening=None
        candles=price_history(max(start,now-70),now)
        if not candles: continue
        latest=max(candles,key=lambda x:x["timestamp"])
        # Closing window only becomes available as it unfolds; >=55 points is a coverage check, not proof of official ticks.
        closing=[x for x in candles if end-60<=x["timestamp"]<min(now,end)]
        avg=sum(x["close"] for x in closing)/len(closing) if len(closing)>=55 else None
        delta=avg-opening if avg is not None and opening is not None else None
        new.append({
          "observed_utc":now_iso,"slug":m.get("slug"),"market_id":m.get("id"),
          "market":m.get("question") or m.get("title"),"horizon":t.get("horizon"),
          "window_start":t.get("windowStart"),"window_end":t.get("windowEnd"),
          "price_to_beat":opening,"latest_reference":latest["close"],
          "latest_age_seconds":now-latest["timestamp"],"closing_observation_count":len(closing),
          "closing_proxy_average":avg,"proxy_side":("UP" if delta>=0 else "DOWN") if delta is not None and now-latest["timestamp"]<=10 else None,
          "proxy_delta":delta,"official_outcome":"UNVERIFIED",
          "source":"Polymarket US public 1s history proxy; not verified official 60 BRTI observations"
        })
    OUT.parent.mkdir(exist_ok=True)
    existing=set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            try:
                x=json.loads(line); existing.add((x.get("slug"),x.get("window_end"),x.get("observed_utc","")[:16]))
            except Exception: pass
    added=0
    with OUT.open("a") as f:
        for x in new:
            k=(x.get("slug"),x.get("window_end"),x["observed_utc"][:16])
            if k not in existing:
                f.write(json.dumps(x,separators=(",",":"))+"\n"); existing.add(k); added+=1
    print(f"Active BRTI BTC UP/DOWN markets: {len(found)}; observations added: {added}")

if __name__=="__main__": main()
