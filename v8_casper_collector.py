"""Free-source CASPER collector: exchange spot, Hyperliquid derivatives, RSS."""
from __future__ import annotations
import argparse, email.utils, json, time, xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
import requests
from exchange_feeds import fetch_prices
from v8_casper_archive import append_snapshot, load_archive

TIMEOUT=10
HEADERS={"User-Agent":"MAGI-CASPER-Research/1.0"}
RSS_FEEDS={
 "coindesk":"https://www.coindesk.com/arc/outboundfeeds/rss/?outputType=xml",
 "cointelegraph":"https://cointelegraph.com/rss",
 "bitcoinmagazine":"https://bitcoinmagazine.com/feed",
 "decrypt":"https://decrypt.co/feed",
 "google_news_btc":"https://news.google.com/rss/search?q="+quote("Bitcoin OR BTC when:2d")+"&hl=en-US&gl=US&ceid=US:en",
}
POSITIVE={"approval","adoption","inflow","inflows","surge","record","rally","breakout","bullish","launch","upgrade","buy","bought","partnership","integration"}
NEGATIVE={"hack","hacked","exploit","lawsuit","ban","banned","outflow","outflows","liquidation","liquidations","crash","selloff","bearish","fraud","breach","collapse","bankruptcy","halt","probe","default"}

def _headline_score(items, now=None, hours=6):
 now=time.time() if now is None else float(now); scores=[]
 for item in items:
  if now-float(item["published_at"])>hours*3600: continue
  words=set("".join(ch.lower() if ch.isalnum() else " " for ch in item["title"]).split())
  pos,neg=len(words&POSITIVE),len(words&NEGATIVE)
  if pos+neg: scores.append((pos-neg)/(pos+neg))
 return round(sum(scores)/len(scores),4) if scores else None

def _parse_date(value):
 try:
  dt=email.utils.parsedate_to_datetime(value)
 except (TypeError,ValueError):
  dt=datetime.fromisoformat(value.replace("Z","+00:00"))
 if dt.tzinfo is None: dt=dt.replace(tzinfo=timezone.utc)
 return dt.timestamp()

def fetch_news(now=None, hours=48):
 now=time.time() if now is None else float(now); items=[]; errors={}
 for source,url in RSS_FEEDS.items():
  try:
   response=requests.get(url,headers=HEADERS,timeout=TIMEOUT); response.raise_for_status()
   root=ET.fromstring(response.content)
   nodes=root.findall(".//item")+root.findall(".//{*}item")+root.findall(".//{*}entry")
   for node in nodes:
    title=(node.findtext("title") or "").strip()
    link=(node.findtext("link") or "").strip()
    if not link:
     link_node=node.find("link") or node.find("{*}link")
     if link_node is not None: link=(link_node.attrib.get("href") or "").strip()
    published=(node.findtext("pubDate") or node.findtext("{*}published") or
               node.findtext("{*}updated") or node.findtext("published") or "")
    if not title or not link or not published: continue
    ts=_parse_date(published)
    if ts<=now and now-ts<=hours*3600:
     items.append({"source":source,"title":title[:500],"url":link[:2000],"published_at":ts})
  except Exception as exc: errors[source]=str(exc)[:300]
 unique={}
 for item in items: unique.setdefault(item["url"],item)
 return sorted(unique.values(),key=lambda x:x["published_at"]),errors

def fetch_derivatives(now=None):
 observed=time.time() if now is None else float(now)
 result={"funding_rate_bps":None,"funding_observed_at":None,
         "open_interest_usd":None,"open_interest_observed_at":None,
         "derivatives_metadata":{"provider":"Hyperliquid public info API","symbol":"BTC perpetual","errors":{}}}
 try:
  response=requests.post("https://api.hyperliquid.xyz/info",json={"type":"metaAndAssetCtxs"},
                         headers={**HEADERS,"Content-Type":"application/json"},timeout=TIMEOUT)
  response.raise_for_status(); payload=response.json()
  meta,contexts=payload[0],payload[1]
  index=next(i for i,asset in enumerate(meta["universe"]) if asset["name"]=="BTC")
  ctx=contexts[index]
  result["funding_rate_bps"]=float(ctx["funding"])*10_000
  result["funding_observed_at"]=observed
  oi=float(ctx["openInterest"]); mark=float(ctx["markPx"])
  if oi>0 and mark>0:
   result["open_interest_usd"]=oi*mark
   result["open_interest_observed_at"]=observed
 except Exception as exc:
  result["derivatives_metadata"]["errors"]["hyperliquid"]=str(exc)[:300]
 return result

def collect_snapshot(path: str|Path, now=None):
 captured=time.time() if now is None else float(now)
 spot=fetch_prices(); news,news_errors=fetch_news(now=captured)
 derivatives=fetch_derivatives(now=captured)
 history=load_archive(path) if Path(path).exists() else []
 prior_record=next((r for r in reversed(history)
                    if r.get("open_interest_usd") is not None),None)
 prior_oi=prior_record.get("open_interest_usd") if prior_record else None
 oi_change=None; oi_window=None
 if prior_oi and derivatives["open_interest_usd"] and prior_record:
  oi_window=captured-float(prior_record["captured_at"])
  if oi_window>0:
   oi_change=(derivatives["open_interest_usd"]/float(prior_oi)-1)*100
  else:
   oi_window=None
 snapshot={
  "captured_at":captured,
  "prices":{venue:{"price":item["price"],"observed_at":item.get("received_at",captured)}
            for venue,item in spot["prices"].items()},
  "funding_rate_bps":derivatives["funding_rate_bps"],
  "funding_observed_at":derivatives["funding_observed_at"],
  "open_interest_usd":derivatives["open_interest_usd"],
  "open_interest_change_pct":oi_change,
  "open_interest_change_window_seconds":oi_window,
  "open_interest_observed_at":derivatives["open_interest_observed_at"],
  "news_items":news,"news_sentiment":_headline_score(news,now=captured),
  "news_metadata":{"providers":list(RSS_FEEDS),"errors":news_errors,
   "score_method":"unweighted positive/negative keyword count, recent 6h only; research-only",
   "archive_window_hours":48,"headline_count":len(news)},
  "macro_event_risk":None,
  "source_metadata":{"spot_provider":"public exchange spot tickers","spot_errors":spot.get("errors",{}),
   "settlement_index":"not CF Benchmarks BRTI",**derivatives["derivatives_metadata"]},
 }
 return append_snapshot(path,snapshot)

def main():
 p=argparse.ArgumentParser(); p.add_argument("--output",default="data/casper_external_archive.jsonl")
 a=p.parse_args(); record=collect_snapshot(a.output)
 print(json.dumps({"captured_at":record["captured_at"],"spot_venues":sorted(record["prices"]),
  "funding_available":record["funding_rate_bps"] is not None,
  "open_interest_usd":record.get("open_interest_usd"),
  "open_interest_change_pct":record["open_interest_change_pct"],
  "news_headlines":len(record.get("news_items",[])),
  "news_score_available":record["news_sentiment"] is not None,
  "sources":record["source_metadata"]},indent=2))
if __name__=="__main__": main()
