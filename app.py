import streamlit as st
import os
import ccxt, requests, pandas as pd, numpy as np
import plotly.graph_objects as go
from streamlit_autorefresh import st_autorefresh
from datetime import datetime, timezone
from analysis_engines import analyze_multi_timeframe, resample_ohlcv_5m
from market_context import analyze_market_context

st.set_page_config(page_title="BTC Prediction Lab", page_icon="₿", layout="wide", initial_sidebar_state="collapsed")

light_mode = st.sidebar.toggle("Light mode", value=True, key="light_mode")
theme_css = ("""
.stApp { background:linear-gradient(180deg,#f7f3ea,#f1ece2); color:#302d27; }
h1,h2,h3 { color:#302d27 !important; } p,label,.stMarkdown { color:#403a31; }
[data-testid="stMetric"] { background:#fffdf8; border:1px solid #d8cfbf; border-radius:16px; padding:16px; }
[data-testid="stMetricLabel"],small,.stCaption,[data-testid="stCaptionContainer"] { color:#746a59 !important; }
[data-testid="stMetricValue"] { color:#302d27 !important; }
.stButton>button { background:#315f9b; color:white; border:1px solid #274d7e; border-radius:10px; }
.stSelectbox [data-baseweb="select"]>div,.stTextInput input { background:#fffdf8; border-color:#d8cfbf; }
[data-testid="stExpander"] { background:#fffdf8; border:1px solid #d8cfbf; border-radius:12px; }
[data-testid="stDataFrame"] { border:1px solid #d8cfbf; border-radius:12px; }
.hero { padding:24px 26px; border-radius:20px; background:linear-gradient(115deg,#e9e1d2,#fffdf8); border:1px solid #d8cfbf; margin-bottom:18px; }
.hero-kicker { color:#315f9b; text-transform:uppercase; letter-spacing:.12em; font-size:.72rem; font-weight:700; }
.hero-title { color:#302d27; font-family:'Space Grotesk',sans-serif; font-size:2rem; font-weight:700; }
.hero-sub,.section-note { color:#746a59; } hr { border-color:#d8cfbf !important; }
"""
if light_mode else """
.stApp { background:linear-gradient(180deg,#0b1020,#0d1424); color:#edf3ff; }
h1,h2,h3 { color:#f3f6ff !important; } p,label,.stMarkdown { color:#d8e1f1; }
[data-testid="stMetric"] { background:#131b2e; border:1px solid rgba(148,163,184,.16); border-radius:16px; padding:16px; }
[data-testid="stMetricLabel"],small,.stCaption,[data-testid="stCaptionContainer"] { color:#9aa9c0 !important; }
[data-testid="stMetricValue"] { color:#f4f7ff !important; }
.stButton>button { background:#5478e8; color:white; border:1px solid #6c8df2; border-radius:10px; }
.stSelectbox [data-baseweb="select"]>div,.stTextInput input { background:#151f33; border-color:rgba(148,163,184,.16); }
[data-testid="stExpander"] { background:#121c2e; border:1px solid rgba(148,163,184,.16); border-radius:12px; }
[data-testid="stDataFrame"] { border:1px solid rgba(148,163,184,.16); border-radius:12px; }
.hero { padding:24px 26px; border-radius:20px; background:linear-gradient(115deg,#22355b,#13243a); border:1px solid rgba(124,156,255,.22); margin-bottom:18px; }
.hero-kicker { color:#9eb5ff; text-transform:uppercase; letter-spacing:.12em; font-size:.72rem; font-weight:700; }
.hero-title { color:#f6f8ff; font-family:'Space Grotesk',sans-serif; font-size:2rem; font-weight:700; }
.hero-sub,.section-note { color:#b9c7dc; } hr { border-color:rgba(148,163,184,.16) !important; }
""")
chart_bg = "#fffdf8" if light_mode else "rgba(0,0,0,0)"
plot_bg = "#ffffff" if light_mode else "rgba(13,20,36,.55)"
chart_text = "#302d27" if light_mode else "#d8e1f1"
grid_color = "rgba(116,106,89,.18)" if light_mode else "rgba(148,163,184,.12)"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
THEME_CSS_PLACEHOLDER
.block-container { max-width:1180px; padding-top:1.8rem; padding-bottom:4rem; }
h1 { font-size:2.25rem !important; font-weight:700 !important; }
h2 { font-size:1.5rem !important; margin-top:1.2rem !important; }
h3 { font-size:1.12rem !important; }
[data-testid="stMetric"] { min-height:105px; }
.section-note { font-size:.88rem; margin-top:-5px; margin-bottom:14px; }
@media(max-width:700px){ .block-container{padding-left:1rem;padding-right:1rem;padding-top:1rem;} .hero{padding:19px;border-radius:16px;} .hero-title{font-size:1.6rem;} h1{font-size:1.8rem !important;} [data-testid="stMetric"]{padding:12px;min-height:96px;} }
</style>
<div class="hero">
  <div class="hero-kicker">Market intelligence · Read-only</div>
  <div class="hero-title">₿ BTC Prediction Lab</div>
  <div class="hero-sub">Multi-engine technical analysis and Polymarket US BRTI reference monitoring — in one workspace.</div>
</div>
""".replace("THEME_CSS_PLACEHOLDER", theme_css), unsafe_allow_html=True)
st.caption("v2.0 • Multi-engine analysis, evidence-gated settlement monitoring and historical review.")
st.info("The Polymarket US reference-price feed is displayed separately from exchange technical indicators. Exchange data are supporting signals only; the contract settles using its specified BRTI rules.")

BASE = "https://gateway.polymarket.us"
HEADERS = {"User-Agent": "BTC-Prediction-Lab/0.9", "Accept": "application/json"}

def api_get(path, params=None):
    r = requests.get(BASE + path, params=params, headers=HEADERS, timeout=20)
    r.raise_for_status()
    return r.json()

def unpack_market_rows(payload):
    """Accept documented list response and common wrapped response shapes."""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("markets", "data", "results", "items"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
            if isinstance(value, dict):
                for nested in ("markets", "items", "results"):
                    if isinstance(value.get(nested), list):
                        return value[nested]
    return []

def get_markets():
    # Page through the public crypto inventory. The API may return a full page
    # of hand-listed futures before the short-horizon typed asset-price markets.
    rows=[]; raw_pages=[]; page_size=200
    for offset in range(0, 1200, page_size):
        payload = api_get("/v1/markets", {
            "categories": "crypto", "active": "true", "closed": "false",
            "archived": "false", "limit": page_size, "offset": offset
        })
        batch=unpack_market_rows(payload)
        raw_pages.append(payload)
        rows.extend(batch)
        if len(batch) < page_size:
            break
    btc_typed=[]
    for m in rows:
        terms=m.get("assetPriceTerms") or {}
        asset=terms.get("asset") or {}
        symbol=str(asset.get("symbol", "")).lower()
        index=str(terms.get("indexSymbol", "")).upper()
        mtype=str(terms.get("marketType", "")).upper()
        if symbol == "btc" and "UP_DOWN" in mtype:
            item=dict(m)
            item["_matchedIndexSymbol"]=index
            btc_typed.append(item)
    # Keep BRTI BTC UP/DOWN contracts as the only selectable contracts.
    # Horizon is displayed and checked separately; never silently pick a 15m/1h.
    brti=[m for m in btc_typed if m.get("_matchedIndexSymbol") == "BRTI"]
    return brti, btc_typed, rows, raw_pages

@st.cache_data(ttl=10, show_spinner=False)
def cached_markets():
    return get_markets()

@st.cache_data(ttl=8, show_spinner=False)
def get_bbo(slug):
    return api_get(f"/v1/markets/{slug}/bbo")

@st.cache_data(ttl=8, show_spinner=False)
def get_book(slug):
    return api_get(f"/v1/markets/{slug}/book")

@st.cache_data(ttl=3, show_spinner=False)
def get_reference_history(start_ts, end_ts):
    """Public Polymarket US reference-asset BTC OHLC series at 1-second buckets."""
    r = requests.get(
        BASE + "/v1/asset-prices/history",
        params={
            "assets": "crypto:btc",
            "from": str(int(start_ts)),
            "to": str(int(end_ts)),
            "bucket": "ASSET_PRICE_BUCKET_1S",
        },
        headers=HEADERS, timeout=15,
    )
    r.raise_for_status()
    payload = r.json()
    series = payload.get("series", []) if isinstance(payload, dict) else []
    for item in series:
        asset = item.get("asset") or {}
        if str(asset.get("symbol", "")).lower() == "btc":
            candles = item.get("candles", []) or []
            rows = []
            for candle in candles:
                try:
                    rows.append({
                        "timestamp": int(candle["timestamp"]),
                        "close": float(candle["close"]),
                        "tick_count": int(candle.get("tickCount", candle.get("tick_count", 0)) or 0),
                    })
                except (KeyError, TypeError, ValueError):
                    continue
            return rows, item
    return [], {}

@st.cache_data(ttl=10)
def load_crypto():
    """Fetch exchange OHLCV only; intentionally omit all order-book/BBO data."""
    errors=[]
    for eid,sym in [("coinbase","BTC/USD"),("kraken","BTC/USD"),("binance","BTC/USDT")]:
        try:
            ex=getattr(ccxt,eid)({"enableRateLimit":True,"timeout":12000})
            candles=ex.fetch_ohlcv(sym,timeframe="1m",limit=300)
            df=pd.DataFrame(candles,columns=["timestamp","open","high","low","close","volume"])
            if len(df)<280: raise RuntimeError("Insufficient 1-minute history for a confirmed 5-minute layer")
            if len(resample_ohlcv_5m(df)) < 55: raise RuntimeError("Insufficient complete 5-minute candles")
            latest_age = datetime.now(timezone.utc).timestamp() - float(df["timestamp"].iloc[-1]) / 1000
            if latest_age < -30 or latest_age > 180:
                raise RuntimeError(f"Latest exchange candle is stale or future-dated ({latest_age:.0f}s age)")
            return df,eid,sym
        except Exception as e: errors.append(f"{eid}: {str(e)[:120]}")
    raise RuntimeError("All exchange sources failed: "+" | ".join(errors))

def score(df):
    """Transparent technical heuristic; deliberately not a probability."""
    c=df.close; e9=c.ewm(span=9,adjust=False).mean(); e21=c.ewm(span=21,adjust=False).mean(); e50=c.ewm(span=50,adjust=False).mean()
    d=c.diff(); g=d.clip(lower=0).ewm(alpha=1/14,adjust=False).mean(); l=(-d.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
    rsi=100-100/(1+g/l.replace(0,np.nan))
    rsi=rsi.mask((l==0)&(g>0),100.0).fillna(50.0)
    macd=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean(); ms=macd.ewm(span=9,adjust=False).mean()
    tr=pd.concat([df.high-df.low,(df.high-df.close.shift()).abs(),(df.low-df.close.shift()).abs()],axis=1).max(axis=1)
    atr=tr.ewm(alpha=1/14,adjust=False).mean()
    va=df.volume.rolling(30).mean().iloc[-1]; vr=float(df.volume.iloc[-1]/va) if va and va>0 else 1.0
    trend=.5*float(np.sign(e9.iloc[-1]-e21.iloc[-1]))+.5*float(np.sign(e21.iloc[-1]-e50.iloc[-1]))
    momentum=float(np.clip((rsi.iloc[-1]-50)/15,-1,1))
    macd_signal=float(np.clip((macd-ms).iloc[-1]/max(float(atr.iloc[-1]),1e-9)*8,-1,1))
    vwap=(df.close*df.volume).tail(30).sum()/max(df.volume.tail(30).sum(),1e-9)
    vwap_signal=float(np.sign(c.iloc[-1]-vwap))
    candle_signal=float(np.sign(df.close.iloc[-1]-df.open.iloc[-1])*np.clip((vr-1)/2,0,1))
    hi=float(df.high.iloc[-21:-1].max()); lo=float(df.low.iloc[-21:-1].min())
    span=hi-lo
    pos=(float(c.iloc[-1])-lo)/span if span>1e-12 else .5
    structure=(.7 if pos>.75 else -.7 if pos<.25 else float((pos-.5)*1.2)) if span>1e-12 else 0.0
    tech=100*(.27*trend+.22*momentum+.18*macd_signal+.13*vwap_signal+.08*candle_signal+.12*structure)
    scalp=float(np.clip(.55*tech+.45*100*candle_signal,-100,100))
    return {"price":float(c.iloc[-1]),"rsi":float(rsi.iloc[-1]),"volume":vr,"atr":float(atr.iloc[-1]),
            "atr_pct":float(atr.iloc[-1]/c.iloc[-1]*100),"momentum_5m":float((c.iloc[-1]/c.iloc[-6]-1)*100),
            "scalp":scalp,"settle":float(np.clip(tech,-100,100)),"ema9":float(e9.iloc[-1]),
            "ema21":float(e21.iloc[-1]),"ema50":float(e50.iloc[-1]),"high":hi,"low":lo,
            "macd_hist":float((macd-ms).iloc[-1]),"vwap":float(vwap)}

def amount(v):
    if isinstance(v,dict): return v.get("value")
    return v

def fmt_time(v):
    if not v: return "Not supplied"
    try:
        parsed = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return parsed.strftime("%Y-%m-%d %H:%M:%S") + " · timezone unspecified"
        return parsed.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    except Exception:
        return str(v)


# Journal storage: configure DATABASE_URL in Streamlit Secrets for durable
# PostgreSQL storage. Without it, local SQLite is used and clearly labeled.
import json
from journal_store import JournalStore, closing_window_stats

def configured_database_url():
    try:
        return st.secrets.get("DATABASE_URL") or os.getenv("DATABASE_URL")
    except Exception:
        return os.getenv("DATABASE_URL")

DB_PATH = os.path.join(os.path.dirname(__file__), "prediction_journal.sqlite")
journal_store = JournalStore(database_url=configured_database_url(), sqlite_path=DB_PATH)

def journal_rows():
    return journal_store.rows()

def save_prediction(record):
    return journal_store.save(record)

def save_automatic_prediction(record):
    return journal_store.save_automatic(record)

def save_official_outcome(row_id, outcome):
    return journal_store.save_official_outcome(row_id, outcome)

def wilson_lower_bound(successes, total, z=1.96):
    """95% Wilson lower confidence bound for a binomial hit rate."""
    if total <= 0:
        return 0.0
    p = successes / total
    z2 = z * z
    denom = 1 + z2 / total
    center = p + z2 / (2 * total)
    margin = z * ((p * (1 - p) / total + z2 / (4 * total * total)) ** 0.5)
    return max(0.0, (center - margin) / denom)

def calibration_for_horizon(jdf, horizon):
    """Use one latest recorded provisional closing-window assessment per contract.
    Repeated snapshots of the same contract are collapsed to avoid inflating n.
    """
    if jdf.empty:
        return 0, 0, 0.0
    d = jdf.copy()
    required = {"slug", "horizon", "window_end", "created_utc", "reference_side", "reference_status", "official_outcome"}
    if not required.issubset(d.columns):
        return 0, 0, 0.0
    d = d[(d["horizon"].astype(str).str.lower() == str(horizon).lower()) &
          (d["reference_status"] == "provisional_proxy_average") &
          (d["reference_side"].isin(["UP", "DOWN"])) &
          (d["official_outcome"].isin(["UP", "DOWN"]))].copy()
    if d.empty:
        return 0, 0, 0.0
    d["contract_key"] = d["slug"].astype(str) + "|" + d["window_end"].astype(str)
    d = d.sort_values("created_utc").drop_duplicates("contract_key", keep="last")
    n = len(d)
    hits = int((d["reference_side"] == d["official_outcome"]).sum())
    return hits, n, wilson_lower_bound(hits, n)

try:
    df,ex,sym=load_crypto(); s=score(df)
    timeframe_analysis = analyze_multi_timeframe(df)
    fast_analysis = timeframe_analysis["1m"]
    slow_analysis = timeframe_analysis["5m"]
    engine_analysis = timeframe_analysis["combined"]
    market_context = analyze_market_context(df)
    st.subheader("Multi-timeframe market analysis")
    with st.expander("V3 market regime & momentum context", expanded=True):
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Market regime", market_context["regime"])
        mc2.metric("Volatility regime", market_context["volatility_regime"])
        mc3.metric("Confirmation mode", market_context["confirmation_mode"])
        mc4, mc5, mc6 = st.columns(3)
        mc4.metric("Momentum state", market_context["momentum_state"])
        mc5.metric("1-candle velocity", f'{market_context["roc_1_candle_bps"]:+.2f} bps')
        mc6.metric("Momentum acceleration", f'{market_context["momentum_acceleration_bps"]:+.2f} bps')
        st.caption(
            f'Trend alignment: {market_context["trend_alignment"]} · '
            f'EMA21 slope over 5 candles: {market_context["ema21_slope_pct_5"]:+.4f}% · '
            f'20-candle efficiency: {market_context["efficiency_ratio_20"]:.2f} · '
            f'ATR percentile: {market_context["volatility_percentile"]:.0%}. '
            "This context is descriptive, not a probability or an independent trade signal. "
            "It does not change the existing UP/DOWN/NO TRADE decision."
        )
    st.caption("The 1-minute layer uses the latest exchange candles and can change while the current minute is forming. The 5-minute layer uses only completed bars built from five 1-minute candles. Both are exchange proxies, not BRTI settlement data.")
    e1, e2, e3 = st.columns(3)
    e1.metric("Combined decision", engine_analysis["decision"], f"Direction score {engine_analysis['ensemble_score']:+.1f}/100")
    e2.metric("Cross-timeframe strength", f"{engine_analysis['signal_strength']:.1f}/100", "Conservative heuristic · not probability")
    e3.metric("Timeframe alignment", engine_analysis["alignment"], f"1m {engine_analysis['fast_decision']} · 5m {engine_analysis['slow_decision']}")
    st.caption("The signed direction score weights 1-minute analysis at 40% and 5-minute analysis at 60%. Cross-timeframe strength starts from the weaker layer and is reduced when the layers do not confirm. Neither is a probability.")
    if engine_analysis["alignment"] == "CONFLICT":
        st.warning("The 1-minute and 5-minute layers point in opposite directions. Combined decision is NO TRADE.")
    elif engine_analysis["decision"] == "NO TRADE":
        st.warning("No confirmed directional signal. Both timeframe layers must independently agree before the combined system can show UP or DOWN.")
    if engine_analysis["disagreement"]:
        st.caption("At least one layer also contains disagreement among its individual engines.")
    with st.expander("Fast layer · 1-minute engines", expanded=False):
        f1, f2, f3 = st.columns(3)
        f1.metric("1-minute direction", fast_analysis["decision"], f"{fast_analysis['ensemble_score']:+.1f}/100")
        f2.metric("Signal strength", f"{fast_analysis['signal_strength']:.1f}/100")
        f3.metric("RSI", f"{fast_analysis['rsi']:.1f}")
        st.dataframe(pd.DataFrame(fast_analysis["engines"])[["Engine", "Score", "Signal"]].rename(columns={"Signal": "Direction"}),
                     use_container_width=True, hide_index=True)
    with st.expander("Contract-horizon layer · 5-minute engines", expanded=False):
        f1, f2, f3 = st.columns(3)
        f1.metric("5-minute direction", slow_analysis["decision"], f"{slow_analysis['ensemble_score']:+.1f}/100")
        f2.metric("Signal strength", f"{slow_analysis['signal_strength']:.1f}/100")
        f3.metric("Closed 5-minute candles", timeframe_analysis["candles_5m"])
        st.dataframe(pd.DataFrame(slow_analysis["engines"])[["Engine", "Score", "Signal"]].rename(columns={"Signal": "Direction"}),
                     use_container_width=True, hide_index=True)
    st.caption("The 5-minute layer is resampled from five complete 1-minute exchange candles; the current unfinished 5-minute interval is excluded. Liquidity sweep is a wick proxy, not order-book liquidity. Volatility is non-directional.")
    latest_exchange_age = datetime.now(timezone.utc).timestamp() - float(df["timestamp"].iloc[-1]) / 1000
    st.success(f"Exchange OHLCV connected: {ex.upper()} • {sym}")
    st.caption(f"Latest 1-minute exchange candle age: {latest_exchange_age:.0f}s · Updated {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}")
    a,b,c=st.columns(3); a.metric("BTC proxy",f"${s['price']:,.2f}"); b.metric("RSI",f"{s['rsi']:.1f}"); c.metric("Volume / avg",f"{s['volume']:.2f}x")
    a,b=st.columns(2); a.metric("Scalp heuristic (1m data)",f"{s['scalp']:+.1f}/100","UP bias" if s["scalp"]>=18 else "DOWN bias" if s["scalp"]<=-18 else "Neutral")
    b.metric("Legacy technical score (1m)",f"{s['settle']:+.1f}/100","UP bias" if s["settle"]>=18 else "DOWN bias" if s["settle"]<=-18 else "Neutral")
    st.caption("Exchange indicators are context only. They do not determine the contract settlement direction and are not probabilities or trade instructions. No Polymarket order book or BBO is used.")
    x,y,z=st.columns(3)
    x.metric("5-minute momentum",f"{s['momentum_5m']:+.3f}%")
    y.metric("ATR volatility",f"{s['atr_pct']:.3f}%")
    z.metric("MACD histogram",f"{s['macd_hist']:+.4f}")
    st.write("**EMA 9 / 21 / 50:**",f"${s['ema9']:,.2f} / ${s['ema21']:,.2f} / ${s['ema50']:,.2f}")
    # Separate exchange-proxy technical chart; tight y-axis prevents the zero-baseline flattening.
    ch=df.tail(90).copy(); ch["time"]=pd.to_datetime(ch.timestamp,unit="ms",utc=True)
    ch["ema9"]=ch.close.ewm(span=9,adjust=False).mean(); ch["ema21"]=ch.close.ewm(span=21,adjust=False).mean(); ch["ema50"]=ch.close.ewm(span=50,adjust=False).mean()
    tfig=go.Figure()
    tfig.add_trace(go.Scatter(x=ch.time,y=ch.close,name="Exchange BTC proxy",mode="lines",line=dict(color="#8bbcff",width=2.4)))
    tfig.add_trace(go.Scatter(x=ch.time,y=ch.ema9,name="EMA 9",mode="lines",line=dict(color="#f5b942",width=1.4)))
    tfig.add_trace(go.Scatter(x=ch.time,y=ch.ema21,name="EMA 21",mode="lines",line=dict(color="#45d6b0",width=1.4)))
    tfig.add_trace(go.Scatter(x=ch.time,y=ch.ema50,name="EMA 50",mode="lines",line=dict(color="#c49bff",width=1.4)))
    lo=float(ch.close.min()); hi=float(ch.close.max()); pad=max((hi-lo)*.18, float(ch.close.iloc[-1])*.0005)
    tfig.update_layout(height=310,margin=dict(l=8,r=8,t=28,b=8),paper_bgcolor=chart_bg,plot_bgcolor=plot_bg,font=dict(color=chart_text),hovermode="x unified",legend=dict(orientation="h",y=1.12),yaxis=dict(title="USD",tickformat="$,.0f",range=[lo-pad,hi+pad],gridcolor=grid_color),xaxis=dict(title="Time (UTC)",gridcolor="rgba(148,163,184,.12)"))
    st.subheader("BTC technical price chart · 1-minute exchange proxy")
    st.caption("Separate from the BRTI reference monitor; this chart shows 1-minute exchange prices, not contract settlement data.")
    st.plotly_chart(tfig,use_container_width=True,config={"responsive":True,"displaylogo":False,"scrollZoom":True})
except Exception as e:
    st.error("Crypto data unavailable"); st.code(str(e))

st.divider()
st.header("Contract & settlement monitor")
st.markdown("<div class=\"section-note\">Choose a BRTI-indexed BTC contract and compare its opening reference with the live reference-price window.</div>", unsafe_allow_html=True)
st.caption("Uses the documented public GET /v1/markets endpoint with crypto/active filters; no account credentials.")
active_journal_record = None
try:
    markets, btc_typed, all_rows, raw_pages=cached_markets()
    if not markets:
        st.warning("No active BTC UP/DOWN contract explicitly marked with BRTI was found in the pages checked. No similarly named market has been substituted.")
        with st.expander("Discovery diagnostics"):
            st.write("Crypto market records scanned:",len(all_rows))
            st.write("Typed BTC UP/DOWN records found:",len(btc_typed))
            st.write("BTC UP/DOWN index symbols:",sorted(set(m.get("_matchedIndexSymbol", "") for m in btc_typed)))
            if btc_typed:
                st.write("Typed BTC candidates (horizon and market type):")
                st.dataframe([{"question":m.get("question"),"slug":m.get("slug"),"index":m.get("_matchedIndexSymbol"),"horizon":(m.get("assetPriceTerms") or {}).get("horizon"),"windowEnd":(m.get("assetPriceTerms") or {}).get("windowEnd")} for m in btc_typed], use_container_width=True)
            st.write("First page response shape:")
            st.json(raw_pages[0] if raw_pages else {})
    else:
        labels=[]
        for m in markets:
            t=m.get("assetPriceTerms") or {}
            horizon=t.get("horizon") or "unknown window"
            end=t.get("windowEnd") or m.get("endDate") or "expiry unknown"
            labels.append(f"{m.get('question') or m.get('title') or m.get('slug')} • {horizon} • ends {end}")
        idx=st.selectbox("Select BTC contract (BRTI only)",range(len(markets)),format_func=lambda i:labels[i])
        m=markets[idx]; terms=m.get("assetPriceTerms") or {}; slug=m.get("slug")
        horizon=str(terms.get("horizon") or "").lower()
        st.caption("Contract is BRTI-indexed. Verify the displayed horizon matches the 5-minute contract you intend to analyze.")
        st.subheader(m.get("question") or m.get("title") or slug)
        st.write("**Market status:**",m.get("status")," • Active:",m.get("active")," • Closed:",m.get("closed"))
        st.write("**Window:**",fmt_time(terms.get("windowStart")),"→",fmt_time(terms.get("windowEnd")))
        st.write("**Settlement index:**",terms.get("indexSymbol") or "Not supplied")
        st.write("**Horizon:**",terms.get("horizon") or "Not supplied")
        st.write("**Typed market format:**",terms.get("marketType") or "Not supplied")
        st.write("**Asset:**",(terms.get("asset") or {}).get("symbol") or "Not supplied")
        st.write("**Opening reference (priceToBeat):**",amount(terms.get("priceToBeat")) or "Not stamped")
        st.write("**Official settlement price:**",amount(terms.get("settlementPrice")) or "Not settled")

        st.subheader("Polymarket BTC reference-price monitor")
        st.caption("Contract-aligned monitor. Before the final minute, the live price is only an indication. During the final minute, the app evaluates the contract's closing window as it develops.")
        live_col, refresh_col = st.columns([2, 1])
        with live_col:
            live_chart = st.toggle("Live chart refresh", value=False, key="live_chart_refresh", help="Off by default so automatic reruns cannot interrupt journal entry. Turn on only while monitoring the live chart.")
        with refresh_col:
            st.caption("Refreshes about every 5 seconds" if live_chart else "Auto-refresh paused")
        if live_chart:
            st_autorefresh(interval=5000, key="brti_chart_refresh")
        try:
            now_ts = datetime.now(timezone.utc).timestamp()
            def parse_ts(value):
                if not value: return None
                return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
            start_ts = parse_ts(terms.get("windowStart"))
            end_ts = parse_ts(terms.get("windowEnd"))
            opening_raw = amount(terms.get("priceToBeat"))
            opening = float(opening_raw) if opening_raw not in (None, "") else None
            seconds_left = end_ts - now_ts if end_ts is not None else None
            seconds_since_open = now_ts - start_ts if start_ts is not None else None

            # Never request a future or reversed history window. A newly listed
            # contract may have a windowStart later than now; wait for it to open.
            if start_ts is not None and now_ts < start_ts:
                rows, series_meta = [], {}
            elif end_ts is not None and end_ts <= now_ts:
                rows, series_meta = [], {}
            else:
                hist_end = int(min(now_ts, end_ts)) if end_ts is not None else int(now_ts)
                anchor = start_ts if start_ts is not None else hist_end - 65
                # Keep up to the full 5-minute contract visible, while bounding
                # requests for longer horizons to the most recent five minutes.
                hist_start = int(max(anchor, hist_end - 300))
                if hist_start >= hist_end:
                    rows, series_meta = [], {}
                else:
                    rows, series_meta = get_reference_history(hist_start, hist_end)
            rows = sorted(rows, key=lambda x: x["timestamp"])
            latest = rows[-1]["close"] if rows else None
            latest_age = now_ts - rows[-1]["timestamp"] if rows else None
            fresh = latest_age is not None and -2 <= latest_age <= 10

            reference_side = "NO SIGNAL"
            reference_status = "unavailable"
            closing_avg = None
            if start_ts is None or end_ts is None:
                st.error("CONTRACT TIME WINDOW UNVERIFIED — no directional settlement assessment.")
            elif now_ts < start_ts:
                reference_status = "not_open"
                st.warning("This contract has not opened yet. Waiting for its opening window.")
            elif now_ts > end_ts:
                reference_status = "window_ended"
                official = amount(terms.get("settlementPrice"))
                st.info("This contract window has ended. Use the market's official settlement field; do not carry its live indication forward.")
                if official is not None: st.metric("Official settlement price", f"${float(official):,.2f}")
            elif opening is None:
                reference_status = "missing_open"
                st.error("OPENING REFERENCE MISSING — priceToBeat is not stamped. No directional assessment.")
            elif not rows or not fresh:
                reference_status = "stale_or_missing"
                st.error("REFERENCE DATA STALE OR MISSING — no directional assessment.")
                if latest_age is not None: st.caption(f"Latest reference candle age: {latest_age:.1f} seconds.")
            else:
                st.metric("Latest BTC reference price", f"${latest:,.2f}")
                st.metric("Contract opening reference (priceToBeat)", f"${opening:,.2f}")
                delta = latest - opening
                pct = delta / opening * 100 if opening else 0.0
                c1, c2 = st.columns(2)
                c1.metric("Live price vs. opening reference", f"{delta:+,.2f}", f"{pct:+.4f}%")
                c2.metric("Time remaining", f"{max(0, seconds_left):.0f}s")

                coverage = {"rows": [], "received": 0, "expected": 60, "missing_seconds": list(range(60)), "coverage_pct": 0.0}
                if seconds_left is not None and 0 <= seconds_left <= 60:
                    reference_status = "closing_window_provisional"
                    # Closing window is the 60 seconds immediately before the contract end.
                    close_start = int(end_ts - 60)
                    coverage = closing_window_stats(rows, close_start, int(end_ts))
                    closing_rows = coverage["rows"]
                    st.metric("Unique closing-window seconds received", f"{coverage['received']} / {coverage['expected']}")
                    st.caption(f"Observed coverage: {coverage['coverage_pct']:.1f}% · Missing seconds: {len(coverage['missing_seconds'])}. Missing seconds are not interpolated.")
                    if coverage["received"] >= 55:
                        closing_avg = sum(x["close"] for x in closing_rows) / coverage["received"]
                        close_delta = closing_avg - opening
                        st.metric("Developing closing-window average", f"${closing_avg:,.2f}", f"{close_delta:+,.2f} vs. opening reference")
                        st.warning("PROVISIONAL ONLY: this window is still forming. Empty-second candle handling and the exact official observation methodology may differ. Do not treat this as an official result.")
                        reference_side = "UP" if close_delta >= 0 else "DOWN"
                        reference_status = "provisional_proxy_average"
                        st.write("**Current closing-window indication:**", "UP side" if close_delta >= 0 else "DOWN side")
                    else:
                        st.error("INSUFFICIENT CLOSING-WINDOW DATA — no settlement-side indication.")
                else:
                    reference_side = "UP" if delta >= 0 else "DOWN"
                    reference_status = "live_price_indication_only"
                    side = "ABOVE opening reference (UP-side indication)" if delta >= 0 else "BELOW opening reference (DOWN-side indication)"
                    st.info("Live reference indication: " + side + ". This is not a settlement prediction; the closing window has not begun.")
                    st.caption("Technical trend is shown separately and cannot override the contract's reference-price comparison.")

                chart_df = pd.DataFrame(rows)
                if not chart_df.empty:
                    chart_df["time"] = pd.to_datetime(chart_df["timestamp"], unit="s", utc=True)
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=chart_df["time"], y=chart_df["close"], mode="lines",
                        name="BTC reference price", line=dict(color="#70a5ff", width=2.5),
                        hovertemplate="%{x|%H:%M:%S UTC}<br>$%{y:,.2f}<extra>Reference price</extra>"
                    ))
                    if opening is not None:
                        fig.add_hline(y=opening, line_dash="dash", line_color="#f5b942", line_width=1.5,
                                      annotation_text="Price to beat", annotation_position="top left")
                    if end_ts is not None:
                        closing_start_dt = pd.to_datetime(end_ts - 60, unit="s", utc=True)
                        fig.add_vrect(x0=closing_start_dt, x1=pd.to_datetime(end_ts, unit="s", utc=True),
                                      fillcolor="rgba(245,185,66,0.10)", line_width=0,
                                      annotation_text="Closing window", annotation_position="top left")
                    fig.add_trace(go.Scatter(
                        x=[chart_df["time"].iloc[-1]], y=[chart_df["close"].iloc[-1]],
                        mode="markers", name="Latest", marker=dict(color="#45d6b0", size=9),
                        hovertemplate="Latest<br>%{x|%H:%M:%S UTC}<br>$%{y:,.2f}<extra></extra>"
                    ))
                    fig.update_layout(
                        height=360, margin=dict(l=8, r=8, t=36, b=8),
                        paper_bgcolor=chart_bg, plot_bgcolor=plot_bg,
                        font=dict(color=chart_text, family="DM Sans, sans-serif"),
                        legend=dict(orientation="h", y=1.12, x=0),
                        hovermode="x unified", dragmode="pan",
                        xaxis=dict(title="Time (UTC)", showgrid=True, gridcolor=grid_color,
                                   rangeslider=dict(visible=False),
                                   rangeselector=dict(buttons=[
                                       dict(count=1, label="1m", step="minute", stepmode="backward"),
                                       dict(count=3, label="3m", step="minute", stepmode="backward"),
                                       dict(step="all", label="All")], bgcolor="#18243a", font=dict(color="#edf3ff"))),
                        yaxis=dict(title="USD", tickformat="$,.0f", showgrid=True, gridcolor="rgba(148,163,184,.12)", fixedrange=False,
                                   range=[min(float(chart_df["close"].min()), opening if opening is not None else float(chart_df["close"].min()))-max(float(chart_df["close"].max()-chart_df["close"].min())*.15, 2),
                                          max(float(chart_df["close"].max()), opening if opening is not None else float(chart_df["close"].max()))+max(float(chart_df["close"].max()-chart_df["close"].min())*.15, 2)]),
                        uirevision=f"{slug}-{horizon}"
                    )
                    st.plotly_chart(fig, use_container_width=True, config={
                        "displayModeBar": True, "scrollZoom": True,
                        "modeBarButtonsToRemove": ["lasso2d", "select2d"],
                        "displaylogo": False, "responsive": True
                    })
                st.caption(f"Reference feed returned {len(rows)} timestamped candles. Latest candle age: {latest_age:.1f}s. Chart auto-refreshes every 5 seconds when enabled. One-second candles are not guaranteed to equal the exact official 60 BRTI observations.")
                if opening is not None and latest is not None and fresh and reference_side in ("UP","DOWN"):
                    active_journal_record = {
                        "created_utc": datetime.now(timezone.utc).isoformat(),
                        "market": m.get("question") or m.get("title") or slug,
                        "slug": slug, "horizon": horizon,
                        "window_start": terms.get("windowStart"), "window_end": terms.get("windowEnd"),
                        "price_to_beat": opening, "reference_latest": latest,
                        "closing_average": closing_avg, "reference_side": reference_side,
                        "reference_status": reference_status,
                        "technical_score": engine_analysis.get("ensemble_score") if "engine_analysis" in globals() else None,
                        "engine_scores": json.dumps({"1m": fast_analysis["scores"], "5m": slow_analysis["scores"], "combined": {"ensemble_score": engine_analysis["ensemble_score"], "decision": engine_analysis["decision"]}, "market_context": market_context}) if "engine_analysis" in globals() else None,
                        "technical_side": engine_analysis.get("decision", "UNAVAILABLE") if "engine_analysis" in globals() else "UNAVAILABLE",
                        "seconds_left": seconds_left,
                        "notes": f"1-second proxy series, not official BRTI ticks. Closing-window coverage: {coverage['received']}/{coverage['expected']} unique seconds ({coverage['coverage_pct']:.1f}%). Missing seconds were not interpolated."
                    }
                    if reference_status == "provisional_proxy_average" and closing_avg is not None:
                        journal_action = save_automatic_prediction(active_journal_record)
                        st.success("Assessment automatically journaled." if journal_action == "created" else "Automatic journal entry refreshed.")
                # A directional output is gated by both a valid developing close-window
                # proxy and prior out-of-sample settled-contract evidence for this horizon.
                st.subheader("Evidence-gated prediction")
                jdf_for_gate = journal_rows()
                min_sample = 30
                threshold_pct = st.slider("Minimum historical reliability required", 60, 90, 75, 1, key="reliability_threshold")
                hits, sample_n, lower_bound = calibration_for_horizon(jdf_for_gate, horizon)
                if sample_n:
                    st.metric("Historical hit rate (same horizon)", f"{hits/sample_n*100:.1f}%", f"{hits}/{sample_n} distinct settled contracts")
                    st.metric("95% Wilson lower bound", f"{lower_bound*100:.1f}%")
                else:
                    st.info("No eligible settled-contract sample is available for this horizon yet.")
                eligible_window = reference_status == "provisional_proxy_average" and closing_avg is not None
                if sample_n < min_sample:
                    st.warning(f"NO SIGNAL — calibration needs at least {min_sample} distinct settled contracts for this horizon; currently {sample_n}.")
                elif lower_bound * 100 < threshold_pct:
                    st.warning(f"NO SIGNAL — historical reliability lower bound ({lower_bound*100:.1f}%) is below your {threshold_pct}% requirement.")
                elif not eligible_window:
                    st.warning("NO SIGNAL — the contract's final 60-second proxy window is not yet sufficiently populated.")
                else:
                    st.success(f"Evidence gate passed: {reference_side} indication. Historical lower bound {lower_bound*100:.1f}% meets the {threshold_pct}% threshold.")
                    st.caption("This is a historical reliability gate, not a guarantee or a calibrated probability of this individual contract. It is based on proxy-window records and manually entered official outcomes.")
        except Exception as ref_error:
            st.error("REFERENCE MONITOR ERROR — no directional settlement assessment.")
            st.caption("The app will not estimate a direction when the reference feed request fails.")
            st.code(str(ref_error)[:500])
        st.write("**Minimum qty / tick:**",m.get("minimumTradeQty"),"/",m.get("orderPriceMinTickSize"))
        st.write("**Market rules:**",m.get("rulesDisclaimer") or "Open market details in Polymarket to inspect full rules.")
        st.caption("Polymarket BBO/order-book lookup is intentionally disabled. Contract quotes do not contribute to any technical or settlement assessment.")
        with st.expander("Selected contract raw data"): st.json(m)
except Exception as e:
    st.error("Polymarket US market request failed"); st.code(str(e))

st.divider()
st.header("Prediction journal")
st.markdown("<div class=\"section-note\">Record contract-aligned provisional closing-window indications, then evaluate unique settled contracts by horizon.</div>", unsafe_allow_html=True)
st.caption(f"Journal storage backend: {journal_store.backend}. Export CSV backups regularly. The confidence gate uses a 95% Wilson lower bound on historical hit rate, requires at least 30 distinct settled contracts per horizon, and is not a per-trade probability.")
if not journal_store.persistent:
    st.warning("Persistent database not configured. This session is using local SQLite, which Streamlit Cloud may reset during a rebuild or redeploy. Add a PostgreSQL DATABASE_URL in Streamlit app Secrets to make journal storage durable.")
if active_journal_record is None:
    st.info("Automatic recording waits for a fresh BRTI reference feed and at least 55 unique observations in the contract's final 60-second proxy window.")
else:
    st.write(f"Current reference indication: **{active_journal_record['reference_side']}** · {active_journal_record['reference_status']}")
    st.write(f"Technical context: **{active_journal_record['technical_side']}** ({active_journal_record['technical_score']:+.1f}/100)" if active_journal_record['technical_score'] is not None else "Technical context unavailable.")
    st.caption("Eligible closing-window assessments are saved automatically once per contract. Later refreshes update that contract's existing journal row rather than creating duplicates. Official outcomes remain manually verified.")

jdf=journal_rows()
if not jdf.empty:
    st.subheader("Saved assessments")
    journal_summary = jdf[["id", "created_utc", "horizon", "official_outcome"]].copy()
    journal_summary["created_utc"] = journal_summary["created_utc"].map(fmt_time)
    journal_summary = journal_summary.rename(columns={
        "id": "ID", "created_utc": "Created (UTC)", "horizon": "Contract horizon",
        "official_outcome": "Official outcome"
    })
    st.dataframe(journal_summary, use_container_width=True, hide_index=True)
    st.caption("Journal timestamps are stored in UTC. Historical entries are displayed as stored; timestamps without an explicit timezone are marked as unspecified rather than silently shifted.")
    with st.expander("Full journal records and diagnostics"):
        st.dataframe(jdf, use_container_width=True, hide_index=True)
    csv=jdf.to_csv(index=False).encode("utf-8")
    st.download_button("Download journal backup (CSV)",csv,file_name="btc_prediction_journal.csv",mime="text/csv")
    pending=jdf[jdf.official_outcome.isna()]
    if not pending.empty:
        st.subheader("Review an officially settled contract")
        # Keep both selectors and submission in one form. Streamlit forms prevent
        # selector changes from triggering a full app rerun before submission.
        with st.form("manual_official_outcome_form", clear_on_submit=False):
            row_id=st.selectbox("Select recorded assessment", pending.id.tolist(),
                                format_func=lambda rid: f"#{rid} · {pending.loc[pending.id==rid,'market'].iloc[0]} · {fmt_time(pending.loc[pending.id==rid,'created_utc'].iloc[0])}")
            outcome=st.selectbox("Official Polymarket outcome",["UP","DOWN"],key="official_outcome_select")
            submitted=st.form_submit_button("Save official outcome", type="primary", use_container_width=True)
        if submitted:
            try:
                save_official_outcome(row_id,outcome)
                # Verify the committed value by reading it back before showing success.
                verified=journal_rows()
                saved=verified.loc[verified["id"]==row_id, "official_outcome"]
                if saved.empty or str(saved.iloc[0]) != outcome:
                    raise RuntimeError("The database did not return the saved outcome after the update.")
                st.success(f"Official outcome {outcome} saved and verified for journal entry #{row_id}.")
                st.rerun()
            except Exception as save_error:
                st.error("Could not save the official outcome. Your entry has not been confirmed.")
                st.caption(f"Database error: {str(save_error)[:300]}")
    reference_reviewed=jdf[jdf.official_outcome.notna() & jdf.reference_side.isin(["UP","DOWN"])].copy()
    reference_reviewed=reference_reviewed.sort_values("created_utc").drop_duplicates(["slug","window_end"], keep="last")
    if not reference_reviewed.empty:
        hits=(reference_reviewed.reference_side==reference_reviewed.official_outcome).sum()
        st.metric("Reference-indication historical hit rate",f"{hits/len(reference_reviewed)*100:.1f}%",f"{len(reference_reviewed)} reviewed")
        st.caption("Descriptive historical hit rate only. Repeated snapshots are collapsed to one latest record per contract; results can still be affected by selection bias and small samples.")
    else:
        st.caption("Reference hit rate will appear after an eligible reference indication has a manually verified official outcome.")

    # Engine evaluation uses all manually verified outcomes, independently
    # of whether the reference-indication field was eligible for hit-rate review.
    engine_reviewed=jdf[jdf.official_outcome.isin(["UP","DOWN"])].copy()
    engine_reviewed=engine_reviewed.sort_values("created_utc").drop_duplicates(["slug","window_end"], keep="last")
    if not engine_reviewed.empty:
        # Evaluate each timeframe/engine separately by contract horizon.
        # Older flat snapshots are retained as legacy 1-minute observations.
        engine_results = {}
        for _, saved in engine_reviewed.iterrows():
            try:
                recorded = json.loads(saved.get("engine_scores") or "{}")
            except (TypeError, json.JSONDecodeError):
                recorded = {}
            if not isinstance(recorded, dict):
                continue
            if any(key in recorded for key in ("1m", "5m")):
                layers = [(key, value) for key, value in recorded.items()
                          if key in ("1m", "5m") and isinstance(value, dict)]
            else:
                layers = [("legacy 1m", recorded)]
            for timeframe, layer_scores in layers:
                for engine_name, raw_score in layer_scores.items():
                    try:
                        numeric_score = float(raw_score)
                    except (TypeError, ValueError):
                        continue
                    predicted_side = "UP" if numeric_score >= 18 else "DOWN" if numeric_score <= -18 else None
                    if predicted_side is None:
                        continue
                    key = (str(saved.get("horizon") or "unknown"), timeframe, engine_name)
                    stats = engine_results.setdefault(key, {"correct": 0, "total": 0})
                    stats["total"] += 1
                    stats["correct"] += int(predicted_side == saved["official_outcome"])
        if engine_results:
            engine_perf = [{"Horizon": horizon, "Layer": timeframe, "Engine": name,
                            "Correct / evaluated · hit rate": f"{v['correct']} / {v['total']} · {v['correct']/v['total']:.1%}"}
                           for (horizon, timeframe, name), v in sorted(engine_results.items())]
            st.subheader("Individual engine historical performance by horizon")
            st.dataframe(pd.DataFrame(engine_perf), use_container_width=True, hide_index=True)
            st.caption("Only saved engine scores with manually verified UP/DOWN outcomes are counted. Neutral scores are excluded. Older flat snapshots are labeled legacy 1m; all figures are descriptive, not probabilities.")
else:
    st.info("No assessments recorded yet. Records become available when the selected contract and reference feed pass validation.")

st.info("Important: the market's typed assetPriceTerms and BRTI index metadata identify the contract. The public 1-second reference candles remain a proxy and do not guarantee the exact 60 official BRTI observations.")
if st.button("Refresh all data"):
    st.cache_data.clear(); st.rerun()
