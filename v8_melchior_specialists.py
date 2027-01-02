"""Standalone ICT, SMC and price-action research engines for BTC 5m contracts.

These engines are deliberately NOT wired into MELCHIOR. They use only the
OHLCV rows supplied by a point-in-time replay and emit heuristic scores,
never calibrated probabilities. Definitions are explicit proxies, not claims
about institutional intent or actual resting liquidity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED = {"open", "high", "low", "close", "volume"}


def _validated(df: pd.DataFrame, minimum: int = 60) -> pd.DataFrame:
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {sorted(missing)}")
    x = df[["open", "high", "low", "close", "volume"]].astype(float).copy()
    if len(x) < minimum:
        raise ValueError(f"At least {minimum} closed candles are required.")
    a = x.to_numpy(dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("OHLCV data must be finite.")
    if (x[["open", "high", "low", "close"]] <= 0).any().any() or (x.volume < 0).any():
        raise ValueError("Prices must be positive and volume cannot be negative.")
    if (x.high < x[["open", "close"]].max(axis=1)).any() or (x.low > x[["open", "close"]].min(axis=1)).any():
        raise ValueError("Invalid OHLC candle range.")
    return x.reset_index(drop=True)


def _clip(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, v)))


def _opinion(name: str, score: float, evidence: list[str], threshold: float = 22.0) -> dict:
    score = round(_clip(score) * 100, 2)
    direction = "UP" if score >= threshold else "DOWN" if score <= -threshold else "NO TRADE"
    return {
        "engine": name, "direction": direction, "score": score,
        "abstain": direction == "NO TRADE", "is_probability": False,
        "evidence": evidence,
    }


def price_action_engine(df: pd.DataFrame) -> dict:
    """Price action: candle pressure, rejection, impulse and prior-range break."""
    x = _validated(df)
    o, h, l, c, v = (x[k] for k in ("open", "high", "low", "close", "volume"))
    span = max(float(h.iloc[-1] - l.iloc[-1]), 1e-12)
    body = float((c.iloc[-1] - o.iloc[-1]) / span)
    upper = float((h.iloc[-1] - max(o.iloc[-1], c.iloc[-1])) / span)
    lower = float((min(o.iloc[-1], c.iloc[-1]) - l.iloc[-1]) / span)
    roc3 = float(c.iloc[-1] / c.iloc[-4] - 1)
    roc8 = float(c.iloc[-1] / c.iloc[-9] - 1)
    prior_high = float(h.iloc[-21:-1].max())
    prior_low = float(l.iloc[-21:-1].min())
    breakout = 1.0 if c.iloc[-1] > prior_high else -1.0 if c.iloc[-1] < prior_low else 0.0
    rejection = _clip((lower - upper) * 1.8)
    vol_mean = float(v.iloc[-21:-1].mean())
    rel_vol = float(v.iloc[-1] / vol_mean) if vol_mean > 0 else 1.0
    impulse = _clip((0.55 * body + 0.25 * _clip(roc3 / 0.002) +
                     0.20 * _clip(roc8 / 0.004)) * min(max(rel_vol, 0.5), 1.5))
    score = 0.38 * impulse + 0.24 * rejection + 0.38 * breakout
    return _opinion("PRICE_ACTION", score, [
        f"Latest candle body pressure={body:.3f}; wick rejection={rejection:.3f}.",
        f"3/8-candle returns={roc3*100:.3f}%/{roc8*100:.3f}%; relative volume={rel_vol:.2f}x.",
        f"Close versus prior 20-candle range: {'above' if breakout > 0 else 'below' if breakout < 0 else 'inside'}.",
    ])


def ict_engine(df: pd.DataFrame) -> dict:
    """ICT-style proxy: liquidity sweep/reclaim, displacement and 3-candle FVG."""
    x = _validated(df)
    o, h, l, c, v = (x[k] for k in ("open", "high", "low", "close", "volume"))
    prior_high = float(h.iloc[-21:-1].max())
    prior_low = float(l.iloc[-21:-1].min())
    sweep = 0.0
    if float(l.iloc[-1]) < prior_low and float(c.iloc[-1]) > prior_low:
        sweep = 1.0
    elif float(h.iloc[-1]) > prior_high and float(c.iloc[-1]) < prior_high:
        sweep = -1.0
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    atr = float(tr.ewm(alpha=1/14, adjust=False).mean().iloc[-1])
    body_abs = abs(float(c.iloc[-1] - o.iloc[-1]))
    body_sign = 1.0 if c.iloc[-1] > o.iloc[-1] else -1.0 if c.iloc[-1] < o.iloc[-1] else 0.0
    displacement = body_sign * _clip(body_abs / max(1.25 * atr, 1e-12))
    vol_mean = float(v.iloc[-21:-1].mean())
    rel_vol = float(v.iloc[-1] / vol_mean) if vol_mean > 0 else 1.0
    displacement *= min(max(rel_vol, 0.5), 1.5) / 1.5
    fvg = 0.0
    if float(l.iloc[-1]) > float(h.iloc[-3]):
        fvg = 1.0
    elif float(h.iloc[-1]) < float(l.iloc[-3]):
        fvg = -1.0
    momentum = _clip((float(c.iloc[-1] / c.iloc[-4] - 1)) / 0.002)
    score = 0.42 * sweep + 0.30 * displacement + 0.18 * fvg + 0.10 * momentum
    return _opinion("ICT", score, [
        f"20-candle liquidity sweep/reclaim proxy={sweep:+.0f}.",
        f"Displacement body={body_abs:.2f}; ATR={atr:.2f}; relative volume={rel_vol:.2f}x.",
        f"Latest 3-candle fair-value-gap proxy={fvg:+.0f}; short momentum={momentum:+.2f}.",
        "Sweep/FVG are OHLCV proxies; no order book or institutional-flow data is observed.",
    ])


def _confirmed_swings(high: np.ndarray, low: np.ndarray, left: int = 2, right: int = 2):
    """Return pivots only after right-side confirmation candles have closed."""
    highs, lows = [], []
    for i in range(left, len(high) - right):
        if high[i] >= np.max(high[i-left:i+right+1]) and np.sum(high[i] == high[i-left:i+right+1]) == 1:
            highs.append((i, float(high[i])))
        if low[i] <= np.min(low[i-left:i+right+1]) and np.sum(low[i] == low[i-left:i+right+1]) == 1:
            lows.append((i, float(low[i])))
    return highs, lows


def smc_engine(df: pd.DataFrame) -> dict:
    """SMC-style proxy: confirmed swing structure, BOS/CHOCH and order-block zone."""
    x = _validated(df, minimum=80)
    o, h, l, c = (x[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    swing_highs, swing_lows = _confirmed_swings(h, l)
    last_close = float(c[-1])
    last_high = swing_highs[-1] if swing_highs else None
    last_low = swing_lows[-1] if swing_lows else None
    structure = 0.0
    break_index = None
    if last_high and last_close > last_high[1]:
        structure, break_index = 1.0, len(c)-1
    elif last_low and last_close < last_low[1]:
        structure, break_index = -1.0, len(c)-1
    # One-pass historical structure state. A pivot is admitted only after
    # its two right-side confirmation candles have closed.
    prior_bias = 0.0
    confirmed_high = confirmed_low = None
    for i in range(4, len(c)-1):
        pivot = i - 2
        window_h = h[pivot-2:pivot+3]
        window_l = l[pivot-2:pivot+3]
        if len(window_h) == 5 and h[pivot] == np.max(window_h) and np.sum(h[pivot] == window_h) == 1:
            confirmed_high = float(h[pivot])
        if len(window_l) == 5 and l[pivot] == np.min(window_l) and np.sum(l[pivot] == window_l) == 1:
            confirmed_low = float(l[pivot])
        if confirmed_high is not None and c[i] > confirmed_high:
            prior_bias = 1.0
        elif confirmed_low is not None and c[i] < confirmed_low:
            prior_bias = -1.0
    event = "BOS" if structure else "NO_CONFIRMED_BREAK"
    if structure and prior_bias and structure != prior_bias:
        event = "CHOCH"
    # Order-block proxy: last opposing candle in the 10 bars before a break.
    order_block = 0.0
    if structure:
        candidates = range(max(0, len(c)-11), len(c)-1)
        for j in reversed(list(candidates)):
            opposing = (structure > 0 and c[j] < o[j]) or (structure < 0 and c[j] > o[j])
            if opposing:
                zone_low, zone_high = min(o[j], c[j]), max(o[j], c[j])
                if zone_low <= last_close <= zone_high:
                    order_block = structure
                break
    ema_fast = pd.Series(c).ewm(span=9, adjust=False).mean().iloc[-1]
    ema_slow = pd.Series(c).ewm(span=21, adjust=False).mean().iloc[-1]
    trend = 1.0 if ema_fast > ema_slow else -1.0 if ema_fast < ema_slow else 0.0
    score = 0.58 * structure + 0.22 * order_block + 0.20 * trend
    return _opinion("SMC", score, [
        f"Latest confirmed swing high/low={last_high[1] if last_high else None}/{last_low[1] if last_low else None}.",
        f"Structure event={event}; directional break={structure:+.0f}.",
        f"Order-block retest proxy={order_block:+.0f}; EMA trend={trend:+.0f}.",
        "Swing points require two closed right-side candles; order blocks are deterministic OHLCV proxies.",
    ])


def specialist_ensemble(opinions: list[dict]) -> dict:
    """Conservative 2-of-3 specialist vote; no forced consensus."""
    expected = {"ICT", "SMC", "PRICE_ACTION"}
    if {x["engine"] for x in opinions} != expected or len(opinions) != 3:
        raise ValueError("Exactly one ICT, SMC and PRICE_ACTION opinion is required.")
    active = [x["direction"] for x in opinions if x["direction"] in {"UP", "DOWN"}]
    up, down = active.count("UP"), active.count("DOWN")
    direction = "UP" if up >= 2 else "DOWN" if down >= 2 else "NO TRADE"
    return {
        "engine": "SPECIALIST_ENSEMBLE", "direction": direction,
        "score": round(float(np.mean([x["score"] for x in opinions])), 2),
        "abstain": direction == "NO TRADE", "is_probability": False,
        "evidence": [f"Votes UP={up}, DOWN={down}, abstain={3-len(active)}."],
    }


def melchior_unified_technical_engine(df: pd.DataFrame) -> dict:
    """One MELCHIOR decision synthesized from structure, liquidity and price action.

    ICT, SMC and price-action calculations are analytical lenses, not independent
    trade engines. Their evidence is fused with explicit weights and a conflict
    penalty. The returned score is heuristic, never a calibrated probability.
    """
    lenses = {
        "market_structure": smc_engine(df),
        "liquidity_displacement": ict_engine(df),
        "price_action_confirmation": price_action_engine(df),
    }
    weights = {
        "market_structure": 0.40,
        "liquidity_displacement": 0.35,
        "price_action_confirmation": 0.25,
    }
    scores = {name: float(item["score"]) for name, item in lenses.items()}
    raw = sum(weights[name] * scores[name] for name in weights)
    signs = [1 if scores[name] >= 18 else -1 if scores[name] <= -18 else 0 for name in weights]
    active = [s for s in signs if s]
    up, down = active.count(1), active.count(-1)
    # Contradictory strong evidence reduces conviction rather than forcing a vote.
    conflict = min(up, down)
    conflict_penalty = 0.22 * conflict * 100
    agreement_bonus = 8.0 if len(active) >= 2 and (up == len(active) or down == len(active)) else 0.0
    score = _clip((raw - np.sign(raw) * conflict_penalty + np.sign(raw) * agreement_bonus) / 100) * 100
    # A single strong lens cannot force a trade; require two agreeing active lenses.
    direction = "UP" if score >= 22 and up >= 2 else "DOWN" if score <= -22 and down >= 2 else "NO TRADE"
    evidence = [
        f"Structure lens={scores['market_structure']:+.1f}; liquidity/displacement lens={scores['liquidity_displacement']:+.1f}; price-action confirmation={scores['price_action_confirmation']:+.1f}.",
        f"Confluence: bullish={up}, bearish={down}, neutral={signs.count(0)}; conflict penalty={conflict_penalty:.1f}; agreement bonus={agreement_bonus:.1f}.",
        "Decision requires at least two aligned analytical lenses; contradictory evidence reduces conviction.",
        "ICT/SMC labels are OHLCV proxies only; no institutional intent or resting liquidity is directly observed.",
    ]
    return {
        "engine": "MELCHIOR_UNIFIED",
        "direction": direction,
        "score": round(float(score), 2),
        "abstain": direction == "NO TRADE",
        "is_probability": False,
        "lens_scores": {k: round(v, 2) for k, v in scores.items()},
        "confluence": {"bullish": up, "bearish": down, "neutral": signs.count(0)},
        "evidence": evidence,
    }
