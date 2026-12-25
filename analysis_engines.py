"""Independent, explainable BTC technical analysis engines.

All scores are directional context from exchange OHLCV candles, not probabilities
and not official Polymarket/BRTI settlement data. Volume is exchange-reported.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _clip(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _side(score: float, threshold: float = 18.0) -> str:
    return "UP" if score >= threshold else "DOWN" if score <= -threshold else "NEUTRAL"


def _compare(a: float, b: float) -> float:
    """Return a neutral value for equal indicators instead of biasing down."""
    return 1.0 if a > b else -1.0 if a < b else 0.0


def analyze_engines(df: pd.DataFrame) -> dict:
    """Return engine scores (-100..100), notes, and a conservative ensemble."""
    required = {"open", "high", "low", "close", "volume"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {', '.join(sorted(missing))}")
    data = df[["open", "high", "low", "close", "volume"]].astype(float).dropna()
    if len(data) < 55:
        raise ValueError("At least 55 valid OHLCV candles are required.")
    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("OHLCV values must be finite.")
    price_columns = ["open", "high", "low", "close"]
    if (data[price_columns] <= 0).any().any() or (data["volume"] < 0).any():
        raise ValueError("Prices must be positive and volume cannot be negative.")
    candle_high = data[["open", "close"]].max(axis=1)
    candle_low = data[["open", "close"]].min(axis=1)
    if (data["high"] < candle_high).any() or (data["low"] > candle_low).any():
        raise ValueError("Each candle must contain its open and close within its high/low range.")

    o, h, l, c, v = (data[k] for k in ("open", "high", "low", "close", "volume"))
    prev = c.shift(1)
    ema9 = c.ewm(span=9, adjust=False).mean()
    ema21 = c.ewm(span=21, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    delta = c.diff()
    gains = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    losses = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gains / losses.replace(0, float("nan"))
    rsi = 100 - 100 / (1 + rs)
    # No losses with positive gains means RSI 100, not a neutral fallback.
    rsi = rsi.mask((losses == 0) & (gains > 0), 100.0).fillna(50.0)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    tr = pd.concat([h-l, (h-prev).abs(), (l-prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False).mean()
    last = -1

    # Trend: EMA alignment and recent EMA21 slope.
    trend = 0.45 * _compare(float(ema9.iloc[last]), float(ema21.iloc[last]))
    trend += 0.35 * _compare(float(ema21.iloc[last]), float(ema50.iloc[last]))
    slope = (ema21.iloc[-1] / ema21.iloc[-6] - 1) * 100 if ema21.iloc[-6] else 0
    trend += 0.20 * _clip(slope / 0.12)

    # Momentum: RSI position, MACD histogram and five-candle rate of change.
    roc5 = (c.iloc[-1] / c.iloc[-6] - 1) * 100
    mom = 0.40 * _clip((rsi.iloc[-1] - 50) / 18)
    mom += 0.35 * _clip((macd.iloc[-1] - macd_signal.iloc[-1]) / max(float(atr.iloc[-1]), 1e-9) * 8)
    mom += 0.25 * _clip(roc5 / 0.25)

    # Volume: relative volume plus signed candle body. No order-book inference.
    vol_avg = float(v.rolling(30).mean().iloc[-1])
    rel_vol = float(v.iloc[-1] / vol_avg) if vol_avg > 0 else 1.0
    body = (c.iloc[-1] - o.iloc[-1]) / max(float(h.iloc[-1] - l.iloc[-1]), 1e-9)
    volume_score = 100 * _clip(body * min(rel_vol / 2, 1.5))

    # Volatility is a regime/quality engine; it intentionally contributes no direction.
    atr_pct = float(atr.iloc[-1] / c.iloc[-1] * 100)
    atr_series = (atr / c * 100).dropna().tail(120)
    if len(atr_series):
        # Mid-rank ties so a constant-volatility or flat series is not mislabeled HIGH.
        vol_rank = float((atr_series < atr_pct).mean() + 0.5 * (atr_series == atr_pct).mean())
    else:
        vol_rank = 0.5
    volatility_regime = "HIGH" if vol_rank >= 0.80 else "LOW" if vol_rank <= 0.20 else "NORMAL"

    # Support/resistance: position in the preceding 20-candle range and breakout.
    prior_high = float(h.iloc[-21:-1].max())
    prior_low = float(l.iloc[-21:-1].min())
    raw_span = prior_high - prior_low
    if raw_span <= 1e-12:
        range_pos = 0.5
        sr = 0.0
    else:
        range_pos = (float(c.iloc[-1]) - prior_low) / raw_span
        sr = 0.65 * _clip((range_pos - 0.5) * 2)
        sr += 0.35 * (1 if c.iloc[-1] > prior_high else -1 if c.iloc[-1] < prior_low else 0)

    # Reversal: extreme RSI plus rejection wick against the latest candle.
    candle_range = max(float(h.iloc[-1] - l.iloc[-1]), 1e-9)
    upper_wick = (h.iloc[-1] - max(o.iloc[-1], c.iloc[-1])) / candle_range
    lower_wick = (min(o.iloc[-1], c.iloc[-1]) - l.iloc[-1]) / candle_range
    reversal = 0.0
    if rsi.iloc[-1] >= 72:
        reversal -= 0.55
    elif rsi.iloc[-1] <= 28:
        reversal += 0.55
    reversal += 0.45 * _clip(float(lower_wick - upper_wick) * 2)

    # Simple, deterministic candle pattern and sweep-style wick proxies.
    prev_open, prev_close = float(o.iloc[-2]), float(c.iloc[-2])
    engulf = 0.0
    if c.iloc[-1] > o.iloc[-1] and c.iloc[-2] < o.iloc[-2] and c.iloc[-1] >= prev_open and o.iloc[-1] <= prev_close:
        engulf = 1.0
    elif c.iloc[-1] < o.iloc[-1] and c.iloc[-2] > o.iloc[-2] and c.iloc[-1] <= prev_open and o.iloc[-1] >= prev_close:
        engulf = -1.0
    pattern = 0.70 * engulf + 0.30 * _clip(roc5 / 0.30)

    prior_floor = float(l.iloc[-21:-1].min())
    prior_ceiling = float(h.iloc[-21:-1].max())
    sweep = 0.0
    if float(l.iloc[-1]) < prior_floor and float(c.iloc[-1]) > prior_floor:
        sweep = 1.0
    elif float(h.iloc[-1]) > prior_ceiling and float(c.iloc[-1]) < prior_ceiling:
        sweep = -1.0

    scores = {
        "Trend": round(100 * _clip(trend), 1),
        "Momentum": round(100 * _clip(mom), 1),
        "Volume": round(volume_score, 1),
        "Volatility": 0.0,
        "Support / resistance": round(100 * _clip(sr), 1),
        "Reversal": round(100 * _clip(reversal), 1),
        "Pattern": round(100 * _clip(pattern), 1),
        "Liquidity sweep proxy": round(100 * _clip(sweep), 1),
    }
    weights = {
        "Trend": 0.22, "Momentum": 0.22, "Volume": 0.16,
        "Volatility": 0.00, "Support / resistance": 0.14,
        "Reversal": 0.10, "Pattern": 0.08,
        "Liquidity sweep proxy": 0.08,
    }
    ensemble = sum(scores[name] * weight for name, weight in weights.items())
    active = [scores[name] for name, weight in weights.items() if weight > 0]
    disagreement = (sum(1 for x in active if x >= 18) > 0 and sum(1 for x in active if x <= -18) > 0)
    # This is a signal-strength heuristic, not a calibrated probability.
    agreement = sum(1 for x in active if (x >= 0) == (ensemble >= 0)) / max(len(active), 1)
    strength = abs(ensemble) * (0.65 + 0.35 * agreement)
    if disagreement:
        strength *= 0.75
    if volatility_regime == "HIGH":
        strength *= 0.90
    decision = _side(ensemble)
    if disagreement and abs(ensemble) < 32:
        decision = "NO TRADE"
    elif strength < 22:
        decision = "NO TRADE"

    rows = []
    descriptions = {
        "Trend": "EMA alignment and slope",
        "Momentum": "RSI, MACD histogram and rate of change",
        "Volume": f"Relative exchange volume {rel_vol:.2f}x; signed candle pressure",
        "Volatility": f"{volatility_regime} ATR regime (percentile {vol_rank:.0%}); non-directional",
        "Support / resistance": "Recent range position and breakout check",
        "Reversal": "RSI extremes and rejection-wick proxy",
        "Pattern": "Engulfing candle and short-term price impulse",
        "Liquidity sweep proxy": "Wick-through-and-reclaim proxy; not order-book liquidity",
    }
    for name, value in scores.items():
        rows.append({"Engine": name, "Score": value, "Signal": _side(value), "What it measures": descriptions[name]})
    return {
        "engines": rows, "scores": scores, "ensemble_score": round(ensemble, 1),
        "signal_strength": round(strength, 1), "decision": decision,
        "disagreement": disagreement, "volatility_regime": volatility_regime,
        "atr_pct": round(atr_pct, 4), "relative_volume": round(rel_vol, 3),
        "rsi": round(float(rsi.iloc[-1]), 2), "roc5_pct": round(float(roc5), 4),
        "is_probability": False,
    }



def resample_ohlcv_5m(df_1m: pd.DataFrame, now=None) -> pd.DataFrame:
    """Build complete, closed 5-minute candles from timestamped 1-minute OHLCV.

    Each bucket requires five distinct minute slots and must have closed by
    now. Epoch-millisecond grouping avoids timezone/resample-version ambiguity.
    """
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required.difference(df_1m.columns)
    if missing:
        raise ValueError(f"Missing timestamped OHLCV columns: {', '.join(sorted(missing))}")
    data = df_1m[list(required)].copy()
    data["timestamp"] = pd.to_numeric(data["timestamp"], errors="coerce")
    data = data.dropna(subset=["timestamp"]).sort_values("timestamp")
    if data.empty:
        raise ValueError("No valid 1-minute timestamps are available.")
    data["minute_id"] = np.floor(data["timestamp"] / 60_000).astype("int64")
    data = data.drop_duplicates("minute_id", keep="last")
    data["bucket_id"] = data["minute_id"] // 5
    bars = data.groupby("bucket_id", sort=True).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        minute_count=("minute_id", "nunique"),
    )
    current_time = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if current_time.tzinfo is None:
        current_time = current_time.tz_localize("UTC")
    else:
        current_time = current_time.tz_convert("UTC")
    now_ms = int(current_time.timestamp() * 1000)
    bucket_end_ms = (bars.index.to_numpy(dtype="int64") + 1) * 300_000
    bars = bars[(bars["minute_count"] == 5) & (bucket_end_ms <= now_ms)].copy()
    if bars.empty:
        max_count = int(data.groupby("bucket_id")["minute_id"].nunique().max())
        last_bucket = int(data["bucket_id"].max())
        raise ValueError(
            f"No complete, closed 5-minute candles are available "
            f"(max minute count={max_count}, last bucket={last_bucket}, now={current_time})."
        )
    bars["timestamp"] = (bars.index.to_numpy(dtype="int64") * 300_000).astype("int64")
    return bars.reset_index(drop=True)[
        ["timestamp", "open", "high", "low", "close", "volume"]
    ]

def combine_timeframe_results(fast: dict, slow: dict) -> dict:
    """Combine 1-minute and 5-minute engine outputs conservatively.

    Scores are weighted 40% fast / 60% slow. A directional decision requires
    both individual timeframe ensembles to independently agree on UP or DOWN.
    """
    fast_decision = fast["decision"]
    slow_decision = slow["decision"]
    fast_side = fast_decision if fast_decision in {"UP", "DOWN"} else None
    slow_side = slow_decision if slow_decision in {"UP", "DOWN"} else None
    aligned = fast_side is not None and fast_side == slow_side
    opposing = fast_side is not None and slow_side is not None and fast_side != slow_side
    score = 0.40 * float(fast["ensemble_score"]) + 0.60 * float(slow["ensemble_score"])
    if aligned:
        strength = min(float(fast["signal_strength"]), float(slow["signal_strength"]))
        decision = fast_side if strength >= 22 and abs(score) >= 18 else "NO TRADE"
        alignment = "ALIGNED" if decision in {"UP", "DOWN"} else "ALIGNED · WEAK"
    else:
        strength = min(float(fast["signal_strength"]), float(slow["signal_strength"]))
        strength *= 0.50 if opposing else 0.65
        decision = "NO TRADE"
        alignment = "CONFLICT" if opposing else "NOT CONFIRMED"
    disagreement = bool(fast.get("disagreement") or slow.get("disagreement") or opposing)
    return {
        "decision": decision,
        "ensemble_score": round(score, 1),
        "signal_strength": round(strength, 1),
        "alignment": alignment,
        "disagreement": disagreement,
        "fast_decision": fast_decision,
        "slow_decision": slow_decision,
        "fast_score": round(float(fast["ensemble_score"]), 1),
        "slow_score": round(float(slow["ensemble_score"]), 1),
        "is_probability": False,
    }


def analyze_multi_timeframe(df_1m: pd.DataFrame, now=None) -> dict:
    """Analyze 1-minute candles and closed 5-minute candles as separate layers."""
    fast = analyze_engines(df_1m)
    df_5m = resample_ohlcv_5m(df_1m, now=now)
    slow = analyze_engines(df_5m)
    combined = combine_timeframe_results(fast, slow)
    return {"1m": fast, "5m": slow, "combined": combined, "candles_5m": len(df_5m)}
