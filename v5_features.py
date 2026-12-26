"""Expanded point-in-time OHLCV features for the V5 BTC 5-minute experiment."""
from __future__ import annotations
import numpy as np
import pandas as pd

_BASE_FEATURES = [
    "return_1m_bps", "return_2m_bps", "return_3m_bps", "return_5m_bps",
    "return_10m_bps", "return_15m_bps", "return_30m_bps", "return_60m_bps",
    "ema9_21_pct", "ema21_50_pct", "ema21_slope_pct", "ema50_slope_pct",
    "rsi_7", "rsi_14", "macd_atr", "atr_pct", "relative_volume",
    "volume_zscore", "body_to_range", "upper_wick_to_range",
    "lower_wick_to_range", "close_location", "range_position_20",
    "range_position_60", "efficiency_10", "efficiency_20", "efficiency_30",
    "rv_5_pct", "rv_15_pct", "rv_30_pct", "rv_60_pct",
    "volatility_ratio_5_30", "return_5m_vol_scaled",
    "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
]
# Prefix every new feature so the legacy V4 columns remain byte-for-byte unchanged.
V5_FEATURE_COLUMNS = [f"v5_{name}" for name in _BASE_FEATURES]


def _rsi(close: pd.Series, period: int) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    if float(loss.iloc[-1]) <= 1e-12:
        return 100.0 if float(gain.iloc[-1]) > 1e-12 else 50.0
    ratio = float(gain.iloc[-1]) / float(loss.iloc[-1])
    return float(100 - 100 / (1 + ratio))


def _efficiency(close: pd.Series, period: int) -> float:
    path = float(close.diff().abs().tail(period).sum())
    return float(abs(close.iloc[-1] - close.iloc[-period - 1]) / path) if path > 1e-12 else 0.0


def extract_v5_features(history: pd.DataFrame) -> dict[str, float]:
    """Use only completed OHLCV candles supplied by the caller."""
    required = {"open", "high", "low", "close", "volume"}
    missing = required.difference(history.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {', '.join(sorted(missing))}")
    d = history[["open", "high", "low", "close", "volume"]].astype(float).dropna()
    if len(d) < 70 or not np.isfinite(d.to_numpy()).all():
        raise ValueError("At least 70 finite completed candles are required.")
    o, h, l, c, v = (d[k] for k in ("open", "high", "low", "close", "volume"))
    if (d[["open", "high", "low", "close"]] <= 0).any().any() or (v < 0).any():
        raise ValueError("Prices must be positive and volume non-negative.")
    if (h < d[["open", "close"]].max(axis=1)).any() or (l > d[["open", "close"]].min(axis=1)).any():
        raise ValueError("Invalid OHLC candle range.")

    def ret(period: int) -> float:
        return float((c.iloc[-1] / c.iloc[-period - 1] - 1.0) * 10_000)

    ema9, ema21, ema50 = (c.ewm(span=n, adjust=False).mean() for n in (9, 21, 50))
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    previous = c.shift(1)
    true_range = pd.concat([(h-l), (h-previous).abs(), (l-previous).abs()], axis=1).max(axis=1)
    atr = true_range.ewm(alpha=1/14, adjust=False).mean()
    log_returns = np.log(c).diff()
    rv = {n: float(log_returns.tail(n).std(ddof=0) * np.sqrt(5) * 100) for n in (5, 15, 30, 60)}
    candle_range = max(float(h.iloc[-1] - l.iloc[-1]), 1e-12)
    volume_mean, volume_std = float(v.tail(30).mean()), float(v.tail(30).std(ddof=0))
    range20 = max(float(h.tail(20).max() - l.tail(20).min()), 1e-12)
    range60 = max(float(h.tail(60).max() - l.tail(60).min()), 1e-12)
    ret5 = ret(5)

    if "timestamp" in history.columns:
        stamp = pd.to_datetime(int(pd.to_numeric(history["timestamp"].iloc[-1])), unit="ms", utc=True)
        hour_angle = 2 * np.pi * (stamp.hour + stamp.minute / 60) / 24
        weekday_angle = 2 * np.pi * stamp.dayofweek / 7
    else:
        hour_angle = weekday_angle = 0.0

    raw = {
        "return_1m_bps": ret(1), "return_2m_bps": ret(2),
        "return_3m_bps": ret(3), "return_5m_bps": ret5,
        "return_10m_bps": ret(10), "return_15m_bps": ret(15),
        "return_30m_bps": ret(30), "return_60m_bps": ret(60),
        "ema9_21_pct": float((ema9.iloc[-1] / ema21.iloc[-1] - 1) * 100),
        "ema21_50_pct": float((ema21.iloc[-1] / ema50.iloc[-1] - 1) * 100),
        "ema21_slope_pct": float((ema21.iloc[-1] / ema21.iloc[-6] - 1) * 100),
        "ema50_slope_pct": float((ema50.iloc[-1] / ema50.iloc[-16] - 1) * 100),
        "rsi_7": _rsi(c, 7), "rsi_14": _rsi(c, 14),
        "macd_atr": float((macd.iloc[-1] - signal.iloc[-1]) / max(float(atr.iloc[-1]), 1e-12)),
        "atr_pct": float(atr.iloc[-1] / c.iloc[-1] * 100),
        "relative_volume": float(v.iloc[-1] / max(volume_mean, 1e-12)),
        "volume_zscore": float((v.iloc[-1] - volume_mean) / max(volume_std, 1e-12)),
        "body_to_range": float((c.iloc[-1] - o.iloc[-1]) / candle_range),
        "upper_wick_to_range": float((h.iloc[-1] - max(o.iloc[-1], c.iloc[-1])) / candle_range),
        "lower_wick_to_range": float((min(o.iloc[-1], c.iloc[-1]) - l.iloc[-1]) / candle_range),
        "close_location": float((c.iloc[-1] - l.iloc[-1]) / candle_range),
        "range_position_20": float((c.iloc[-1] - l.tail(20).min()) / range20),
        "range_position_60": float((c.iloc[-1] - l.tail(60).min()) / range60),
        "efficiency_10": _efficiency(c, 10), "efficiency_20": _efficiency(c, 20),
        "efficiency_30": _efficiency(c, 30),
        "rv_5_pct": rv[5], "rv_15_pct": rv[15], "rv_30_pct": rv[30], "rv_60_pct": rv[60],
        "volatility_ratio_5_30": rv[5] / max(rv[30], 1e-9),
        "return_5m_vol_scaled": ret5 / max(rv[5] * 100, 1e-6),
        "hour_sin": float(np.sin(hour_angle)), "hour_cos": float(np.cos(hour_angle)),
        "weekday_sin": float(np.sin(weekday_angle)), "weekday_cos": float(np.cos(weekday_angle)),
    }
    features = {f"v5_{key}": float(value) for key, value in raw.items()}
    if set(features) != set(V5_FEATURE_COLUMNS):
        raise RuntimeError("V5 feature definition and output are inconsistent.")
    if not np.isfinite(list(features.values())).all():
        raise ValueError("V5 feature extraction produced non-finite values.")
    return features
