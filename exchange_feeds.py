"""Fetch best-effort public BTC/USD prices from multiple exchanges.

No API keys or account credentials are required. These are exchange spot prices,
NOT the CF Benchmarks BRTI settlement index.
"""
from __future__ import annotations
import time
import requests

TIMEOUT = 5
HEADERS = {"User-Agent": "BTC-Prediction-Lab/0.5"}

SOURCES = {
    "coinbase": "https://api.exchange.coinbase.com/products/BTC-USD/ticker",
    "kraken": "https://api.kraken.com/0/public/Ticker?pair=XBTUSD",
    "gemini": "https://api.gemini.com/v1/pubticker/btcusd",
    "bitstamp": "https://www.bitstamp.net/api/v2/ticker/btcusd/",
}

def _get(url):
    r = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()

def fetch_prices():
    """Return one latest trade price per responding exchange."""
    results = {}
    errors = {}
    now = time.time()

    # Coinbase
    try:
        d = _get(SOURCES["coinbase"])
        results["coinbase"] = {"price": float(d["price"]), "received_at": now}
    except Exception as e:
        errors["coinbase"] = str(e)

    # Kraken
    try:
        d = _get(SOURCES["kraken"])
        result = d.get("result", {})
        ticker = next(iter(result.values()))
        results["kraken"] = {"price": float(ticker["c"][0]), "received_at": now}
    except Exception as e:
        errors["kraken"] = str(e)

    # Gemini
    try:
        d = _get(SOURCES["gemini"])
        results["gemini"] = {"price": float(d["last"]), "received_at": now}
    except Exception as e:
        errors["gemini"] = str(e)

    # Bitstamp
    try:
        d = _get(SOURCES["bitstamp"])
        results["bitstamp"] = {"price": float(d["last"]), "received_at": now}
    except Exception as e:
        errors["bitstamp"] = str(e)

    return {"prices": results, "errors": errors, "fetched_at": now}
