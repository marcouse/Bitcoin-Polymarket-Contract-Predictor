"""Robust aggregation for free exchange spot prices."""
from __future__ import annotations
import statistics
from .exchange_feeds import fetch_prices

def aggregate_prices(min_exchanges: int = 3):
    data = fetch_prices()
    prices = {
        name: item["price"]
        for name, item in data["prices"].items()
        if item["price"] > 0
    }
    values = list(prices.values())
    if len(values) < min_exchanges:
        return {
            "status": "insufficient_feeds",
            "valid_exchange_count": len(values),
            "required_exchange_count": min_exchanges,
            "exchange_prices": prices,
            "median_price": None,
            "mean_price": None,
            "spread_bps": None,
            "errors": data["errors"],
        }

    median = statistics.median(values)
    mean = statistics.mean(values)
    spread_bps = ((max(values) - min(values)) / median) * 10000 if median else None

    return {
        "status": "ok",
        "valid_exchange_count": len(values),
        "exchange_prices": prices,
        "median_price": median,
        "mean_price": mean,
        "spread_bps": spread_bps,
        "errors": data["errors"],
    }
