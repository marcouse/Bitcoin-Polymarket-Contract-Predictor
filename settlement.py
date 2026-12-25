"""Proxy 60-second averaging helpers.

This module averages one multi-exchange median observation per second.
It is a proxy calculation, NOT official BRTI and NOT guaranteed to match
Polymarket US settlement. Use contract-specific rules for the exact boundaries.
"""
from __future__ import annotations
from collections import deque
from datetime import datetime, timezone
import time
from .price_aggregator import aggregate_prices

class ProxyWindow:
    def __init__(self, max_points=1200):
        self.points = deque(maxlen=max_points)

    def add_observation(self, timestamp: float, price: float):
        if price and price > 0:
            self.points.append((int(timestamp), float(price)))

    def collect_now(self, min_exchanges=3):
        result = aggregate_prices(min_exchanges=min_exchanges)
        if result["status"] == "ok":
            # Keep at most one sample per UTC second.
            sec = int(time.time())
            if not self.points or self.points[-1][0] != sec:
                self.add_observation(sec, result["median_price"])
        return result

    def average_before_boundary(self, boundary_epoch: int, seconds=60):
        """Average one sample for each second in [boundary-seconds, boundary-1]."""
        by_second = {}
        for ts, px in self.points:
            if boundary_epoch-seconds <= ts < boundary_epoch:
                by_second[ts] = px
        expected = range(boundary_epoch-seconds, boundary_epoch)
        if any(sec not in by_second for sec in expected):
            return {
                "status": "incomplete",
                "received_observations": len(by_second),
                "required_observations": seconds,
                "average": None,
            }
        vals = [by_second[sec] for sec in expected]
        return {
            "status": "complete_proxy",
            "received_observations": seconds,
            "required_observations": seconds,
            "average": round(sum(vals)/seconds, 2),
        }

    @staticmethod
    def compare(opening_average, closing_average):
        if opening_average is None or closing_average is None:
            return "unavailable"
        return "UP" if round(closing_average, 2) >= round(opening_average, 2) else "DOWN"
