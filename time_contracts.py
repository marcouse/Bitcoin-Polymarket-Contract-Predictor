"""Strict UTC timestamp contracts shared by collectors and backtests."""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone


def parse_utc_epoch_seconds(value, *, interval_seconds: int | None = None, field: str = "timestamp") -> int:
    """Parse an offset-aware ISO timestamp with whole-second precision.

    Naive local timestamps and fractional seconds are rejected rather than
    silently interpreted or truncated. Optional interval enforces contract
    boundaries (for example, 300 seconds for BTC 5-minute markets).
    """
    if isinstance(value, datetime):
        parsed = value
    else:
        if value is None or not str(value).strip():
            raise ValueError(f"{field} is empty")
        raw = str(value).strip()
        fractional = re.search(r"[T ]\\d{2}:\\d{2}:\\d{2}\\.(\\d+)", raw)
        if fractional and any(digit != "0" for digit in fractional.group(1)):
            raise ValueError(f"{field} must have whole-second precision")
        try:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} is not a valid ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} must include an explicit UTC offset")
    if parsed.microsecond != 0 or getattr(parsed, "nanosecond", 0) != 0:
        raise ValueError(f"{field} must have whole-second precision")
    epoch = int(parsed.astimezone(timezone.utc).timestamp())
    if interval_seconds is not None and epoch % interval_seconds:
        raise ValueError(f"{field} is not aligned to {interval_seconds}-second UTC boundary")
    return epoch


def parse_epoch_milliseconds(value, *, interval_ms: int = 60_000, field: str = "timestamp") -> int:
    """Validate an integer Unix-millisecond timestamp and expected alignment."""
    if isinstance(value, bool):
        raise ValueError(f"{field} must be Unix milliseconds, not a boolean")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be numeric Unix milliseconds") from exc
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError(f"{field} must be a finite integer number of milliseconds")
    stamp = int(number)
    # Restrict to plausible modern Unix milliseconds, rejecting seconds/ns/us.
    if not 1_000_000_000_000 <= stamp <= 4_000_000_000_000:
        raise ValueError(f"{field} has an implausible Unix-millisecond magnitude")
    if stamp % interval_ms:
        raise ValueError(f"{field} is not aligned to {interval_ms}-millisecond boundary")
    return stamp
