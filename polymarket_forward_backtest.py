"""Research-only V4 forward test against resolved Polymarket BTC 5m markets.

The model is trained on Polymarket's resolved Up/Down outcomes, then evaluated
chronologically. Entry prices are the first Data API v2 history observation in
the first minute of each contract; a one-tick adverse execution buffer is applied.
Historical price points are not historical order-book quotes, so this is
a conservative proxy simulation, not proof of executable fills.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from adaptive_learning import run_walk_forward_learning

GAMMA = "https://gamma-api.polymarket.com"
DATA_API = "https://data-api.polymarket.com"
SERIES = "btc-up-or-down-5m"
FIVE_MIN = 300
ONE_MIN = 60


def as_list(value):
    if isinstance(value, str):
        return json.loads(value)
    return value if isinstance(value, list) else []


def fetch_closed_events(days: int, session: requests.Session) -> dict[int, dict]:
    """Fetch resolved events by series, retaining only the requested UTC window."""
    now = int(pd.Timestamp.now(tz="UTC").timestamp())
    cutoff = now - days * 86400
    by_start: dict[int, dict] = {}
    # Gamma's legacy offset endpoint rejects deep offsets (422). Use its
    # documented keyset endpoint and pass next_cursor back as after_cursor.
    page_size = 100
    after_cursor = None
    seen_cursors: set[str] = set()
    pages_fetched = 0
    raw_events = 0
    while True:
        params = {
            "series_slug": SERIES, "closed": "true",
            "limit": page_size, "order": "endDate", "ascending": "false",
        }
        if after_cursor:
            params["after_cursor"] = after_cursor
        response = session.get(
            f"{GAMMA}/events/keyset",
            params=params,
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("events"), list):
            raise RuntimeError("Unexpected Gamma keyset events response.")
        batch = payload["events"]
        if not batch:
            break
        pages_fetched += 1
        raw_events += len(batch)
        for event in batch:
            start_value = event.get("eventStartTime") or event.get("startTime")
            if not start_value:
                continue
            start = int(pd.Timestamp(start_value).timestamp())
            if start < cutoff or start > now:
                continue
            markets = event.get("markets") or []
            if not markets:
                continue
            market = markets[0]
            outcomes = [str(x).lower() for x in as_list(market.get("outcomes"))]
            prices = [float(x) for x in as_list(market.get("outcomePrices"))]
            tokens = [str(x) for x in as_list(market.get("clobTokenIds"))]
            if len(outcomes) != 2 or len(prices) != 2 or len(tokens) != 2:
                continue
            settled = [i for i, p in enumerate(prices) if p >= 0.99]
            if not market.get("closed") or len(settled) != 1:
                continue
            up_index = next((i for i, name in enumerate(outcomes) if name == "up"), None)
            down_index = next((i for i, name in enumerate(outcomes) if name == "down"), None)
            if up_index is None or down_index is None:
                continue
            schedule = market.get("feeSchedule") or {}
            by_start[start] = {
                "start": start,
                "outcome": "UP" if settled[0] == up_index else "DOWN",
                "up_token": tokens[up_index], "down_token": tokens[down_index],
                "fee_rate": float(schedule.get("rate", 0.07)),
                "fee_exponent": float(schedule.get("exponent", 1)),
                "fees_enabled": bool(market.get("feesEnabled", True)),
                "fee_type": market.get("feeType"),
                "min_order_size": float(market.get("orderMinSize") or 5),
                "tick_size": float(market.get("orderPriceMinTickSize") or 0.01),
                "condition_id": market.get("conditionId"),
            }
        next_cursor = payload.get("next_cursor")
        if not next_cursor:
            break
        if not isinstance(next_cursor, str) or next_cursor in seen_cursors:
            raise RuntimeError("Gamma keyset pagination returned an invalid or repeated next_cursor.")
        seen_cursors.add(next_cursor)
        after_cursor = next_cursor
        time.sleep(0.08)
    print(
        f"Polymarket event scan complete: {pages_fetched} pages; "
        f"{raw_events:,} raw events; {len(by_start):,} resolved BTC 5m markets "
        f"within the requested window.",
        flush=True,
    )
    return by_start


def utc_epoch_seconds(values: pd.Series) -> pd.Series:
    """Convert UTC timestamps to Unix seconds independent of pandas datetime resolution."""
    parsed = pd.to_datetime(values, utc=True, errors="raise")
    # Pandas may infer datetime64[s], [ms], or [ns]. Normalize explicitly
    # before extracting integer values so seconds are never divided as ns.
    return parsed.dt.as_unit("s").astype("int64")


def first_entry_price(token_id: str, start: int, session: requests.Session):
    # Data API v2 replaced the retired CLOB /prices-history route.
    # Its contract uses token_id/start/end/bucket_seconds and wraps points in data.
    params = {
        "token_id": str(token_id),
        "start": int(start),
        "end": int(start + ONE_MIN + 1),
        "bucket_seconds": ONE_MIN,
    }
    response = session.get(
        f"{DATA_API}/v2/prices-history", params=params, timeout=20,
    )
    response.raise_for_status()
    payload = response.json()
    history = payload.get("data", []) if isinstance(payload, dict) else []
    candidates = [
        (int(point["timestamp"]), float(point["price"]))
        for point in history
        if isinstance(point, dict)
        and start <= int(point.get("timestamp", -1)) <= start + ONE_MIN
        and 0 < float(point.get("price", 0)) < 1
    ]
    return (min(candidates)[1] if candidates else None), len(history), response.status_code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="backtest-results/predictions.csv")
    parser.add_argument("--days", type=int, default=240)
    parser.add_argument("--output-dir", default="polymarket-results")
    parser.add_argument("--test-fraction", type=float, default=0.5)
    parser.add_argument("--retrain-every", type=int, default=100)
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--stake-usdc", type=float, default=10.0)
    parser.add_argument("--slippage-ticks", type=int, default=1)
    args = parser.parse_args()
    if args.days < 2 or args.stake_usdc <= 0 or args.slippage_ticks < 0:
        raise ValueError("Invalid days, stake, or slippage setting.")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "Bitcoin-Polymarket-Contract-Predictor/1.0"})

    print("Fetching resolved Polymarket BTC 5m events...", flush=True)
    events = fetch_closed_events(args.days, session)
    predictions = pd.read_csv(args.input)
    if "boundary_utc" not in predictions.columns:
        raise ValueError("Prediction input is missing required boundary_utc column.")
    predictions["start_epoch"] = utc_epoch_seconds(predictions["boundary_utc"])
    if (predictions["start_epoch"] % FIVE_MIN != 0).any():
        raise RuntimeError("Prediction timestamps must align to exact five-minute UTC contract boundaries.")
    # Each five-minute contract must map to exactly one feature row. If an
    # upstream CSV contains repeated timestamps, collapse only byte-for-byte
    # equivalent rows; conflicting features/outcomes are an integrity error.
    duplicate_mask = predictions.duplicated("start_epoch", keep=False)
    duplicate_rows = int(duplicate_mask.sum())
    if duplicate_rows:
        compared = predictions.loc[duplicate_mask].drop(columns=["start_epoch"])
        distinct_per_key = predictions.loc[duplicate_mask].groupby("start_epoch").nunique(dropna=False)
        conflicting = distinct_per_key.index[(distinct_per_key > 1).any(axis=1)].tolist()
        if conflicting:
            examples = predictions[predictions["start_epoch"].isin(conflicting)][
                ["start_epoch", "boundary_utc"]
            ].head(10).to_dict("records")
            raise RuntimeError(
                "Conflicting prediction rows share a contract timestamp; refusing "
                f"to guess which row is valid. Examples: {examples}"
            )
        predictions = predictions.drop_duplicates("start_epoch", keep="first").copy()
        print(
            f"Collapsed {duplicate_rows - len(predictions[predictions['start_epoch'].duplicated(keep=False)]):,} "
            "exact duplicate prediction rows after validating identical fields.",
            flush=True,
        )
    event_frame = pd.DataFrame(events.values())
    if event_frame.empty:
        raise RuntimeError("No resolved Polymarket BTC 5m events were returned for the requested window.")
    if event_frame["start"].duplicated().any():
        raise RuntimeError("Gamma returned multiple resolved markets for a contract start; refusing ambiguous join.")
    # Keep exchange-proxy labels separate from the authoritative resolved
    # Polymarket settlement label to avoid pandas' ambiguous outcome_x/y names.
    event_frame = event_frame.rename(columns={"outcome": "market_outcome"})
    joined = predictions.merge(
        event_frame, left_on="start_epoch", right_on="start",
        how="inner", validate="one_to_one",
    ).sort_values("start_epoch").reset_index(drop=True)
    if len(joined) < 1000:
        raise RuntimeError(
            f"Only {len(joined)} resolved Polymarket markets matched model rows; "
            "refusing to report an underpowered or misaligned test."
        )

    # Replace exchange-proxy labels with the actual resolved Polymarket outcome
    # before fitting, so adaptive updates learn the target being traded.
    learning_rows = joined.copy()
    learning_rows["outcome"] = learning_rows["market_outcome"]
    learning_report, scored = run_walk_forward_learning(
        learning_rows, retrain_every=args.retrain_every,
        threshold=args.threshold, test_fraction=args.test_fraction,
    )
    scored = scored.merge(
        joined[["start_epoch", "up_token", "down_token", "fee_rate",
                "fee_exponent", "fees_enabled", "min_order_size",
                "tick_size", "market_outcome"]],
        left_on="row_index", right_index=True, how="left",
    )

    trades = []
    skipped_no_price = 0
    api_errors = 0
    empty_histories = 0
    history_points = 0
    diagnostic_samples = 0
    candidate_count = int(scored["decision"].isin(["UP", "DOWN"]).sum())
    print(
        f"Pricing {candidate_count} candidate trades against Polymarket Data API v2 history "
        "using a 60-second window from each market start...",
        flush=True,
    )
    for row in scored.itertuples(index=False):
        if row.decision not in ("UP", "DOWN"):
            continue
        token = row.up_token if row.decision == "UP" else row.down_token
        try:
            observed, point_count, status_code = first_entry_price(
                token, int(row.start_epoch), session
            )
            history_points += point_count
            if observed is None:
                empty_histories += 1
                if diagnostic_samples < 5:
                    print(
                        "Data API v2 diagnostic: HTTP "
                        f"{status_code}; history_points={point_count}; "
                        f"market_start={int(row.start_epoch)}; "
                        f"token={str(token)[:12]}...",
                        flush=True,
                    )
                    diagnostic_samples += 1
        except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
            observed = None
            api_errors += 1
            if diagnostic_samples < 10:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                body = getattr(getattr(exc, "response", None), "text", "")
                print(
                    "Data API v2 diagnostic error: "
                    f"type={type(exc).__name__}; status={status}; "
                    f"message={str(exc)[:240]}; body={body[:240]}",
                    flush=True,
                )
                diagnostic_samples += 1
        if observed is None:
            skipped_no_price += 1
            if (skipped_no_price + len(trades)) % 100 == 0:
                print(
                    f"Pricing progress: candidates={len(trades) + skipped_no_price}/"
                    f"{candidate_count}; priced={len(trades)}; "
                    f"empty_history={empty_histories}; api_errors={api_errors}; "
                    f"history_points={history_points}",
                    flush=True,
                )
            continue
        tick = float(row.tick_size)
        entry = min(0.99, observed + args.slippage_ticks * tick)
        if entry <= 0 or entry >= 1:
            skipped_no_price += 1
            continue
        shares = args.stake_usdc / entry
        if shares < float(row.min_order_size):
            skipped_no_price += 1
            continue
        won = row.decision == row.market_outcome
        gross_pnl = shares * (1.0 - entry) if won else -args.stake_usdc
        fee = (
            round(shares * float(row.fee_rate) * entry * ((1.0 - entry) ** float(row.fee_exponent)), 5)
            if bool(row.fees_enabled) else 0.0
        )
        trades.append({
            "row_index": int(row.row_index), "boundary_utc": row.boundary_utc,
            "decision": row.decision, "outcome": row.market_outcome,
            "observed_price": observed, "assumed_entry_price": entry,
            "stake_usdc": args.stake_usdc, "shares": shares,
            "fee_usdc": fee, "gross_pnl_usdc": gross_pnl,
            "net_pnl_usdc": gross_pnl - fee, "won": bool(won),
        })
        if len(trades) % 250 == 0:
            print(f"Priced {len(trades)} candidate trades...", flush=True)
        time.sleep(0.025)

    trade_frame = pd.DataFrame(trades)
    print(
        "Data API v2 pricing diagnostics: "
        f"candidates={candidate_count}; priced={len(trade_frame)}; "
        f"empty_history={empty_histories}; api_errors={api_errors}; "
        f"history_points={history_points}; skipped={skipped_no_price}",
        flush=True,
    )
    if trade_frame.empty:
        raise RuntimeError(
            "No candidate trades had usable Polymarket entry-price history; "
            f"Data API v2 diagnostics: candidates={candidate_count}, "
            f"empty_history={empty_histories}, api_errors={api_errors}, "
            f"history_points={history_points}. See preceding sample responses."
        )
    total_staked = float(trade_frame["stake_usdc"].sum())
    net = float(trade_frame["net_pnl_usdc"].sum())
    report = {
        "market_series": SERIES,
        "market_data_source": "Polymarket Gamma resolved events + Data API v2 token price history",
        "settlement_source": "Resolved Polymarket Up/Down outcome prices",
        "training": learning_report,
        "matched_resolved_markets": int(len(joined)),
        "candidate_signals": int(scored["decision"].isin(["UP", "DOWN"]).sum()),
        "priced_trades": int(len(trade_frame)),
        "skipped_missing_entry_price_or_constraints": int(skipped_no_price),
        "stake_usdc_per_trade": args.stake_usdc,
        "slippage_ticks": args.slippage_ticks,
        "execution_assumption": "First Data API v2 price-history observation in first 60 seconds after market start plus adverse tick buffer; not historical ask/order-book depth and not a guaranteed fill.",
        "fee_assumption": "Per-market Gamma feeSchedule rate/exponent where present; taker fee formula shares * rate * p * (1-p)^exponent; feesEnabled false means zero.",
        "trades_won": int(trade_frame["won"].sum()),
        "trade_win_rate_pct": round(float(trade_frame["won"].mean() * 100), 2),
        "total_staked_usdc": round(total_staked, 4),
        "total_fees_usdc": round(float(trade_frame["fee_usdc"].sum()), 4),
        "gross_pnl_usdc": round(float(trade_frame["gross_pnl_usdc"].sum()), 4),
        "net_pnl_usdc": round(net, 4),
        "net_return_on_staked_pct": round(net / total_staked * 100, 3) if total_staked else None,
        "data_limitations": [
            "Polymarket historical price points are not historical bid/ask quotes or order-book depth.",
            "The one-tick adverse buffer is a modeled execution penalty, not a reconstructed fill.",
            "Markets without a resolved outcome or usable entry price are excluded.",
            "This is a research simulation only; no orders are placed.",
        ],
    }
    (out / "polymarket_report.json").write_text(json.dumps(report, indent=2))
    trade_frame.to_csv(out / "polymarket_trades.csv", index=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()