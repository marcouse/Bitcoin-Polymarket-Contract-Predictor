import unittest

from unittest.mock import Mock

import pandas as pd

from polymarket_forward_backtest import fetch_closed_events, first_entry_price, utc_epoch_seconds


class PolymarketTimestampTests(unittest.TestCase):
    def test_five_minute_boundaries_remain_distinct_unix_seconds(self):
        boundaries = pd.Series([
            "2026-04-30T14:25:00+00:00",
            "2026-04-30T14:30:00+00:00",
            "2026-04-30T14:35:00+00:00",
        ])
        epochs = utc_epoch_seconds(boundaries)

        self.assertEqual(epochs.tolist(), [
            1777559100,
            1777559400,
            1777559700,
        ])
        self.assertEqual(epochs.diff().dropna().tolist(), [300, 300])
        self.assertEqual(epochs.nunique(), 3)

    def test_event_fetch_uses_keyset_cursor_across_pages(self):
        starts = pd.date_range(
            pd.Timestamp.now(tz="UTC").floor("5min") - pd.Timedelta(days=30),
            periods=205,
            freq="5min",
        )
        events = []
        for i, start in enumerate(starts):
            events.append({
                "eventStartTime": start.isoformat(),
                "markets": [{
                    "closed": True,
                    "outcomes": '["Up", "Down"]',
                    "outcomePrices": '["1", "0"]',
                    "clobTokenIds": f'["up-{i}", "down-{i}"]',
                    "feeSchedule": {"rate": 0.07, "exponent": 1},
                    "feesEnabled": True,
                    "orderMinSize": 5,
                    "orderPriceMinTickSize": 0.01,
                    "conditionId": f"condition-{i}",
                }],
            })

        session = Mock()
        cursors = ["cursor-page-2", "cursor-page-3", None]
        def get(url, params, timeout):
            self.assertTrue(url.endswith("/events/keyset"))
            response = Mock()
            page = len([call for call in session.get.call_args_list])
            start = (page - 1) * 100
            response.json.return_value = {
                "events": events[start:start + 100],
                "next_cursor": cursors[page - 1],
            }
            return response
        session.get.side_effect = get

        result = fetch_closed_events(240, session)

        self.assertEqual(len(result), 205)
        self.assertEqual(session.get.call_count, 3)
        calls = session.get.call_args_list
        self.assertNotIn("after_cursor", calls[0].kwargs["params"])
        self.assertEqual(calls[1].kwargs["params"]["after_cursor"], "cursor-page-2")
        self.assertEqual(calls[2].kwargs["params"]["after_cursor"], "cursor-page-3")
        self.assertIn(int(starts[204].timestamp()), result)

    def test_event_fetch_rejects_repeated_keyset_cursor(self):
        start = pd.Timestamp("2026-04-30T14:25:00Z")
        event = {
            "eventStartTime": start.isoformat(),
            "markets": [{
                "closed": True,
                "outcomes": '["Up", "Down"]',
                "outcomePrices": '["1", "0"]',
                "clobTokenIds": '["up", "down"]',
                "feeSchedule": {"rate": 0.07, "exponent": 1},
                "feesEnabled": True,
                "orderMinSize": 5,
                "orderPriceMinTickSize": 0.01,
                "conditionId": "condition",
            }],
        }
        session = Mock()
        first = Mock()
        first.json.return_value = {"events": [event], "next_cursor": "same"}
        second = Mock()
        second.json.return_value = {"events": [event], "next_cursor": "same"}
        session.get.side_effect = [first, second]

        with self.assertRaisesRegex(RuntimeError, "repeated next_cursor"):
            fetch_closed_events(240, session)
        self.assertEqual(session.get.call_count, 2)

    def test_entry_price_uses_first_matching_v2_trade_print(self):
        session = Mock()
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "data": [
                {"timestamp": 1777559120, "price": 0.44, "token_id": "token-123", "side": "BUY"},
                {"timestamp": 1777559105, "price": 0.42, "token_id": "token-123", "side": "BUY"},
                {"timestamp": 1777559102, "price": 0.31, "token_id": "other-token", "side": "BUY"},
                {"timestamp": 1777559103, "price": 0.20, "token_id": "token-123", "side": "SELL"},
            ],
            "pagination": {"has_more": False, "next_cursor": None},
        }
        session.get.return_value = response

        price, row_count, status = first_entry_price(
            "condition-123", "token-123", 1777559100, session
        )

        self.assertEqual(price, 0.42)
        self.assertEqual(row_count, 4)
        self.assertEqual(status, 200)
        args = session.get.call_args
        self.assertEqual(args.args[0], "https://data-api.polymarket.com/v2/trades")
        self.assertEqual(args.kwargs["params"], {
            "condition": "condition-123",
            "limit": 1000,
        })

    def test_entry_price_pages_until_trade_feed_passes_opening_window(self):
        session = Mock()
        newest = Mock()
        newest.status_code = 200
        newest.json.return_value = {
            "data": [
                {"timestamp": 1777559130, "price": 0.46, "token_id": "token-123", "side": "BUY"},
            ],
            "pagination": {"has_more": True, "next_cursor": "older-page"},
        }
        older = Mock()
        older.status_code = 200
        older.json.return_value = {
            "data": [
                {"timestamp": 1777559099, "price": 0.40, "token_id": "token-123", "side": "BUY"},
            ],
            "pagination": {"has_more": False, "next_cursor": None},
        }
        session.get.side_effect = [newest, older]

        price, row_count, status = first_entry_price(
            "condition-123", "token-123", 1777559100, session
        )

        self.assertEqual(price, 0.46)
        self.assertEqual(row_count, 2)
        self.assertEqual(status, 200)
        self.assertEqual(session.get.call_count, 2)
        self.assertEqual(session.get.call_args_list[1].kwargs["params"]["cursor"], "older-page")

    def test_non_utc_offsets_normalize_to_same_epoch(self):
        boundaries = pd.Series([
            "2026-04-30T14:25:00+00:00",
            "2026-04-30T10:25:00-04:00",
        ])
        epochs = utc_epoch_seconds(boundaries)
        self.assertEqual(epochs.nunique(), 1)
        self.assertEqual(int(epochs.iloc[0]), 1777559100)


if __name__ == "__main__":
    unittest.main()
