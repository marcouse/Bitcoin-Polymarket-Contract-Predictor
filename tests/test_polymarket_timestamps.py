import unittest

from unittest.mock import Mock

import pandas as pd

from polymarket_forward_backtest import fetch_closed_events, utc_epoch_seconds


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

    def test_event_fetch_paginates_past_a_100_event_server_page(self):
        starts = pd.date_range("2026-04-30T14:25:00Z", periods=101, freq="5min")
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
        def get(_url, params, timeout):
            response = Mock()
            offset = params["offset"]
            response.json.return_value = events[offset:offset + params["limit"]]
            return response
        session.get.side_effect = get

        result = fetch_closed_events(240, session)

        self.assertEqual(len(result), 101)
        self.assertEqual(session.get.call_count, 2)
        self.assertIn(int(starts[100].timestamp()), result)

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
