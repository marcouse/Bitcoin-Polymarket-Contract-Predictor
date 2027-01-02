import unittest
from unittest.mock import patch
from v8_casper_collector import _headline_score, fetch_derivatives

class CasperCollectorTests(unittest.TestCase):
    def test_keyword_score_is_transparent_and_bounded(self):
        items=[{"title":"Bitcoin adoption approval and inflows rise"}]
        self.assertEqual(_headline_score(items),1.0)
        self.assertIsNone(_headline_score([{"title":"Bitcoin price update"}]))
    @patch("v8_casper_collector._get_json")
    def test_public_derivatives_are_timestamped_and_fail_soft(self,mock):
        mock.side_effect=[
            {"lastFundingRate":"0.0001"},
            [{"sumOpenInterest":"100","timestamp":1000000},
             {"sumOpenInterest":"101","timestamp":1300000}],
        ]
        result=fetch_derivatives(now=1300)
        self.assertAlmostEqual(result["funding_rate_bps"],1.0)
        self.assertAlmostEqual(result["open_interest_change_pct"],1.0)
        self.assertEqual(result["open_interest_observed_at"],1300)
if __name__=="__main__": unittest.main()
