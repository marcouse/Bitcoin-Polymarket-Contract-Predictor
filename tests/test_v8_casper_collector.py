import unittest
from unittest.mock import patch
from v8_casper_collector import _headline_score, fetch_derivatives, fetch_news

class FakeResponse:
    def __init__(self,payload=None,content=None): self.payload=payload; self.content=content
    def raise_for_status(self): return None
    def json(self): return self.payload

class CasperCollectorTests(unittest.TestCase):
    def test_keyword_score_is_transparent_and_recent_only(self):
        items=[{"title":"Bitcoin adoption approval and inflows rise","published_at":1999}]
        self.assertEqual(_headline_score(items,now=2000),1.0)
        self.assertIsNone(_headline_score([{"title":"Bitcoin price update","published_at":1999}],now=2000))
        self.assertIsNone(_headline_score(items,now=30000))
    @patch("v8_casper_collector.requests.post")
    def test_hyperliquid_public_derivatives_include_funding_and_open_interest(self,mock):
        mock.return_value=FakeResponse([
            {"universe":[{"name":"BTC"},{"name":"ETH"}]},
            [{"funding":"0.0001","openInterest":"10","markPx":"100"},
             {"funding":"0","openInterest":"2","markPx":"50"}]
        ])
        result=fetch_derivatives(now=1300)
        self.assertAlmostEqual(result["funding_rate_bps"],1.0)
        self.assertAlmostEqual(result["open_interest_usd"],1000.0)
        self.assertEqual(result["open_interest_observed_at"],1300)
    @patch("v8_casper_collector.requests.get")
    def test_rss_parser_collects_recent_published_headlines(self,mock):
        xml=b'<rss><channel><item><title>Bitcoin adoption approval</title><link>https://example.com/a</link><pubDate>Thu, 01 Jan 1970 00:33:19 GMT</pubDate></item></channel></rss>'
        mock.return_value=FakeResponse(content=xml)
        items,errors=fetch_news(now=2000,hours=1)
        self.assertEqual(len(items),1)
        self.assertEqual(items[0]["source"],"coindesk")
        self.assertEqual(errors,{})
if __name__=="__main__": unittest.main()
