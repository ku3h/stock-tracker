"""What someone could send the API. Nothing here touches the network."""
import json
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as stock_app  # noqa: E402


def strict_json(response):
    """The body as JSON, refusing NaN and Infinity: Python writes them, but they aren't JSON and browsers reject them."""
    def refuse(constant):
        raise ValueError(f"{constant} in the response")
    return json.loads(response.get_data(as_text=True), parse_constant=refuse)


class Tickers(unittest.TestCase):
    """Whatever arrives as a ticker went straight into Yahoo's URL and the news search."""

    def setUp(self):
        self.client = stock_app.app.test_client()

    def test_refuses_what_cant_be_a_ticker(self):
        bad = ["../../v1/finance", "AAPL/../MSFT", "AA PL", "AAPL?x=1", "AAPL&ticker=TSLA", "A" * 16, "A" * 5000,
               "AAPL\x00", "AAPL\n", "<script>", "ÄPPL", "ﬀ", "-AAPL", ".", "%2e%2e"]
        with mock.patch.object(stock_app, "get_stock_summary") as fetch:
            for ticker in bad:
                with self.subTest(ticker=ticker):
                    response = self.client.get("/stock", query_string={"ticker": ticker})
                    self.assertEqual(response.status_code, 400)
                    self.assertIn("ticker", strict_json(response)["error"].lower())
                    response = self.client.get("/stock/compare", query_string={"ticker1": "AAPL", "ticker2": ticker})
                    self.assertEqual(response.status_code, 400)
        fetch.assert_not_called()

    def test_takes_real_ticker_shapes(self):
        def fake(ticker, company):
            return {"ticker": ticker, "current_price": 1.0}

        cases = {"aapl": "AAPL", " aapl ": "AAPL", "brk-b": "BRK-B", "BRK.B": "BRK.B", "^gspc": "^GSPC",
                 "EURUSD=X": "EURUSD=X", "BTC-USD": "BTC-USD", "F": "F"}
        with mock.patch.object(stock_app, "get_stock_summary", side_effect=fake) as fetch:
            for given, used in cases.items():
                with self.subTest(ticker=given):
                    response = self.client.get("/stock", query_string={"ticker": given})
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(fetch.call_args.args[0], used)


if __name__ == "__main__":
    unittest.main()
