"""What someone could send the API, and what Yahoo Finance could send back. Nothing here touches the network."""
import json
import os
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as stock_app  # noqa: E402
import model  # noqa: E402


def strict_json(response):
    """The body as JSON, refusing NaN and Infinity: Python writes them, but they aren't JSON and browsers reject them."""
    def refuse(constant):
        raise ValueError(f"{constant} in the response")
    return json.loads(response.get_data(as_text=True), parse_constant=refuse)


def history(closes, last_open=None):
    """A table shaped like yfinance's history(), one row per trading day."""
    closes = np.asarray(closes, dtype=float)
    days = pd.bdate_range("2026-01-02", periods=len(closes))
    table = pd.DataFrame({"Open": closes - 1, "High": closes + 2, "Low": closes - 2, "Close": closes,
                          "Volume": 1000}, index=days)
    if last_open is not None:
        table.iloc[-1, table.columns.get_loc("Open")] = last_open
    return table


NO_NEWS = {"articles": []}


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


class WhatYahooSendsBack(unittest.TestCase):
    """Yahoo leaves a price blank (NaN) for some days, and sometimes isn't there at all."""

    def setUp(self):
        self.client = stock_app.app.test_client()

    def ask(self, table=None, error=None):
        with mock.patch.object(model.yf, "Ticker") as ticker, \
                mock.patch.object(model.newsapi, "get_everything", return_value=NO_NEWS):
            if error:
                ticker.return_value.history.side_effect = error
            else:
                ticker.return_value.history.return_value = table
            return self.client.get("/stock?ticker=AAPL")

    def test_blank_prices_are_skipped_not_a_crash(self):
        closes = list(np.linspace(100, 130, 60))
        closes[20] = float("nan")  # a blank close in the middle used to stop the trend line with an error
        response = self.ask(history(closes, last_open=float("nan")))
        self.assertEqual(response.status_code, 200)
        body = strict_json(response)
        self.assertIsNone(body["open_price"])  # unknown, so null rather than NaN
        self.assertEqual(len(body["7_day_predictions"]), 7)
        self.assertNotIn(None, body["historical_closes"])

    def test_no_usable_prices_means_no_data(self):
        response = self.ask(history([float("nan")] * 30))
        self.assertEqual(response.status_code, 404)
        strict_json(response)

    def test_yahoo_unreachable_is_a_clear_error(self):
        response = self.ask(error=ConnectionError("Max retries exceeded with url: /v8/finance/chart/AAPL"))
        self.assertEqual(response.status_code, 502)
        body = strict_json(response)
        self.assertIn("Yahoo Finance", body["error"])
        self.assertNotIn("Max retries", body["error"])  # what went wrong inside stays in the server's log


class Errors(unittest.TestCase):
    """Every answer is JSON, including the ones nobody planned for, and none of them show the code's insides."""

    def setUp(self):
        self.client = stock_app.app.test_client()

    def test_an_unexpected_error_is_json_without_details(self):
        with mock.patch.object(stock_app, "get_stock_summary", side_effect=RuntimeError("database password is x")), \
                self.assertLogs(stock_app.app.logger, level="ERROR"):
            response = self.client.get("/stock?ticker=AAPL")
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("password", response.get_data(as_text=True))
        self.assertIn("error", strict_json(response))

    def test_an_unknown_page_is_json(self):
        response = self.client.get("/nothing-here")
        self.assertEqual(response.status_code, 404)
        self.assertIn("error", strict_json(response))


if __name__ == "__main__":
    unittest.main()
