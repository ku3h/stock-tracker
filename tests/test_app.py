"""Tests for the Flask endpoints. The data fetching is replaced, so nothing here touches the network."""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as stock_app  # noqa: E402


def fake_summary(ticker, company_name):
    """Stands in for get_stock_summary and remembers which company the news search would use."""
    return {"ticker": ticker, "company_searched": company_name, "current_price": 100.0}


class StockEndpoint(unittest.TestCase):
    def setUp(self):
        self.client = stock_app.app.test_client()

    def test_needs_a_ticker(self):
        response = self.client.get("/stock")
        self.assertEqual(response.status_code, 400)

    def test_takes_lowercase_and_searches_news_by_company_name(self):
        with mock.patch.object(stock_app, "get_stock_summary", side_effect=fake_summary) as fetch:
            response = self.client.get("/stock?ticker=aapl")
        self.assertEqual(response.status_code, 200)
        fetch.assert_called_once_with("AAPL", "Apple")
        self.assertIn("iPhone", response.get_json()["description"])

    def test_unlisted_ticker_is_searched_by_its_symbol(self):
        with mock.patch.object(stock_app, "get_stock_summary", side_effect=fake_summary) as fetch:
            response = self.client.get("/stock?ticker=ZZZZ")
        self.assertEqual(response.status_code, 200)
        fetch.assert_called_once_with("ZZZZ", "ZZZZ")

    def test_unknown_ticker_suggests_close_matches(self):
        with mock.patch.object(stock_app, "get_stock_summary", return_value=None):
            response = self.client.get("/stock?ticker=APPL")
        self.assertEqual(response.status_code, 404)
        self.assertIn("AAPL", response.get_json()["did_you_mean"])


class CompareEndpoint(unittest.TestCase):
    def setUp(self):
        self.client = stock_app.app.test_client()

    def test_needs_both_tickers(self):
        response = self.client.get("/stock/compare?ticker1=AAPL")
        self.assertEqual(response.status_code, 400)

    def test_searches_news_by_company_name(self):
        with mock.patch.object(stock_app, "get_stock_summary", side_effect=fake_summary) as fetch:
            response = self.client.get("/stock/compare?ticker1=aapl&ticker2=TSLA")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(fetch.call_args_list, [mock.call("AAPL", "Apple"), mock.call("TSLA", "Tesla")])
        body = response.get_json()
        self.assertEqual(set(body), {"AAPL", "TSLA"})
        self.assertIn("electric", body["TSLA"]["description"])

    def test_names_the_ticker_without_data(self):
        def only_apple(ticker, company_name):
            return fake_summary(ticker, company_name) if ticker == "AAPL" else None

        with mock.patch.object(stock_app, "get_stock_summary", side_effect=only_apple):
            response = self.client.get("/stock/compare?ticker1=AAPL&ticker2=QQQQQ")
        self.assertEqual(response.status_code, 404)
        self.assertIn("QQQQQ", response.get_json()["error"])


class TickersEndpoint(unittest.TestCase):
    def test_lists_every_ticker_with_a_description(self):
        response = stock_app.app.test_client().get("/stock/tickers")
        tickers = response.get_json()["supported_tickers"]
        self.assertEqual(len(tickers), len(stock_app.TICKER_INFO))
        self.assertTrue(all(tickers.values()))


if __name__ == "__main__":
    unittest.main()
