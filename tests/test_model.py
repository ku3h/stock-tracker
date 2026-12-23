"""Tests for the prediction and sentiment code, with Yahoo Finance and NewsAPI swapped out."""
import os
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import model  # noqa: E402


def prices(closes):
    """A price table shaped like yfinance's history(): one row per trading day."""
    closes = np.asarray(closes, dtype=float)
    days = pd.bdate_range("2026-01-02", periods=len(closes))
    return pd.DataFrame({"Open": closes - 1, "High": closes + 2, "Low": closes - 2, "Close": closes,
                         "Volume": 1000}, index=days)


class StockData(unittest.TestCase):
    def test_no_rows_means_no_data(self):
        with mock.patch.object(model.yf, "Ticker") as ticker:
            ticker.return_value.history.return_value = pd.DataFrame()
            self.assertIsNone(model.get_stock_data("ZZZZ"))

    def test_rounds_closes_to_cents(self):
        with mock.patch.object(model.yf, "Ticker") as ticker:
            ticker.return_value.history.return_value = prices([101.234, 102.346])
            self.assertEqual(model.get_stock_data("AAPL")["Close"].tolist(), [101.23, 102.35])


class PredictPrice(unittest.TestCase):
    def test_extends_a_straight_line(self):
        closes = 100 + 0.5 * np.arange(60)  # the last close is 129.50
        self.assertEqual(model.predict_price(prices(closes)), [130.0, 130.5, 131.0, 131.5, 132.0, 132.5, 133.0])

    def test_positive_news_nudges_the_prediction_up(self):
        # A sentiment score of 0.5 adds 0.15%: 200 * 1.0015 = 200.30
        self.assertEqual(model.predict_price(prices(np.full(30, 200.0)), sentiment_score=0.5), [200.3] * 7)

    def test_predicts_without_warnings(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model.predict_price(prices(np.linspace(50, 60, 40)))


class NewsSentiment(unittest.TestCase):
    def search(self, titles):
        found = {"articles": [{"title": title} for title in titles]}
        with mock.patch.object(model.newsapi, "get_everything", return_value=found) as get_everything:
            result = model.get_news_sentiment("Apple")
        self.assertEqual(get_everything.call_args.kwargs["q"], "Apple")
        return result

    def test_good_news_is_positive(self):
        result = self.search(["Apple posts a great quarter", "A wonderful week for Apple shares"])
        self.assertEqual(result["sentiment_label"], "POSITIVE")
        self.assertGreater(result["sentiment_score"], 0.05)

    def test_bad_news_is_negative(self):
        result = self.search(["Apple has a terrible quarter", "An awful week for Apple shares"])
        self.assertEqual(result["sentiment_label"], "NEGATIVE")
        self.assertLess(result["sentiment_score"], -0.05)

    def test_keeps_five_headlines_and_skips_missing_titles(self):
        result = self.search([None] + [f"Apple headline {n}" for n in range(8)])
        self.assertEqual(result["recent_headlines"], [f"Apple headline {n}" for n in range(5)])

    def test_a_failed_search_counts_as_neutral(self):
        with mock.patch.object(model.newsapi, "get_everything", side_effect=RuntimeError("rate limited")), \
                mock.patch("builtins.print"):
            result = model.get_news_sentiment("Apple")
        self.assertEqual(result, {"sentiment_label": "NEUTRAL", "sentiment_score": 0.0, "recent_headlines": []})


class StockSummary(unittest.TestCase):
    def test_puts_prices_prediction_and_news_together(self):
        news = {"sentiment_label": "NEUTRAL", "sentiment_score": 0.0, "recent_headlines": ["Apple headline"]}
        with mock.patch.object(model, "get_stock_data", return_value=prices(100 + 0.5 * np.arange(60))), \
                mock.patch.object(model, "get_news_sentiment", return_value=news):
            summary = model.get_stock_summary("aapl", "Apple")
        self.assertEqual(summary["ticker"], "AAPL")
        self.assertEqual(summary["current_price"], 129.5)
        self.assertEqual(summary["7_day_predictions"][0], 130.0)
        self.assertEqual(summary["predicted_trend"], "UP")
        self.assertEqual(len(summary["historical_closes"]), 30)
        self.assertEqual(summary["recent_headlines"], ["Apple headline"])

    def test_no_data_means_no_summary(self):
        with mock.patch.object(model, "get_stock_data", return_value=None):
            self.assertIsNone(model.get_stock_summary("ZZZZ", "ZZZZ"))


if __name__ == "__main__":
    unittest.main()
