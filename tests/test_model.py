"""Tests for the prediction and sentiment code, with Yahoo Finance and NewsAPI swapped out."""
import math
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


def from_returns(returns, start=100.0):
    """Closing prices that make exactly these daily log returns."""
    return start * np.exp(np.concatenate([[0.0], np.cumsum(returns)]))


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


class DailyVolatility(unittest.TestCase):
    def test_steady_growth_moves_the_same_amount_every_day(self):
        self.assertAlmostEqual(model.daily_volatility(100 * 1.01 ** np.arange(50)), math.log(1.01))

    def test_recent_days_count_more(self):
        calm, wild = [0.005, -0.005] * 50, [0.03, -0.03] * 5
        calm_then_wild, wild_then_calm = from_returns(calm + wild), from_returns(wild + calm)
        self.assertGreater(model.daily_volatility(calm_then_wild), model.daily_volatility(calm_then_wild, memory=1))
        self.assertLess(model.daily_volatility(wild_then_calm), model.daily_volatility(wild_then_calm, memory=1))

    def test_memory_of_one_counts_every_day_the_same(self):
        returns = np.array([0.01, -0.02, 0.03, 0.0, -0.01])
        self.assertAlmostEqual(model.daily_volatility(from_returns(returns), memory=1),
                               math.sqrt(np.mean(returns ** 2)))

    def test_needs_two_usable_prices(self):
        self.assertIsNone(model.daily_volatility([]))
        self.assertIsNone(model.daily_volatility([100.0, float("nan"), 0.0]))
        self.assertAlmostEqual(model.daily_volatility([100.0, float("nan"), 0.0, 101.0]), math.log(1.01))


class PredictRange(unittest.TestCase):
    def test_range_is_as_wide_as_the_daily_swings(self):
        # Up 1%, down 1%, in turn, ending at 100. The typical day moves 1%, so the next close's 80% range is
        # 100 times e to the power of plus or minus 1.28%, and a week out it's the square root of 7 times as wide.
        result = model.predict_range(prices(from_returns([0.01, -0.01] * 30)))
        self.assertEqual(result["coverage"], 0.8)
        self.assertEqual(result["daily_volatility_pct"], 1.0)
        self.assertEqual((result["low"][0], result["high"][0]), (98.73, 101.29))
        self.assertEqual((result["low"][6], result["high"][6]), (96.67, 103.45))

    def test_widens_every_day(self):
        result = model.predict_range(prices(from_returns([0.02, -0.01, 0.005, -0.015] * 20)))
        self.assertEqual(len(result["low"]), 7)
        self.assertEqual(result["low"], sorted(result["low"], reverse=True))
        self.assertEqual(result["high"], sorted(result["high"]))

    def test_more_certainty_needs_a_wider_range(self):
        df = prices(from_returns([0.01, -0.01] * 30))
        usual, sure = model.predict_range(df), model.predict_range(df, coverage=0.95)
        self.assertLess(sure["low"][0], usual["low"][0])
        self.assertGreater(sure["high"][0], usual["high"][0])

    def test_a_flat_price_has_no_range(self):
        result = model.predict_range(prices(np.full(30, 50.0)))
        self.assertEqual((result["low"], result["high"]), ([50.0] * 7, [50.0] * 7))

    def test_needs_two_prices(self):
        self.assertIsNone(model.predict_range(prices([100.0])))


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
        price_range = summary["7_day_range"]
        self.assertEqual((len(price_range["low"]), len(price_range["high"])), (7, 7))
        self.assertLess(price_range["low"][0], 129.5)
        self.assertGreater(price_range["high"][0], 129.5)
        self.assertEqual(summary["predicted_trend"], "UP")
        self.assertEqual(len(summary["historical_closes"]), 30)
        self.assertEqual(summary["recent_headlines"], ["Apple headline"])

    def test_no_data_means_no_summary(self):
        with mock.patch.object(model, "get_stock_data", return_value=None):
            self.assertIsNone(model.get_stock_summary("ZZZZ", "ZZZZ"))


if __name__ == "__main__":
    unittest.main()
