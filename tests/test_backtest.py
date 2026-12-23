"""Tests for the backtest, on made-up price series where the right answers are known."""
import contextlib
import io
import math
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import backtest  # noqa: E402
from backtest import HORIZON, WINDOW, Forecast  # noqa: E402


def series(values):
    return pd.Series(np.asarray(values, dtype=float), index=pd.bdate_range("2022-01-03", periods=len(values)))


def from_returns(returns, start=100.0):
    """Closing prices that make exactly these daily log returns."""
    return start * np.exp(np.concatenate([[0.0], np.cumsum(returns)]))


def forecast(model, last, predicted, actual, ticker="X", date="2024-01-02"):
    return Forecast(ticker, pd.Timestamp(date), model, last, predicted, actual)


def range_forecast(low, high, actual, model="R", date="2024-01-02"):
    return backtest.RangeForecast("X", pd.Timestamp(date), model, 100.0, low, high, actual)


class Replay(unittest.TestCase):
    def test_never_sees_the_future(self):
        # Flat at 100, then a jump to 200 the day after the first prediction is made.
        closes = series([100.0] * WINDOW + [200.0] * HORIZON)
        [first] = backtest.replay("X", closes, models={"No change": backtest.no_change})
        self.assertEqual(first.date, closes.index[WINDOW - 1])
        self.assertEqual(first.last, 100.0)
        self.assertEqual(first.predicted, [100.0] * HORIZON)
        self.assertEqual(first.actual, [200.0] * HORIZON)

    def test_predicts_every_nth_day_that_has_a_full_window_and_horizon(self):
        closes = series(np.linspace(10, 20, WINDOW + HORIZON + 20))
        forecasts = backtest.replay("X", closes, every=5, models={"No change": backtest.no_change})
        self.assertEqual([f.date for f in forecasts], list(closes.index[WINDOW - 1:WINDOW + 20:5]))

    def test_runs_every_model_from_each_date(self):
        forecasts = backtest.replay("X", series(np.linspace(10, 20, WINDOW + HORIZON)))
        self.assertEqual([f.model for f in forecasts], list(backtest.MODELS))


class Models(unittest.TestCase):
    def test_trend_line_carries_a_straight_line_on(self):
        window = 50 + 0.25 * np.arange(WINDOW)  # the last close is 81.25
        self.assertEqual(backtest.trend_line(window), [81.5, 81.75, 82.0, 82.25, 82.5, 82.75, 83.0])

    def test_average_move_carries_steady_growth_on(self):
        window = 100 * 1.01 ** np.arange(WINDOW)
        for day, predicted in enumerate(backtest.average_move(window), start=1):
            self.assertAlmostEqual(predicted, window[-1] * 1.01 ** day, places=6)

    def test_no_change_repeats_the_last_close(self):
        self.assertEqual(backtest.no_change(np.array([5.0, 7.0, 6.0])), [6.0] * HORIZON)


class Scoring(unittest.TestCase):
    def test_errors_bias_and_calls(self):
        actual = [100.0] * 6 + [110.0]  # flat, then up 10% on day 7
        [s] = backtest.score([
            forecast("A", 100.0, [102.0] * 6 + [121.0], actual),  # 2% off on day 1, 10% high on day 7, called up
            forecast("A", 100.0, [99.0] * 6 + [88.0], actual),  # 1% off on day 1, 20% low on day 7, called down
        ])
        self.assertAlmostEqual(s.day1_error, 1.5)
        self.assertAlmostEqual(s.day7_error, 15.0)
        self.assertAlmostEqual(s.day7_bias, -5.0)
        self.assertEqual(s.calls, 2)
        self.assertAlmostEqual(s.calls_right, 0.5)

    def test_no_change_never_calls_a_direction(self):
        [s] = backtest.score([forecast("Flat", 100.0, [100.0] * 7, [101.0] * 7)])
        self.assertEqual(s.calls, 0)
        self.assertTrue(math.isnan(s.calls_right))

    def test_share_up_counts_each_date_once(self):
        up, down = [100.0] * 6 + [105.0], [100.0] * 6 + [95.0]
        forecasts = [forecast("A", 100.0, up, up), forecast("B", 100.0, down, up),  # same ticker and date
                     forecast("A", 100.0, up, down, ticker="Y")]
        self.assertAlmostEqual(backtest.share_up(forecasts), 0.5)

    def test_report_lists_each_model_and_always_up(self):
        forecasts = backtest.replay("X", series(np.linspace(10, 20, WINDOW + HORIZON + 10)))
        text = backtest.report(backtest.score(forecasts), backtest.share_up(forecasts), {"X": None},
                               pd.Timestamp("2022-01-03"), pd.Timestamp("2022-08-01"), 5)
        for name in list(backtest.MODELS) + ["Always up"]:
            self.assertIn(name, text)


class Ranges(unittest.TestCase):
    def test_ranges_never_see_the_future(self):
        # Flat at 100, so no swings, then a jump to 200 the day after the first range is made.
        closes = series([100.0] * WINDOW + [200.0] * HORIZON)
        [first] = backtest.replay_ranges("X", closes, ranges={"Recent": backtest.recent_swings})
        self.assertEqual(first.date, closes.index[WINDOW - 1])
        self.assertEqual((first.last, first.low, first.high), (100.0, [100.0] * HORIZON, [100.0] * HORIZON))
        self.assertEqual(first.actual, [200.0] * HORIZON)

    def test_runs_every_range_from_each_date(self):
        found = backtest.replay_ranges("X", series(np.linspace(10, 20, WINDOW + HORIZON)))
        self.assertEqual([f.model for f in found], list(backtest.RANGES))

    def test_recent_swings_notice_a_wild_week_sooner(self):
        window = from_returns([0.005, -0.005] * 60 + [0.03, -0.03, 0.03, -0.03, 0.03])  # calm, then five wild days
        self.assertEqual(len(window), WINDOW)
        recent_low, recent_high = backtest.recent_swings(window)
        even_low, even_high = backtest.even_swings(window)
        self.assertLess(recent_low[0], even_low[0])
        self.assertGreater(recent_high[0], even_high[0])


class RangeScoring(unittest.TestCase):
    def test_counts_how_often_the_range_held(self):
        low, high = [95.0] * HORIZON, [105.0] * HORIZON
        [s] = backtest.score_ranges([
            range_forecast(low, high, [100.0] * HORIZON),  # inside on both days
            range_forecast(low, high, [100.0] * 6 + [107.0]),  # inside on day 1, 2 above on day 7
            range_forecast(low, high, [90.0] * HORIZON),  # 5 below on both days
            range_forecast(low, high, [105.0] * HORIZON),  # on the edge counts as inside
        ])
        self.assertEqual(s.forecasts, 4)
        self.assertAlmostEqual(s.day1_inside, 0.75)
        self.assertAlmostEqual(s.day7_inside, 0.5)
        self.assertAlmostEqual(s.day7_above, 0.25)
        self.assertAlmostEqual(s.day7_below, 0.25)
        self.assertAlmostEqual(s.day7_width, 5.0)
        self.assertAlmostEqual(s.day7_score, (10 + 30 + 60 + 10) / 4)  # a width of 10, plus ten times each miss

    def test_interval_score_charges_ten_times_a_miss(self):
        self.assertAlmostEqual(backtest.interval_score(95.0, 105.0, 100.0), 10.0)
        self.assertAlmostEqual(backtest.interval_score(95.0, 105.0, 106.0), 20.0)
        self.assertAlmostEqual(backtest.interval_score(95.0, 105.0, 93.0), 30.0)

    def test_inside_by_year_for_one_range(self):
        low, high = [95.0] * HORIZON, [105.0] * HORIZON
        found = [range_forecast(low, high, [100.0] * HORIZON, date="2023-05-01"),
                 range_forecast(low, high, [110.0] * HORIZON, date="2023-06-01"),
                 range_forecast(low, high, [100.0] * HORIZON, date="2024-01-02"),
                 range_forecast(low, high, [110.0] * HORIZON, date="2024-01-02", model="Other")]
        self.assertEqual(backtest.inside_by_year(found, "R"), {2023: 0.5, 2024: 1.0})

    def test_report_lists_each_range_and_year(self):
        found = backtest.replay_ranges("X", series(np.linspace(10, 20, WINDOW + HORIZON + 10)))
        by_year = {name: backtest.inside_by_year(found, name) for name in backtest.RANGES}
        text = backtest.range_report(backtest.score_ranges(found), by_year)
        for name in backtest.RANGES:
            self.assertIn(name, text)
        self.assertIn("2022", text)


class Main(unittest.TestCase):
    def run_main(self, closes, argv):
        out = io.StringIO()
        with mock.patch.object(backtest, "load_closes", return_value=closes), contextlib.redirect_stdout(out):
            status = backtest.main(argv)
        return status, out.getvalue()

    def test_prints_every_report(self):
        wiggly = series(from_returns(np.tile([0.012, -0.01, 0.004, -0.005], 60)))
        status, text = self.run_main({"AAA": wiggly}, ["AAA", "--by-ticker"])
        self.assertEqual(status, 0)
        for expected in ["1 tickers", backtest.APP_MODEL, backtest.APP_RANGE, "Inside on day 7, by year", "AAA "]:
            self.assertIn(expected, text)

    def test_says_so_when_no_ticker_has_enough_prices(self):
        status, text = self.run_main({"AAA": series([1.0, 2.0, 3.0])}, ["AAA"])
        self.assertEqual(status, 1)
        self.assertIn("enough prices", text)


class Cache(unittest.TestCase):
    def test_reads_cached_prices_without_downloading(self):
        with tempfile.TemporaryDirectory() as folder:
            frame = pd.DataFrame({"AAA": [1.0, 2.0, None], "BBB": [3.0, 4.0, 5.0]},
                                 index=pd.bdate_range("2024-01-01", periods=3))
            frame.to_csv(os.path.join(folder, "closes-5y.csv"))
            with mock.patch.object(backtest, "CACHE", folder), \
                    mock.patch("yfinance.download", side_effect=AssertionError("downloaded")):
                closes = backtest.load_closes(["AAA", "BBB"], 5)
        self.assertEqual(closes["AAA"].tolist(), [1.0, 2.0])
        self.assertEqual(closes["BBB"].tolist(), [3.0, 4.0, 5.0])


if __name__ == "__main__":
    unittest.main()
