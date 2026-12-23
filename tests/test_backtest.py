"""Tests for the backtest, on made-up price series where the right answers are known."""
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


def forecast(model, last, predicted, actual, ticker="X", date="2024-01-02"):
    return Forecast(ticker, pd.Timestamp(date), model, last, predicted, actual)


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
