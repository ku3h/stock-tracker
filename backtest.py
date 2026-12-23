"""How good are the app's forecasts? This replays history to find out.

At dates spread over the last few years, it gives the app's code the six months of closing prices before that
date, lets it forecast the next 7 trading days, and compares the forecasts with what really happened.

The price range, the app's main forecast, should hold the real close as often as it says it will: 80% of the time
for an 80% range. It's checked on that, on its width, and on an interval score: the range's full width plus ten
times any distance the price lands outside it, in % of the price. Lower is better, and with that penalty the range
that really holds 80% of prices scores best. A second range takes the same test with every day of the six months
counting the same, instead of recent days counting more.

The 7-day price prediction, a trend line through the six months, takes the same test as two simple baselines:

- no change: every future close equals the last close
- average move: the last close, moved by the stock's average daily change over the same six months

The news adjustment is left out: NewsAPI's free plan only reaches back a month, so there are no old headlines.

Usage: python backtest.py [--years 5] [--every 5] [--by-ticker] [--refresh] [TICKER ...]
"""
import argparse
import math
import os
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from model import daily_volatility, predict_price, predict_range, range_around

WINDOW = 126  # trading days each forecast sees: about six months, like the app's period="6mo"
HORIZON = 7  # trading days forecast
COVERAGE = 0.80  # the share of real closes the ranges are meant to hold
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
APP_MODEL = "Trend line (the app)"
APP_RANGE = "Recent swings (the app)"


def trend_line(window):
    """The app's own prediction: a straight line through the window, carried forward."""
    return predict_price(pd.DataFrame({"Close": window}))


def no_change(window):
    return [float(window[-1])] * HORIZON


def average_move(window):
    daily = float(np.diff(np.log(window)).mean())
    return [float(window[-1]) * math.exp(daily * day) for day in range(1, HORIZON + 1)]


MODELS = {APP_MODEL: trend_line, "No change": no_change, "Average move": average_move}


def recent_swings(window):
    """The app's own range, where recent days count more."""
    found = predict_range(pd.DataFrame({"Close": window}), COVERAGE, HORIZON)
    return found["low"], found["high"]


def even_swings(window):
    """The same kind of range, with every day of the window counting the same."""
    return range_around(float(window[-1]), daily_volatility(window, memory=1), COVERAGE, HORIZON)


RANGES = {APP_RANGE: recent_swings, "Six-month swings": even_swings}


@dataclass
class Forecast:
    ticker: str
    date: pd.Timestamp  # the day the forecast was made; its close is the last one the model saw
    model: str
    last: float
    predicted: list
    actual: list


@dataclass
class RangeForecast:
    ticker: str
    date: pd.Timestamp
    model: str
    last: float
    low: list
    high: list
    actual: list


def windows(closes, every=5):
    """(date, window, actual) for every `every`-th trading day with a full window before it and HORIZON after."""
    values = closes.to_numpy(dtype=float)
    for t in range(WINDOW - 1, len(values) - HORIZON, every):
        yield closes.index[t], values[t - WINDOW + 1:t + 1], [float(v) for v in values[t + 1:t + 1 + HORIZON]]


def replay(ticker, closes, every=5, models=MODELS):
    """Price predictions from each day windows() gives."""
    return [Forecast(ticker, date, name, float(window[-1]), list(model(window)), actual)
            for date, window, actual in windows(closes, every) for name, model in models.items()]


def replay_ranges(ticker, closes, every=5, ranges=RANGES):
    """Price ranges from the same days as replay()."""
    found = []
    for date, window, actual in windows(closes, every):
        for name, make in ranges.items():
            low, high = make(window)
            found.append(RangeForecast(ticker, date, name, float(window[-1]), list(low), list(high), actual))
    return found


@dataclass
class Score:
    model: str
    forecasts: int
    day1_error: float  # mean absolute error of the next day's close, in % of the real price
    day7_error: float
    day7_bias: float  # mean signed error on day 7, in %: positive means it guessed too high
    calls: int  # forecasts that called a direction (up or down) for day 7
    calls_right: float  # share of those calls that were right


def score(forecasts):
    groups = defaultdict(list)
    for f in forecasts:
        groups[f.model].append(f)
    scores = []
    for model, group in groups.items():
        day1 = [abs(f.predicted[0] - f.actual[0]) / f.actual[0] for f in group]
        day7 = [(f.predicted[-1] - f.actual[-1]) / f.actual[-1] for f in group]
        calls = [(f.predicted[-1] > f.last) == (f.actual[-1] > f.last) for f in group if f.predicted[-1] != f.last]
        scores.append(Score(model, len(group), 100 * float(np.mean(day1)), 100 * float(np.mean(np.abs(day7))),
                            100 * float(np.mean(day7)), len(calls), float(np.mean(calls)) if calls else math.nan))
    return scores


@dataclass
class RangeScore:
    model: str
    forecasts: int
    day1_inside: float  # share of next-day closes inside the range
    day7_inside: float  # share of closes 7 trading days later inside the range
    day7_above: float  # share of closes 7 trading days later above it
    day7_below: float
    day7_width: float  # average half-width on day 7, in % of the last close: the 8 in "±8%"
    day7_score: float  # average interval score on day 7, in % of the last close: lower is better


def interval_score(low, high, actual, coverage=COVERAGE):
    """The range's width plus a penalty for any miss, sized so the range that truly holds `coverage` scores best."""
    penalty = 2 / (1 - coverage)  # 10 for an 80% range
    return (high - low) + penalty * max(low - actual, 0.0) + penalty * max(actual - high, 0.0)


def score_ranges(forecasts):
    groups = defaultdict(list)
    for f in forecasts:
        groups[f.model].append(f)
    scores = []
    for model, group in groups.items():
        day1 = [f.low[0] <= f.actual[0] <= f.high[0] for f in group]
        day7 = [f.low[-1] <= f.actual[-1] <= f.high[-1] for f in group]
        above = [f.actual[-1] > f.high[-1] for f in group]
        below = [f.actual[-1] < f.low[-1] for f in group]
        width = [(f.high[-1] - f.low[-1]) / 2 / f.last for f in group]
        points = [interval_score(f.low[-1], f.high[-1], f.actual[-1]) / f.last for f in group]
        scores.append(RangeScore(model, len(group), float(np.mean(day1)), float(np.mean(day7)), float(np.mean(above)),
                                 float(np.mean(below)), 100 * float(np.mean(width)), 100 * float(np.mean(points))))
    return scores


def inside_by_year(forecasts, model=APP_RANGE):
    """For one range: the share of closes 7 trading days later that were inside it, by the year of the forecast."""
    years = defaultdict(list)
    for f in forecasts:
        if f.model == model:
            years[f.date.year].append(f.low[-1] <= f.actual[-1] <= f.high[-1])
    return {year: float(np.mean(held)) for year, held in sorted(years.items())}


def share_up(forecasts):
    """How often the close 7 days later was higher: what always saying "up" would score."""
    seen = {(f.ticker, f.date): f.actual[-1] > f.last for f in forecasts}
    return float(np.mean(list(seen.values()))) if seen else math.nan


def load_closes(tickers, years, refresh=False):
    """Daily closes (adjusted for splits and dividends) from Yahoo Finance, kept in .cache/ between runs."""
    path = os.path.join(CACHE, f"closes-{years}y.csv")
    cached = pd.read_csv(path, index_col=0, parse_dates=True) if os.path.exists(path) and not refresh else None
    missing = [t for t in tickers if cached is None or t not in cached.columns]
    if missing:
        import yfinance as yf

        fresh = yf.download(missing, period=f"{years}y", auto_adjust=True, progress=False, threads=True)["Close"]
        cached = fresh if cached is None else cached.join(fresh, how="outer")
        os.makedirs(CACHE, exist_ok=True)
        cached.to_csv(path)
    return {t: cached[t].dropna() for t in tickers if t in cached.columns}


def percent(x, digits=1):
    return "–" if x is None or math.isnan(x) else f"{x:.{digits}f}%"


def report(scores, up, tickers, start, end, every):
    lines = [f"{len(tickers)} tickers, {start:%b %Y} to {end:%b %Y}, a prediction every {every} trading days",
             "",
             f"{'':24}{'Day-1 error':>13}{'Day-7 error':>13}{'Day-7 bias':>12}{'Up/down call right':>21}"]
    for s in scores:
        right = percent(100 * s.calls_right, 0) if s.calls else "– (no call)"
        lines.append(f"{s.model:24}{percent(s.day1_error):>13}{percent(s.day7_error):>13}"
                     f"{percent(s.day7_bias, 2):>12}{right:>21}")
    lines.append(f"{'Always up':24}{'':13}{'':13}{'':12}{percent(100 * up, 0):>21}")
    lines.append("")
    lines.append(f"{scores[0].forecasts:,} predictions per model. Errors are the average distance from the real "
                 "close, in % of it.")
    return "\n".join(lines)


def range_report(scores, by_year):
    """by_year: for each range, the share inside on day 7 for each year, as inside_by_year() gives it."""
    lines = [f"{COVERAGE:.0%} price ranges",
             "",
             f"{'':26}{'Inside, day 1':>15}{'Inside, day 7':>15}{'Above':>9}{'Below':>9}{'Width':>9}{'Score':>9}"]
    for s in scores:
        lines.append(f"{s.model:26}{percent(100 * s.day1_inside):>15}{percent(100 * s.day7_inside):>15}"
                     f"{percent(100 * s.day7_above):>9}{percent(100 * s.day7_below):>9}"
                     f"{'±' + percent(s.day7_width):>9}{s.day7_score:>9.1f}")
    years = sorted({year for shares in by_year.values() for year in shares})
    lines.append("")
    lines.append(f"{'Inside on day 7, by year':26}" + "".join(f"{year:>8}" for year in years))
    for model, shares in by_year.items():
        lines.append(f"{model:26}" + "".join(f"{percent(100 * shares[y]) if y in shares else '–':>8}" for y in years))
    lines.append("")
    lines.append("Above, below, width and score are for day 7. Width is half the range, in % of the last close.")
    lines.append("Score is the full width plus ten times any miss, in % of the last close: lower is better.")
    return "\n".join(lines)


def main(argv=None):
    from app import TICKER_INFO

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("tickers", nargs="*", help="tickers to test (default: every ticker the app lists)")
    parser.add_argument("--years", type=int, default=5, help="years of history (default 5)")
    parser.add_argument("--every", type=int, default=5, help="trading days between forecasts (default 5)")
    parser.add_argument("--by-ticker", action="store_true", help="also score each ticker on its own")
    parser.add_argument("--refresh", action="store_true", help="download the prices again")
    args = parser.parse_args(argv)

    wanted = [t.upper() for t in args.tickers] or list(TICKER_INFO)
    closes = load_closes(wanted, args.years, args.refresh)
    usable = {t: c for t, c in closes.items() if len(c) >= WINDOW + HORIZON}
    if not usable:
        print(f"No ticker has enough prices to test: each needs {WINDOW + HORIZON} trading days.")
        return 1
    skipped = sorted(set(wanted) - set(usable))
    forecasts = [f for t, c in usable.items() for f in replay(t, c, args.every)]
    ranges = [f for t, c in usable.items() for f in replay_ranges(t, c, args.every)]
    start = min(c.index[0] for c in usable.values())
    end = max(c.index[-1] for c in usable.values())

    print(report(score(forecasts), share_up(forecasts), usable, start, end, args.every))
    print()
    print(range_report(score_ranges(ranges), {name: inside_by_year(ranges, name) for name in RANGES}))
    if skipped:
        print(f"Not enough data for: {', '.join(skipped)}")
    stale = sorted(t for t, c in usable.items() if c.index[-1] < end - pd.Timedelta(days=10))
    if stale:
        print(f"No recent prices (delisted?): {', '.join(stale)}")
    if args.by_ticker:
        print()
        for t in usable:
            by_model = {s.model: s for s in score([f for f in forecasts if f.ticker == t])}
            held = {s.model: s for s in score_ranges([f for f in ranges if f.ticker == t])}[APP_RANGE]
            app, flat = by_model[APP_MODEL], by_model["No change"]
            print(f"{t:6} day-1 error {percent(app.day1_error):>6} (no change {percent(flat.day1_error):>5}), "
                  f"calls right {percent(100 * app.calls_right, 0):>4}, "
                  f"range held {percent(100 * held.day7_inside, 0):>4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
