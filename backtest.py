"""How good is the 7-day prediction? This replays history to find out.

At dates spread over the last few years, it gives the app's model the six months of closing prices before that
date, lets it predict the next 7 trading days, and compares the prediction with what really happened. Two simple
baselines take the same test:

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

from model import predict_price

WINDOW = 126  # trading days each prediction sees: about six months, like the app's period="6mo"
HORIZON = 7  # trading days predicted
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")


def trend_line(window):
    """The app's own model: a straight line through the window, carried forward."""
    return predict_price(pd.DataFrame({"Close": window}))


def no_change(window):
    return [float(window[-1])] * HORIZON


def average_move(window):
    daily = float(np.diff(np.log(window)).mean())
    return [float(window[-1]) * math.exp(daily * day) for day in range(1, HORIZON + 1)]


MODELS = {"Trend line (the app)": trend_line, "No change": no_change, "Average move": average_move}


@dataclass
class Forecast:
    ticker: str
    date: pd.Timestamp  # the day the prediction was made; its close is the last one the model saw
    model: str
    last: float
    predicted: list
    actual: list


def replay(ticker, closes, every=5, models=MODELS):
    """Forecasts from every `every`-th trading day that has a full window behind it and HORIZON days after it."""
    values = closes.to_numpy(dtype=float)
    forecasts = []
    for t in range(WINDOW - 1, len(values) - HORIZON, every):
        window = values[t - WINDOW + 1:t + 1]
        actual = [float(v) for v in values[t + 1:t + 1 + HORIZON]]
        for name, model in models.items():
            forecasts.append(Forecast(ticker, closes.index[t], name, float(values[t]), list(model(window)), actual))
    return forecasts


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


def main(argv=None):
    from app import TICKER_INFO

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("tickers", nargs="*", help="tickers to test (default: every ticker the app lists)")
    parser.add_argument("--years", type=int, default=5, help="years of history (default 5)")
    parser.add_argument("--every", type=int, default=5, help="trading days between predictions (default 5)")
    parser.add_argument("--by-ticker", action="store_true", help="also score each ticker on its own")
    parser.add_argument("--refresh", action="store_true", help="download the prices again")
    args = parser.parse_args(argv)

    wanted = [t.upper() for t in args.tickers] or list(TICKER_INFO)
    closes = load_closes(wanted, args.years, args.refresh)
    usable = {t: c for t, c in closes.items() if len(c) >= WINDOW + HORIZON}
    skipped = sorted(set(wanted) - set(usable))
    forecasts = [f for t, c in usable.items() for f in replay(t, c, args.every)]
    start = min(c.index[0] for c in usable.values())
    end = max(c.index[-1] for c in usable.values())

    print(report(score(forecasts), share_up(forecasts), usable, start, end, args.every))
    if skipped:
        print(f"Not enough data for: {', '.join(skipped)}")
    stale = sorted(t for t, c in usable.items() if c.index[-1] < end - pd.Timedelta(days=10))
    if stale:
        print(f"No recent prices (delisted?): {', '.join(stale)}")
    if args.by_ticker:
        print()
        for t in usable:
            mine = [f for f in forecasts if f.ticker == t]
            by_model = {s.model: s for s in score(mine)}
            app, flat = by_model["Trend line (the app)"], by_model["No change"]
            print(f"{t:6} day-1 error {percent(app.day1_error):>6} (no change {percent(flat.day1_error):>5}), "
                  f"calls right {percent(100 * app.calls_right, 0):>4}")


if __name__ == "__main__":
    main()
