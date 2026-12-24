# Stock Market Tracker & Predictor 📈

[![CI](https://github.com/ku3h/stock-tracker/actions/workflows/ci.yml/badge.svg)](https://github.com/ku3h/stock-tracker/actions/workflows/ci.yml)

A REST API backend that tracks real-time stock prices, predicts the next 7 days of closing prices using Machine Learning, and analyzes news sentiment to factor market mood into predictions. The main forecast is a price range for each of the next 7 days, tested on five years of real prices: the 80% range held the real closing price 80.2% of the time a week out.

## Tech Stack
- Python
- Flask
- yfinance (Yahoo Finance API)
- scikit-learn (Linear Regression)
- NewsAPI
- TextBlob (Sentiment Analysis)
- pandas & numpy

## How It Works
1. Fetches 6 months of real historical stock data via Yahoo Finance
2. Measures how much the price has been swinging lately, with recent days counting more, and turns that into a price range for each of the next 7 closes
3. Runs a Linear Regression model to predict the next 7 closing prices
4. Pulls recent news headlines and scores sentiment (positive/negative/neutral)
5. Adjusts the Linear Regression predictions based on news sentiment
6. Returns everything as clean JSON

## How good are the forecasts?
I tested them. `backtest.py` replays five years of real prices: every week, it gives the app's code the six months
of closes before that day, lets it forecast the next 7 trading days, and checks what really happened. The 37
tickers with data, December 2021 to December 2026, 8,325 forecasts each.

### The price range
An 80% range should hold the real closing price 80% of the time. More often means it's wider than it needs to be;
less often means it's too narrow.

| 80% range | Held the next day's close | Held the close a week out | Width a week out |
|---|---|---|---|
| Recent swings (this app) | 82.7% | 80.2% | ±8.4% |
| Six-month swings, every day counting the same | 84.9% | 82.6% | ±8.7% |

A week out, the app's range missed above 10.2% of the time and below 9.5%, so it doesn't lean either way. Year by
year it held between 78.9% and 83.7% of closes. The six-month version drifted between 79.4% and 87.1%, because it
gives a wild stretch from months ago as much weight as last week. The app's range works for calm and wild stocks
alike: Costco's held 81% of the time and AMC's 80%, and every ticker landed between 75% (NVDA) and 86% (PYPL). On
the interval score in `backtest.py`, which adds ten times any miss to the width, the two are about even: 25.0 for
the app's range and 24.8 for the six-month one (lower is better).

The next-day range holds a little more than 80% because most days are quiet and a few are wild, more so than the
bell curve behind the range assumes.

### The trend line
The 7-day price prediction, a straight line through six months of prices, took the same test as two simple
baselines: assuming the price doesn't change, and moving it by its average daily change.

| | Day-1 error | Day-7 error | Up/down call right |
|---|---|---|---|
| Trend line (this app) | 8.4% | 10.1% | 49% |
| No change | 1.8% | 5.1% | – |
| Average move | 1.8% | 5.3% | 51% |
| Always "up" | | | 52% |

Errors are the average distance from the real closing price. The trend line misses the next day's close by about
four and a half times as much as assuming nothing changes, and by about twice as much a week out: it runs through
the middle of six months of prices instead of starting from today's. Its up/down call is right less often than
always saying "up". That's why the range starts from today's price and doesn't guess a direction. The news
adjustment isn't tested, because NewsAPI's free plan only goes back a month. The trend line is still in the
response as `7_day_predictions`, so nothing that reads it breaks.

```
python3 backtest.py                       # every listed ticker, five years
python3 backtest.py AAPL TSLA --by-ticker # chosen tickers, each scored on its own
```

Prices are cached in `.cache/`; `--refresh` downloads them again.

## How to Run
1. Clone the repo
2. Create a virtual environment: `python3 -m venv venv`
3. Activate it: `source venv/bin/activate`
4. Install dependencies (Python 3.11 or newer): `pip install -r requirements.txt`
5. Add your API keys to a `.env` file:
```
NEWS_API_KEY=your_newsapi_key_here
```
6. Run: `python3 app.py` (add `FLASK_DEBUG=1` in front for auto-reload while developing)

## Tests
The tests swap out Yahoo Finance and NewsAPI, so they run without the network or an API key:
```
python3 -m unittest discover -s tests
```

55 tests. `tests/test_hostile.py` sends what the API shouldn't take, and has Yahoo send back what it sometimes
does: tickers that try to change Yahoo's URL (`../`, `?`, `&`), 5,000-character and non-ASCII tickers, prices left
blank (NaN), and Yahoo not answering at all. It checks every answer is valid JSON, NaN included, which Python would
otherwise write and browsers reject.

## Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/stock?ticker=AAPL` | Get stock data, a 7-day price range and prediction, and news sentiment |
| GET | `/stock/compare?ticker1=AAPL&ticker2=TSLA` | Compare two stocks side by side |
| GET | `/stock/tickers` | See all supported tickers with descriptions |

- **Tickers** are 1 to 15 letters or digits, with `.` `-` `=` where the symbol has them (`BRK-B`, `EURUSD=X`) and
  `^` in front for an index (`^GSPC`). Anything else gets a 400 before it reaches Yahoo or the news search.
- **Blank prices:** a day Yahoo left without a closing price is skipped; an open, high or low it left blank comes
  back as `null`.
- **Errors** are JSON too: 400 for a bad request, 404 for a ticker with no data, 502 when Yahoo Finance can't be
  reached, and 500, without details, for anything else. The details go to the server's log.

## Example Response
Tesla on 23 December 2026, shortened (the full response also has the day's open, high and low, more headlines and
the last 30 closes):
```json
{
  "ticker": "TSLA",
  "current_price": 394.01,
  "7_day_range": {
    "coverage": 0.8,
    "daily_volatility_pct": 3.7,
    "low": [375.76, 368.46, 362.95, 358.36, 354.37, 350.81, 347.56],
    "high": [413.14, 421.34, 427.73, 433.2, 438.08, 442.53, 446.67]
  },
  "predicted_trend": "DOWN",
  "7_day_predictions": [381.39, 381.58, 381.76, 381.94, 382.12, 382.3, 382.48],
  "news_sentiment": "NEGATIVE",
  "sentiment_score": -0.228,
  "recent_headlines": ["Tesla exclusion from Manitoba's EV rebate..."],
  "description": "Tesla Inc. — electric vehicles and clean energy"
}
```

The range reads: 8 times out of 10, Tesla's next close lands between $375.76 and $413.14, and its close a week later
between $347.56 and $446.67. `daily_volatility_pct` is how far the price typically moves in a day, here about 3.7%.

## License

[MIT](LICENSE)
