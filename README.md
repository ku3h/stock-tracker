# Stock Market Tracker & Predictor 📈

[![CI](https://github.com/ku3h/stock-tracker/actions/workflows/ci.yml/badge.svg)](https://github.com/ku3h/stock-tracker/actions/workflows/ci.yml)

A REST API backend that tracks real-time stock prices, predicts the next 7 days of closing prices using Machine Learning, and analyzes news sentiment to factor market mood into predictions.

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
2. Runs a Linear Regression model to predict the next 7 closing prices
3. Pulls recent news headlines and scores sentiment (positive/negative/neutral)
4. Adjusts price predictions based on news sentiment
5. Returns everything as clean JSON

## How good is the prediction?
I tested it. `backtest.py` replays five years of real prices: every week, it gives the model the six months of
closes before that day, lets it predict the next 7 trading days, and checks what really happened. Two simple
baselines take the same test: assuming the price doesn't change, and moving it by its average daily change.

The 37 tickers with data, December 2021 to December 2026, 8,325 predictions each:

| | Day-1 error | Day-7 error | Up/down call right |
|---|---|---|---|
| Trend line (this app) | 8.4% | 10.1% | 49% |
| No change | 1.8% | 5.1% | – |
| Average move | 1.8% | 5.3% | 51% |
| Always "up" | | | 52% |

Errors are the average distance from the real closing price. The trend line misses the next day's close by about
four and a half times as much as assuming nothing changes, and by about twice as much a week out: it runs through
the middle of six months of prices instead of starting from today's. Its up/down call is right less often than
always saying "up". The news adjustment isn't tested, because NewsAPI's free plan only goes back a month.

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

## Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/stock?ticker=AAPL` | Get stock data, 7-day prediction, and news sentiment |
| GET | `/stock/compare?ticker1=AAPL&ticker2=TSLA` | Compare two stocks side by side |
| GET | `/stock/tickers` | See all supported tickers with descriptions |

## Example Response
```json
{
  "ticker": "TSLA",
  "current_price": 396.73,
  "predicted_trend": "UP",
  "7_day_predictions": [431.02, 431.01, 431.0, 431.0, 430.99, 430.98, 430.97],
  "news_sentiment": "POSITIVE",
  "sentiment_score": 0.077,
  "recent_headlines": ["Tesla Rival BYD Applies For Permit..."],
  "description": "Tesla Inc. — electric vehicles and clean energy"
}
```