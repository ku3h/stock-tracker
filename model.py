import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from newsapi import NewsApiClient
from textblob import TextBlob
import math
import os
from statistics import NormalDist
from dotenv import load_dotenv

# Load our API KEYS from the .env file
load_dotenv()

# Initialize the NewsAPI client with our API key
newsapi = NewsApiClient(api_key=os.getenv("NEWS_API_KEY"))

class DataSourceError(Exception):
    """Yahoo Finance couldn't be reached, or answered with something yfinance couldn't read."""


def get_stock_data(ticker):
    """
    Fetch the last 6 months of historical stock data
    for a given ticker symbol (e.g. AAPL, TSLA, GOOG, etc)
    """
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period = "6mo")
    except Exception as error:
        raise DataSourceError(str(error)) from error

    # If no data came back, the ticker is most likely invalid
    if df is None or df.empty:
        return None

    # Yahoo leaves some prices blank (NaN). A day without a closing price can't be charted or fitted, and NaN
    # isn't valid JSON, so that day is left out.
    closes = pd.to_numeric(df["Close"], errors="coerce")
    df = df[np.isfinite(closes) & (closes > 0)].copy()
    if df.empty:
        return None

    # Round the closing prices to 2 decimal places
    df["Close"] = df["Close"].round(2)

    return df

def get_news_sentiment(company_name):
    """
    Fetch the last 30 days of news headlines for a comapany 
    and analyze whether the overall sentiment is positive or negative.
    TextBlob scores each headline from -1.0 (very negative) to +1.0 (very positive)
    """
    try :
        # Fetch top 10 recent headlines about the company
        articles = newsapi.get_everything(
            q = company_name,
            language = "en",
            sort_by = "publishedAt",
            page_size = 10
        )

        headlines = []
        sentiment_scores = []

        # Extract the headline text from each article
        for article in articles["articles"]:
            title = article["title"]
            if title:
                headlines.append(title)
                # Use TextBlob to analyze the sentiment of each headline
                # .sentiment.polarity gives a score from -1.0 to +1.0
                score = TextBlob(title).sentiment.polarity
                sentiment_scores.append(score)

        # Calculate the average sentiment score all the headlines
        if sentiment_scores:
            avg_sentiment = round(sum(sentiment_scores) / len(sentiment_scores), 3)
        else:
            avg_sentiment = 0.0

        # Label the sentiment as POSITIVE, NEGATIVE, or NEUTRAL
        if avg_sentiment > 0.05:
            sentiment_label = "POSITIVE"
        elif avg_sentiment < -0.05:
            sentiment_label = "NEGATIVE"
        else:
            sentiment_label = "NEUTRAL"

        return {
            "sentiment_label": sentiment_label,
            "sentiment_score": avg_sentiment,
            "recent_headlines": headlines[:5] # Return top 5 headlines
        }
    
    except Exception as e:
        # If news fect fails, return neutral so the app doesn't crash
        print(f"News fetch error: {e}")
        return {
            "sentiment_label": "NEUTRAL",
            "sentiment_score": 0.0,
            "recent_headlines": []
        }


def predict_price(df, sentiment_score = 0.0):
    """
    Use Linear Regression to predict the next 7 days of closing prices.
    Linear Regression draws a best-fit line through historical prices
    and extends it into the future.
    """

    # Create a numeric index for each day (0, 1, 2, 3,...)
    # Machine learning models require numeric data not dates
    df = df.copy()
    df["Day"] = np.arange(len(df))

    # X = the day numbers (input), y = the closing prices (output)
    X = df[["Day"]]
    y = df["Close"]

    # Train the linear regression model on historical data
    model = LinearRegression()
    model.fit(X, y)

    # Predict the next 7 days of closing prices beyond the last day in the dataset
    # (The future days go in as a table with the same column name the model was trained on.)
    last_day = df["Day"].max()
    future_days = pd.DataFrame({"Day": np.arange(last_day + 1, last_day + 8)})
    predicted_prices = model.predict(future_days)

    # Apply a small sentiment adjustment to the predicted prices
    # For example: sentiment_score of 0.3 adds 0.3% to each predicted price
    # Round the predicted prices to 2 decimal places

    sentiment_multiplier = 1 + (sentiment_score * 0.003)
    predicted_prices = [round(p * sentiment_multiplier, 2) for p in predicted_prices]

    return predicted_prices


# How much each day counts compared with the day after it when measuring a stock's recent swings. 0.94 is the
# standard value from J.P. Morgan's RiskMetrics (1996); it wasn't tuned on this app's data.
SWING_MEMORY = 0.94


def daily_volatility(closes, memory=SWING_MEMORY):
    """
    How far the price typically moves in a day: the root mean square of the daily log returns, so 0.02 means
    about 2%. Recent days count more: each day counts `memory` times as much as the day after it, so a calm
    stock that turns wild shows it within days. memory=1 counts every day the same.
    Returns None if there are fewer than two usable prices.
    """
    closes = np.asarray(closes, dtype=float)
    closes = closes[np.isfinite(closes) & (closes > 0)]
    if len(closes) < 2:
        return None
    returns = np.diff(np.log(closes))
    weights = memory ** np.arange(len(returns))[::-1]  # the newest return counts 1, the one before it `memory`, ...
    return float(np.sqrt(np.sum(weights * returns ** 2) / np.sum(weights)))


def range_around(last, volatility, coverage=0.80, days=7):
    """
    Low and high prices for each of the next `days` closes, centred on the last close. If daily moves are
    independent and bell-shaped, the real close lands inside `coverage` of the time; the range grows with the
    square root of the days ahead, the way independent daily moves add up.
    """
    z = NormalDist().inv_cdf(0.5 + coverage / 2)  # 1.28 for an 80% range
    spreads = [z * volatility * math.sqrt(day) for day in range(1, days + 1)]
    return [round(last * math.exp(-s), 2) for s in spreads], [round(last * math.exp(s), 2) for s in spreads]


def predict_range(df, coverage=0.80, days=7):
    """
    A price range for each of the next 7 closes that should hold the real close 80% of the time.
    Which way a stock moves next is close to a coin flip (backtest.py measures it), but how far it tends to move
    is much steadier, so the range starts from the last close and is as wide as the stock's recent swings.
    Returns None if there are fewer than two prices.
    """
    closes = df["Close"].to_numpy(dtype=float)
    closes = closes[np.isfinite(closes) & (closes > 0)]
    volatility = daily_volatility(closes)
    if volatility is None:
        return None
    low, high = range_around(float(closes[-1]), volatility, coverage, days)
    return {"coverage": coverage, "daily_volatility_pct": round(100 * volatility, 2), "low": low, "high": high}


def price(value):
    """A price rounded to cents, or None where Yahoo left it blank."""
    value = float(value)
    return float(np.round(value, 2)) if math.isfinite(value) else None


def get_stock_summary(ticker, company_name):
    """
    Main fuction which that combines fetching data and predicting prices.
    Returns a clean dicitonary ready to be send as JSON.
    """

    # Step 1: Get Historical Data
    df = get_stock_data(ticker)

    if df is None:
        return None

    # Step 2: Get news sentiment for the company
    news_data = get_news_sentiment(company_name)

    # Step 3: Predict future prices using both price history and sentiment
    predictions = predict_price(df, news_data["sentiment_score"])

    # Step 4: A price range for each of the next 7 closes, from how much the stock has been swinging lately
    price_range = predict_range(df)

    # Step 5: Build the full summary response
    summary = {
        "ticker": ticker.upper(),
        "current_price": float(df["Close"].iloc[-1]),
        "open_price": price(df["Open"].iloc[-1]),
        "high_price": price(df["High"].iloc[-1]),
        "low_price": price(df["Low"].iloc[-1]),
        "7_day_predictions": predictions,

        # Low and high price for each of the next 7 closes: the real close should land inside 80% of the time
        "7_day_range": price_range,

        # Trend is Up if the last predicted price is higher than today's closing price
        "predicted_trend": "UP" if predictions[-1] > float(df["Close"].iloc[-1]) else "DOWN",

        # News sentiment date
        "news_sentiment": news_data["sentiment_label"],
        "sentiment_score": news_data["sentiment_score"],
        "recent_headlines": news_data["recent_headlines"],

        # Last 30 days of closing prices for charting
        "historical_closes": df["Close"].tolist()[-30:] # Last 30 days of closing prices
    }

    return summary