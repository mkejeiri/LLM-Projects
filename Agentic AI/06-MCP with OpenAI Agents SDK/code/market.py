# market.py — Fetches current stock prices from the Polygon.io API
#
# WHAT DOES THIS DO?
# When our trading system needs to know "how much does AMZN cost right now?",
# it calls get_share_price("AMZN") from this module.
#
# WHERE DO PRICES COME FROM?
# Polygon.io is a stock market data provider. They have a free tier that gives
# you end-of-day prices (what stocks closed at yesterday).
# If you have a paid plan, you get near-realtime prices.
#
# WHAT IF I DON'T HAVE A POLYGON API KEY?
# No problem! The code falls back to random prices (1-100) for testing.
# This lets you run the demo without any API key at all.

from polygon import RESTClient
# The official Polygon.io Python library.
# RESTClient handles making HTTP requests to their API.
# You need to install it: pip install polygon-api-client

from dotenv import load_dotenv
# Loads our API keys from the .env file.

import os
# os.getenv() reads environment variables (like API keys).

from datetime import datetime
# For getting today's date (used as a cache key).

import random
# Generates random numbers — used as fallback prices when no API key is set.

from database import write_market, read_market
# Our SQLite cache. We save prices once per day so we don't spam the API.

from functools import lru_cache
# lru_cache is a "memoization" decorator. It remembers the result of a function
# so if you call it again with the same arguments, it returns the cached result
# instantly instead of doing the work again.

from datetime import timezone
# timezone.utc is needed to properly convert timestamps from the Polygon API.

load_dotenv(override=True)

# --- API CONFIGURATION ---
# These come from your .env file. Example:
#   POLYGON_API_KEY=your_key_here
#   POLYGON_PLAN=free
polygon_api_key = os.getenv("POLYGON_API_KEY")
# os.getenv() returns None if the variable isn't set (that's fine — we handle it)

polygon_plan = os.getenv("POLYGON_PLAN")
# Can be: "free" (default), "paid", or "realtime"

# Boolean flags for which API tier we're on
is_paid_polygon = polygon_plan == "paid"
# == compares values. If polygon_plan is "paid", this is True; otherwise False.

is_realtime_polygon = polygon_plan == "realtime"


def is_market_open() -> bool:
    """
    Check if the US stock market is currently open for trading.
    The market is open Mon-Fri, roughly 9:30 AM - 4:00 PM Eastern Time.
    
    Returns: True if open, False if closed.
    """
    client = RESTClient(polygon_api_key)
    market_status = client.get_market_status()
    return market_status.market == "open"


def get_all_share_prices_polygon_eod() -> dict[str, float]:
    """
    Fetch end-of-day (EOD) prices for ALL stocks at once.
    
    This is the most efficient approach — one API call returns ~10,000+ stocks!
    
    "EOD" means: the price each stock closed at on the most recent trading day.
    So on a Monday, you'd get Friday's closing prices.
    
    Returns: {"AMZN": 185.50, "AAPL": 195.20, "TSLA": 178.30, ...}
    
    With much thanks to student Reema R. for fixing the timezone issue!
    """
    client = RESTClient(polygon_api_key)
    # Create a connection to the Polygon API using our key

    # STEP 1: Figure out what the most recent trading day was.
    # We use SPY (an S&P 500 ETF that always trades) as our "probe."
    probe = client.get_previous_close_agg("SPY")[0]
    # get_previous_close_agg returns the most recent close data for a ticker.
    # [0] gets the first (and only) result.
    
    # Convert Polygon's timestamp (milliseconds since 1970) to a date
    last_close = datetime.fromtimestamp(probe.timestamp / 1000, tz=timezone.utc).date()
    # / 1000 converts milliseconds to seconds (Python expects seconds)
    # tz=timezone.utc ensures proper timezone handling
    # .date() strips the time part — we only need the date

    # STEP 2: Get ALL stock prices for that date in one API call
    results = client.get_grouped_daily_aggs(last_close, adjusted=True, include_otc=False)
    # adjusted=True means: account for stock splits and dividends
    # include_otc=False means: skip over-the-counter (penny stocks, etc.)
    
    # STEP 3: Build a dictionary mapping ticker → closing price
    return {result.ticker: result.close for result in results}
    # This is a "dictionary comprehension" — a compact way to build a dict.
    # It's equivalent to:
    #   prices = {}
    #   for result in results:
    #       prices[result.ticker] = result.close
    #   return prices


@lru_cache(maxsize=2)
def get_market_for_prior_date(today):
    """
    Get all stock prices for a given date, with caching.
    
    Cache strategy (two layers):
    1. lru_cache (in-memory): If we already called this with the same date
       in this Python session, return instantly from memory.
    2. SQLite (on-disk): If it's in the database, load from there.
    3. API (network): Only call Polygon if neither cache has the data.
    
    maxsize=2 means: keep the last 2 results in memory. Since 'today' changes
    once per day, this means today + yesterday are always cached.
    
    Args:
        today: Date string like "2025-06-08" (used as cache key)
    """
    market_data = read_market(today)  # Check SQLite database first
    if not market_data:
        # Database doesn't have today's data — fetch from Polygon API
        market_data = get_all_share_prices_polygon_eod()
        write_market(today, market_data)  # Save to database for next time
    return market_data


def get_share_price_polygon_eod(symbol) -> float:
    """
    Get end-of-day price for ONE stock (free tier).
    
    Uses the cached data from get_market_for_prior_date().
    Returns 0.0 if the stock ticker isn't recognized.
    
    Args:
        symbol: Stock ticker like "AMZN", "AAPL", "TSLA"
    """
    today = datetime.now().date().strftime("%Y-%m-%d")
    # Get today's date as a string: "2025-06-08"
    
    market_data = get_market_for_prior_date(today)
    # Get all prices (from cache or API)
    
    return market_data.get(symbol, 0.0)
    # .get(symbol, 0.0) means: return the price, or 0.0 if symbol not found


def get_share_price_polygon_min(symbol) -> float:
    """
    Get near-realtime price for ONE stock (paid tier).
    
    Uses Polygon's "snapshot" endpoint which gives the most recent
    minute-level trading data. Much more current than EOD prices.
    
    Falls back to previous day's close if minute data isn't available
    (e.g., if the market is closed).
    """
    client = RESTClient(polygon_api_key)
    result = client.get_snapshot_ticker("stocks", symbol)
    # "snapshot" = current state of this stock
    
    return result.min.close or result.prev_day.close
    # result.min.close = most recent minute bar's closing price
    # "or" means: if min.close is None/0, use prev_day.close instead


def get_share_price_polygon(symbol) -> float:
    """
    Route to the right Polygon endpoint based on your plan tier.
    Paid plans get minute-level data; free plans get end-of-day.
    """
    if is_paid_polygon:
        return get_share_price_polygon_min(symbol)
    else:
        return get_share_price_polygon_eod(symbol)


def get_share_price(symbol) -> float:
    """
    THE MAIN FUNCTION — Call this to get a stock price.
    
    This is what the rest of the codebase uses. It handles:
    1. If you have a Polygon API key → use real market data
    2. If the API fails → fall back to a random price
    3. If you have no API key at all → use a random price
    
    The random fallback (1-100) means the demo ALWAYS works,
    even without any API key. You'll just get fake prices.
    
    Args:
        symbol: Stock ticker (e.g., "AMZN")
    
    Returns:
        The stock price as a float (e.g., 185.50)
    """
    if polygon_api_key:
        # We have an API key — try to use real market data
        try:
            return get_share_price_polygon(symbol)
        except Exception as e:
            # Something went wrong (network error, rate limit, bad symbol, etc.)
            # "Exception as e" catches ANY error and stores it in variable 'e'
            print(f"Was not able to use the polygon API due to {e}; using a random number")
    
    # Fallback: generate a random price between 1 and 100
    # This lets the demo work without any API configuration
    return float(random.randint(1, 100))
    # random.randint(1, 100) picks a random whole number between 1 and 100
    # float() converts it from integer (100) to decimal (100.0)
