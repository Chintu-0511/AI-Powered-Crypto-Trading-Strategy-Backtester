"""
Binance Historical Data Downloader
====================================

This module fetches historical cryptocurrency OHLCV (Open, High, Low, Close, Volume)
data from the Binance public REST API. No API key is required for public market data.

OHLCV Data Explained (for beginners):
    - Open:   The price at the start of a time period (candle)
    - High:   The highest price reached during that period
    - Low:    The lowest price reached during that period
    - Close:  The price at the end of that period
    - Volume: Total quantity of the asset traded during that period

The data is returned as a pandas DataFrame indexed by timestamp, which makes it
easy to perform time-series analysis, compute technical indicators, and feed
into backtesting engines.

Usage:
    from data_fetcher import fetch_binance_data, save_data, load_data

    df = fetch_binance_data(symbol='BTCUSDT', interval='1d', limit=365)
    filepath = save_data(df, symbol='BTCUSDT', interval='1d')
    df_loaded = load_data(filepath)
"""

import os
import requests
import pandas as pd


# ---------------------------------------------------------------------------
# Binance public REST API endpoint for candlestick / kline data.
# Docs: https://binance-docs.github.io/apidocs/spot/en/#kline-candlestick-data
# ---------------------------------------------------------------------------
BINANCE_KLINES_URL: str = "https://api.binance.com/api/v3/klines"


def fetch_binance_data(
    symbol: str = "BTCUSDT",
    interval: str = "1d",
    limit: int = 500,
) -> pd.DataFrame:
    """Fetch historical candlestick (kline) data from the Binance public API.

    Binance returns each candlestick as a list of values. We extract the first
    six fields (timestamp, open, high, low, close, volume) and discard the
    rest (quote-asset volume, number of trades, taker metrics, etc.) because
    they are not needed for basic strategy backtesting.

    Parameters
    ----------
    symbol : str, default ``'BTCUSDT'``
        The trading pair symbol on Binance (e.g. ``'ETHUSDT'``, ``'SOLUSDT'``).
        Must be a valid Binance spot-market symbol.
    interval : str, default ``'1d'``
        Candlestick interval.  Common values:
        ``'1h'`` (1 hour), ``'4h'`` (4 hours), ``'1d'`` (1 day).
    limit : int, default ``500``
        Number of candlesticks to retrieve (max 1000 per Binance docs).

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``['open', 'high', 'low', 'close', 'volume']``
        and a ``DatetimeIndex`` named ``'timestamp'``.

    Raises
    ------
    requests.exceptions.HTTPError
        If the Binance API returns a non-200 status code.
    ValueError
        If the API response cannot be parsed into the expected format.

    Examples
    --------
    >>> df = fetch_binance_data('BTCUSDT', '1d', 30)
    >>> print(df.head())
    """

    # -- Build request parameters --
    params: dict = {
        "symbol": symbol,
        "interval": interval,
        "limit": limit,
    }

    # -- Call the Binance REST API --
    response = requests.get(BINANCE_KLINES_URL, params=params, timeout=30)
    response.raise_for_status()  # Raise an HTTPError for bad responses (4xx/5xx)

    raw_data: list = response.json()

    if not raw_data:
        raise ValueError(
            f"No data returned from Binance for symbol='{symbol}', "
            f"interval='{interval}', limit={limit}."
        )

    # -- Parse raw kline data into a DataFrame --
    # Each kline is a list:
    #   [0] Open time (ms), [1] Open, [2] High, [3] Low, [4] Close,
    #   [5] Volume, [6] Close time, [7] Quote asset volume, ...
    # We only keep [0]-[5].
    df = pd.DataFrame(
        raw_data,
        columns=[
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "_close_time",
            "_quote_vol",
            "_num_trades",
            "_taker_buy_base",
            "_taker_buy_quote",
            "_ignore",
        ],
    )

    # Keep only the columns we need
    df = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()

    # -- Convert types --
    # Binance returns timestamps in milliseconds since epoch (Unix time).
    # We convert to human-readable datetime objects.
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")

    # Prices and volumes come as strings from the API; cast to float.
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)

    # -- Set timestamp as the index for time-series operations --
    df.set_index("timestamp", inplace=True)

    print(f"[data_fetcher] Fetched {len(df)} candles for {symbol} ({interval}).")
    return df


def save_data(df: pd.DataFrame, symbol: str, interval: str) -> str:
    """Save a DataFrame of OHLCV data to a CSV file in the ``data/`` directory.

    The file is stored as ``data/{symbol}_{interval}_data.csv`` so that
    multiple datasets can coexist without overwriting each other.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV DataFrame (as returned by :func:`fetch_binance_data`).
    symbol : str
        Trading pair symbol (e.g. ``'BTCUSDT'``).
    interval : str
        Candlestick interval (e.g. ``'1d'``).

    Returns
    -------
    str
        Absolute file path of the saved CSV.

    Examples
    --------
    >>> filepath = save_data(df, 'BTCUSDT', '1d')
    >>> print(filepath)  # e.g. 'data/BTCUSDT_1d_data.csv'
    """

    # Create data/ directory if it doesn't exist
    os.makedirs("data", exist_ok=True)

    filename: str = f"{symbol}_{interval}_data.csv"
    filepath: str = os.path.join("data", filename)

    df.to_csv(filepath)
    print(f"[data_fetcher] Saved {len(df)} rows to '{filepath}'.")
    return filepath


def load_data(filepath: str) -> pd.DataFrame:
    """Load OHLCV data from a previously saved CSV file.

    Parameters
    ----------
    filepath : str
        Path to the CSV file (e.g. ``'data/BTCUSDT_1d_data.csv'``).

    Returns
    -------
    pd.DataFrame
        DataFrame with a ``DatetimeIndex`` named ``'timestamp'`` and
        float-typed OHLCV columns.

    Raises
    ------
    FileNotFoundError
        If *filepath* does not exist.

    Examples
    --------
    >>> df = load_data('data/BTCUSDT_1d_data.csv')
    >>> print(df.dtypes)
    """

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: '{filepath}'")

    df = pd.DataFrame(
        pd.read_csv(filepath, parse_dates=["timestamp"], index_col="timestamp")
    )

    print(f"[data_fetcher] Loaded {len(df)} rows from '{filepath}'.")
    return df


def get_available_symbols() -> list[str]:
    """Return the list of supported trading pair symbols.

    These are the most liquid crypto pairs available on Binance and
    represent the major market segments:

    * **BTCUSDT** – Bitcoin, the original and largest cryptocurrency.
    * **ETHUSDT** – Ethereum, the leading smart-contract platform.
    * **SOLUSDT** – Solana, a high-throughput layer-1 blockchain.

    Returns
    -------
    list[str]
        Supported Binance trading pair symbols.
    """
    return ["BTCUSDT", "ETHUSDT", "SOLUSDT"]


def get_available_intervals() -> list[str]:
    """Return the list of supported candlestick intervals.

    Different intervals suit different trading styles:

    * ``'1h'`` – **Intraday trading**: captures short-term price moves.
    * ``'4h'`` – **Swing trading**: balances noise vs. signal.
    * ``'1d'`` – **Position / trend trading**: smooths out intraday noise.

    Returns
    -------
    list[str]
        Supported Binance kline intervals.
    """
    return ["1h", "4h", "1d"]


# ---------------------------------------------------------------------------
# Demo / CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  Binance Historical Data Downloader — Demo")
    print("=" * 60)

    # Fetch the last 500 daily candles for Bitcoin / USDT
    demo_symbol: str = "BTCUSDT"
    demo_interval: str = "1d"

    df = fetch_binance_data(symbol=demo_symbol, interval=demo_interval, limit=500)
    print(f"\nFirst 5 rows:\n{df.head()}")
    print(f"\nLast 5 rows:\n{df.tail()}")
    print(f"\nDataFrame shape : {df.shape}")
    print(f"Index dtype     : {df.index.dtype}")
    print(f"Column dtypes   :\n{df.dtypes}")

    # Save to CSV and reload to verify round-trip integrity
    filepath = save_data(df, demo_symbol, demo_interval)
    df_reloaded = load_data(filepath)
    print(f"\nReloaded shape  : {df_reloaded.shape}")
    print(f"Data matches    : {df.equals(df_reloaded)}")

    print("\nAvailable symbols  :", get_available_symbols())
    print("Available intervals:", get_available_intervals())
    print("\n✅ Demo complete.")
