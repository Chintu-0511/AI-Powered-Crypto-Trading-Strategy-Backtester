"""
Moving Average Crossover Strategy
====================================

Financial Concept — Moving Averages
------------------------------------
A **moving average (MA)** is a widely-used technical indicator that smooths
out price data by creating a constantly updated average price over a specified
number of periods.  It helps traders identify the *direction of the trend*
while filtering out short-term price noise.

There are two main types:
    * **SMA (Simple Moving Average)**: The arithmetic mean of the last *N* prices.
    * **EMA (Exponential Moving Average)**: Gives more weight to recent prices.

This module uses the **SMA** variant for clarity and simplicity.

How the Crossover Strategy Works
---------------------------------
The strategy tracks two moving averages simultaneously:

    1. **Short-window MA** (fast line, e.g. 20 periods):
       Reacts quickly to recent price changes.
    2. **Long-window MA** (slow line, e.g. 50 periods):
       Reacts slowly and represents the broader trend.

Trading signals are generated when the two lines *cross*:

    * **Golden Cross** (BUY signal):
      The short MA crosses *above* the long MA, suggesting upward momentum
      is building and a bullish trend may be starting.

    * **Death Cross** (SELL signal):
      The short MA crosses *below* the long MA, suggesting downward momentum
      is building and a bearish trend may be beginning.

Why MA(20, 50) is Popular
--------------------------
    * **20 periods ≈ 1 trading month** (roughly 4 weeks of weekdays) — it
      captures the medium-term momentum.
    * **50 periods ≈ 1 trading quarter** — it captures the longer-term trend.
    * The pair strikes a balance: short enough to catch trends early, but long
      enough to avoid excessive *whipsaw* (false signals in choppy markets).
    * On daily crypto charts (which trade 24/7), 20-day and 50-day MAs remain
      sensible because they map to roughly 3 weeks and 7 weeks of data.

Limitations
-----------
    * **Lagging indicator**: Moving averages are based on past prices and will
      always react *after* the trend has already started.
    * **Whipsaws in ranging markets**: In sideways / choppy markets the MAs
      cross back and forth frequently, generating many false signals.
    * Works best in **trending markets** with clear directional moves.

Usage:
    from strategies.moving_average import MovingAverageCrossover

    strategy = MovingAverageCrossover(short_window=20, long_window=50)
    df_signals = strategy.generate_signals(price_df)
"""

import pandas as pd


class MovingAverageCrossover:
    """Moving Average Crossover trading strategy.

    This strategy generates BUY and SELL signals based on the crossover
    of a fast (short-window) and slow (long-window) simple moving average.

    Attributes
    ----------
    short_window : int
        Lookback period for the fast moving average.
    long_window : int
        Lookback period for the slow moving average.
    name : str
        Human-readable name of the strategy instance (includes parameters).

    Examples
    --------
    >>> strategy = MovingAverageCrossover(short_window=10, long_window=30)
    >>> df_with_signals = strategy.generate_signals(ohlcv_df)
    >>> print(df_with_signals[['close', 'MA_short', 'MA_long', 'signal', 'position']])
    """

    def __init__(self, short_window: int = 20, long_window: int = 50) -> None:
        """Initialise the strategy with moving-average window sizes.

        Parameters
        ----------
        short_window : int, default ``20``
            Number of periods for the fast (short) moving average.
            Smaller values make the MA more responsive to recent prices.
        long_window : int, default ``50``
            Number of periods for the slow (long) moving average.
            Larger values produce a smoother line that tracks the trend.

        Raises
        ------
        ValueError
            If ``short_window >= long_window`` (the fast MA must be shorter
            than the slow MA for the crossover logic to be meaningful).
        """
        if short_window >= long_window:
            raise ValueError(
                f"short_window ({short_window}) must be less than "
                f"long_window ({long_window})."
            )

        self.short_window: int = short_window
        self.long_window: int = long_window
        self.name: str = f"MA_Crossover({short_window},{long_window})"

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate trading signals from OHLCV price data.

        Signal Logic
        -------------
        1. Compute the **short MA** (fast line) over ``short_window`` periods.
        2. Compute the **long MA** (slow line) over ``long_window`` periods.
        3. When short MA **> long MA** → ``signal = 1.0`` (bullish regime).
           When short MA **≤ long MA** → ``signal = 0.0`` (bearish regime).
        4. The ``position`` column is the *first difference* of ``signal``:
           * ``+1.0`` → **BUY** (transition from bearish to bullish = golden cross)
           * ``-1.0`` → **SELL** (transition from bullish to bearish = death cross)
           * ``0.0``  → **HOLD** (no change in regime)

        Parameters
        ----------
        df : pd.DataFrame
            Must contain at least a ``'close'`` column with float prices.
            Typically produced by :func:`data_fetcher.fetch_binance_data`.

        Returns
        -------
        pd.DataFrame
            A *copy* of the input DataFrame with the following columns added:

            * ``MA_short`` – Short-window simple moving average.
            * ``MA_long``  – Long-window simple moving average.
            * ``signal``   – Binary regime indicator (1.0 = bullish, 0.0 = bearish).
            * ``position`` – Discrete trade action (+1 = BUY, -1 = SELL, 0 = HOLD).

        Notes
        -----
        The first ``long_window - 1`` rows will contain ``NaN`` values for
        ``MA_long`` (and consequently for ``signal`` / ``position``) because
        there is insufficient data to compute the rolling window.
        """
        # Work on a copy so we never mutate the caller's data
        signals: pd.DataFrame = df.copy()

        # -----------------------------------------------------------------
        # Step 1 & 2: Compute Simple Moving Averages
        # -----------------------------------------------------------------
        # .rolling(window).mean() computes the SMA over the last *window*
        # closing prices.  The first (window - 1) values will be NaN.
        signals["MA_short"] = signals["close"].rolling(
            window=self.short_window, min_periods=1
        ).mean()

        signals["MA_long"] = signals["close"].rolling(
            window=self.long_window, min_periods=1
        ).mean()

        # -----------------------------------------------------------------
        # Step 3: Generate the binary signal
        # -----------------------------------------------------------------
        # 1.0 → "we want to be LONG" (short MA is above long MA)
        # 0.0 → "we want to be OUT / FLAT"
        signals["signal"] = 0.0
        signals.loc[
            signals["MA_short"] > signals["MA_long"], "signal"
        ] = 1.0

        # -----------------------------------------------------------------
        # Step 4: Derive trade actions via first-difference
        # -----------------------------------------------------------------
        # diff() turns the continuous signal into discrete trade events:
        #   0→1 = +1 (BUY),  1→0 = -1 (SELL),  same = 0 (HOLD)
        signals["position"] = signals["signal"].diff()

        return signals
