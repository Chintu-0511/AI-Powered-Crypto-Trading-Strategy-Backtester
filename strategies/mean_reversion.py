"""
Mean Reversion Strategy
====================================

Financial Concept — Mean Reversion
------------------------------------
**Mean reversion** is a financial theory stating that asset prices tend to
revert (return) to their long-term average over time.  When a price deviates
significantly from its historical mean, the theory predicts it will eventually
move back toward that mean.

Think of it like a rubber band: the further you stretch it from its resting
position, the stronger the force pulling it back.

How It Works in Practice
-------------------------
1. We compute a **rolling mean** (moving average) over the last *N* periods.
   This represents the "fair value" the price tends to gravitate toward.

2. We measure how far the current price has deviated from that mean using a
   **z-score**:

       z = (price - rolling_mean) / rolling_std

   where ``rolling_std`` is the rolling standard deviation over the same
   *N*-period window.

Understanding Z-Scores and Standard Deviations
------------------------------------------------
    * A **z-score** tells you how many **standard deviations** a data point is
      away from the mean.
    * **z = 0** → the price is exactly at its rolling mean.
    * **z = -2** → the price is **2 standard deviations below** the mean.
      Statistically, values this extreme occur only ~2.3 % of the time in a
      normal distribution, suggesting the asset may be **oversold**.
    * **z = +2** → the price is **2 standard deviations above** the mean,
      suggesting the asset may be **overbought**.

Signal Logic
--------------
    * **BUY (signal = 1.0)** when ``z_score < z_entry`` (default -2.0):
      The price is unusually low relative to its recent history — we expect it
      to revert upward.
    * **SELL / EXIT (signal = 0.0)** when ``z_score > z_exit`` (default +2.0):
      The price is unusually high — we expect it to revert downward, so we
      close the long position (or go short if the system allows).

Why This Works in Ranging Markets
-----------------------------------
    * In a **ranging (sideways) market**, prices oscillate around a relatively
      stable mean.  Mean reversion strategies thrive here because the "rubber
      band" effect is strong and consistent.
    * In a **trending market**, the mean keeps shifting and the price may stay
      at extreme z-scores for extended periods, causing mean reversion
      strategies to generate premature and losing signals.
    * Therefore, this strategy is best combined with a **regime filter** that
      detects trending vs. ranging conditions (e.g., ADX indicator).

Limitations
-----------
    * **Trend risk**: A strong trend can keep the z-score extreme for much
      longer than expected, leading to large drawdowns.
    * **Parameter sensitivity**: The choice of window, z_entry, and z_exit
      significantly affects performance and must be tuned per asset and
      timeframe.
    * **Assumption of normality**: Z-scores assume returns are approximately
      normally distributed; crypto returns often have *fat tails*.

Usage:
    from strategies.mean_reversion import MeanReversion

    strategy = MeanReversion(window=20, z_entry=-2.0, z_exit=2.0)
    df_signals = strategy.generate_signals(price_df)
"""

import pandas as pd


class MeanReversion:
    """Mean Reversion trading strategy based on z-score deviations.

    The strategy buys when the price drops significantly below its rolling
    mean (oversold) and sells when it rises significantly above it (overbought).

    Attributes
    ----------
    window : int
        Lookback period for the rolling mean and standard deviation.
    z_entry : float
        Z-score threshold below which a BUY signal is generated (should be
        negative, e.g. -2.0).
    z_exit : float
        Z-score threshold above which a SELL / EXIT signal is generated
        (should be positive, e.g. +2.0).
    name : str
        Human-readable name of the strategy instance.

    Examples
    --------
    >>> strategy = MeanReversion(window=20, z_entry=-2.0, z_exit=2.0)
    >>> df_with_signals = strategy.generate_signals(ohlcv_df)
    >>> print(df_with_signals[['close', 'z_score', 'signal', 'position']])
    """

    def __init__(
        self,
        window: int = 20,
        z_entry: float = -2.0,
        z_exit: float = 2.0,
    ) -> None:
        """Initialise the Mean Reversion strategy.

        Parameters
        ----------
        window : int, default ``20``
            Number of periods for the rolling mean and rolling standard
            deviation calculations.  Typical values range from 15 to 30 for
            daily data.
        z_entry : float, default ``-2.0``
            Z-score threshold that triggers a BUY signal.  A more negative
            value means you wait for a deeper dip before entering (fewer but
            higher-conviction trades).
        z_exit : float, default ``2.0``
            Z-score threshold that triggers a SELL / EXIT signal.  A higher
            value means you let winners run further before closing.

        Raises
        ------
        ValueError
            If ``z_entry >= z_exit`` (entry threshold must be below exit
            threshold for the logic to make sense).
        """
        if z_entry >= z_exit:
            raise ValueError(
                f"z_entry ({z_entry}) must be less than z_exit ({z_exit})."
            )

        self.window: int = window
        self.z_entry: float = z_entry
        self.z_exit: float = z_exit
        self.name: str = (
            f"Mean_Reversion(w={window},z_entry={z_entry},z_exit={z_exit})"
        )

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate trading signals from OHLCV price data.

        Signal Logic
        -------------
        1. Compute **rolling_mean** over the last ``window`` closing prices.
        2. Compute **rolling_std** (standard deviation) over the same window.
        3. Compute **z_score** = (close - rolling_mean) / rolling_std.
        4. Set ``signal = 1.0`` (BUY / LONG) when ``z_score < z_entry``.
        5. Set ``signal = 0.0`` (SELL / EXIT) when ``z_score > z_exit``.
        6. Between the thresholds the signal retains its previous value
           (hysteresis), preventing excessive switching.
        7. The ``position`` column is the first difference of ``signal``,
           producing discrete trade actions.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain at least a ``'close'`` column with float prices.
            Typically produced by :func:`data_fetcher.fetch_binance_data`.

        Returns
        -------
        pd.DataFrame
            A *copy* of the input DataFrame with the following columns added:

            * ``rolling_mean`` – Rolling mean of the close price.
            * ``rolling_std``  – Rolling standard deviation of the close price.
            * ``z_score``      – Standardised deviation from the rolling mean.
            * ``signal``       – Binary regime indicator (1.0 = long, 0.0 = flat).
            * ``position``     – Discrete trade action (+1 = BUY, -1 = SELL, 0 = HOLD).

        Notes
        -----
        The first ``window - 1`` rows will contain ``NaN`` values for the
        rolling statistics and derived columns.
        """
        # Work on a copy to avoid mutating the caller's DataFrame
        signals: pd.DataFrame = df.copy()

        # -----------------------------------------------------------------
        # Step 1: Rolling mean — the "fair value" the price reverts toward
        # -----------------------------------------------------------------
        signals["rolling_mean"] = signals["close"].rolling(
            window=self.window, min_periods=self.window
        ).mean()

        # -----------------------------------------------------------------
        # Step 2: Rolling standard deviation — measures recent volatility
        # -----------------------------------------------------------------
        signals["rolling_std"] = signals["close"].rolling(
            window=self.window, min_periods=self.window
        ).std()

        # -----------------------------------------------------------------
        # Step 3: Z-score — how many std devs the price is from its mean
        # -----------------------------------------------------------------
        # A large negative z-score ⇒ price far below average (oversold)
        # A large positive z-score ⇒ price far above average (overbought)
        signals["z_score"] = (
            (signals["close"] - signals["rolling_mean"]) / signals["rolling_std"]
        )

        # -----------------------------------------------------------------
        # Steps 4-6: Generate the signal with hysteresis
        # -----------------------------------------------------------------
        # We iterate forward to implement the hysteresis logic:
        #   - Once we enter LONG (signal=1), we stay long until z > z_exit.
        #   - Once we exit (signal=0), we stay flat until z < z_entry.
        # For efficiency on typical backtest sizes (< 10k rows) a vectorised
        # approach with forward-fill is used.

        # Start with NaN so ffill can propagate previous state
        signals["signal"] = float("nan")

        # Mark rows where we should definitely be LONG (oversold)
        signals.loc[signals["z_score"] < self.z_entry, "signal"] = 1.0

        # Mark rows where we should definitely be FLAT (overbought)
        signals.loc[signals["z_score"] > self.z_exit, "signal"] = 0.0

        # Forward-fill the NaN gaps: keep the last known signal state
        # (this implements the hysteresis — between thresholds, do nothing)
        signals["signal"] = signals["signal"].ffill().fillna(0.0)

        # -----------------------------------------------------------------
        # Step 7: Derive discrete trade actions
        # -----------------------------------------------------------------
        # diff() turns the continuous signal into trade events:
        #   0→1 = +1 (BUY),  1→0 = -1 (SELL),  same = 0 (HOLD)
        signals["position"] = signals["signal"].diff()

        return signals
