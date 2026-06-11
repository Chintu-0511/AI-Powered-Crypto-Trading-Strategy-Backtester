"""Performance metrics for trading strategy evaluation.

This module provides a comprehensive set of static methods for calculating
key performance indicators (KPIs) used in quantitative trading:

- **Returns**: Daily and cumulative percentage returns
- **Volatility**: Annualized standard deviation of returns
- **Win Rate**: Percentage of profitable trades
- **Profit Factor**: Ratio of gross profits to gross losses
- **Correlation**: Cross-asset return correlations

All formulas use standard financial mathematics conventions.
Crypto-specific adjustments (e.g., 365-day annualization) are applied
since crypto markets trade 24/7/365, unlike traditional equity markets
which use 252 trading days.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any


class PerformanceMetrics:
    """Calculate trading strategy performance metrics.

    All methods are static so they can be used without instantiation.
    This class acts as a namespace for performance-related calculations.

    Example:
        >>> returns = PerformanceMetrics.calculate_returns(price_df)
        >>> vol = PerformanceMetrics.calculate_volatility(returns)
    """

    @staticmethod
    def calculate_returns(df: pd.DataFrame) -> pd.Series:
        """Calculate daily percentage returns from close prices.

        Formula:
            r_t = (P_t - P_{t-1}) / P_{t-1}

        Where:
            P_t = closing price at time t
            r_t = return at time t

        The first value will be NaN since there is no previous price
        to compute a return from.

        Args:
            df: DataFrame with a 'close' column containing price data.

        Returns:
            pd.Series: Daily percentage returns (e.g., 0.05 = 5% gain).
        """
        return df['close'].pct_change()

    @staticmethod
    def calculate_cumulative_returns(returns: pd.Series) -> pd.Series:
        """Calculate cumulative returns over time.

        Formula:
            CR_t = ∏(1 + r_i) for i=1..t, then subtract 1

        This computes the compounded total return. For example, if a
        strategy returns +10% then -5%, the cumulative return is:
            (1.10)(0.95) - 1 = 0.045 = 4.5%  (not simply 10% - 5% = 5%)

        Args:
            returns: Series of periodic returns (NaN values are filled with 0).

        Returns:
            pd.Series: Cumulative return at each time step.
        """
        return (1 + returns.fillna(0)).cumprod() - 1

    @staticmethod
    def rolling_statistics(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
        """Calculate rolling mean and standard deviation of returns.

        Rolling statistics help visualize how a strategy's risk and return
        profile changes over time. A common window is 20 periods (roughly
        one trading month in traditional markets).

        Args:
            df: DataFrame with a 'close' column.
            window: Number of periods for the rolling window (default 20).

        Returns:
            pd.DataFrame: Copy of input with added 'rolling_mean' and
                'rolling_std' columns computed from daily returns.
        """
        result = df.copy()
        returns = result['close'].pct_change()
        result['rolling_mean'] = returns.rolling(window=window).mean()
        result['rolling_std'] = returns.rolling(window=window).std()
        return result

    @staticmethod
    def calculate_volatility(
        returns: pd.Series, annualization_factor: int = 365
    ) -> float:
        """Calculate annualized volatility.

        Formula:
            σ_annual = σ_daily × √(annualization_factor)

        Where:
            σ_daily = standard deviation of daily returns
            annualization_factor = number of trading days per year

        Volatility measures the dispersion of returns. Higher volatility
        means higher risk. For crypto we use 365 (markets never close),
        while stocks typically use 252 trading days.

        Args:
            returns: Series of periodic returns.
            annualization_factor: Trading days per year (365 for crypto).

        Returns:
            float: Annualized volatility as a decimal (e.g., 0.80 = 80%).
        """
        daily_std = returns.dropna().std()
        return float(daily_std * np.sqrt(annualization_factor))

    @staticmethod
    def calculate_win_rate(trade_returns: pd.Series) -> float:
        """Calculate the win rate of a trading strategy.

        Formula:
            Win Rate = (Number of Winning Trades / Total Trades) × 100

        A "winning trade" is any trade with a return > 0.
        Win rate alone doesn't determine profitability — a strategy with
        a 30% win rate can still be profitable if winners are much larger
        than losers (high risk-reward ratio).

        Args:
            trade_returns: Series of returns per trade.

        Returns:
            float: Win rate as a percentage (e.g., 55.0 = 55%).
                Returns 0.0 if there are no trades.
        """
        if len(trade_returns) == 0:
            return 0.0
        winning_trades = (trade_returns > 0).sum()
        return float(winning_trades / len(trade_returns) * 100)

    @staticmethod
    def calculate_profit_factor(trade_returns: pd.Series) -> float:
        """Calculate the profit factor of a trading strategy.

        Formula:
            Profit Factor = Σ(Profits) / |Σ(Losses)|

        Where:
            Profits = sum of all positive trade returns
            Losses = sum of all negative trade returns

        Interpretation:
            PF > 1.0 → Strategy is profitable overall
            PF > 2.0 → Very good strategy
            PF < 1.0 → Strategy is losing money

        Args:
            trade_returns: Series of returns per trade.

        Returns:
            float: Profit factor ratio. Returns 0.0 if no trades or no losses.
        """
        if len(trade_returns) == 0:
            return 0.0

        gross_profits = trade_returns[trade_returns > 0].sum()
        gross_losses = abs(trade_returns[trade_returns < 0].sum())

        if gross_losses == 0:
            # No losing trades — infinite profit factor, cap at a large number
            return float('inf') if gross_profits > 0 else 0.0

        return float(gross_profits / gross_losses)

    @staticmethod
    def calculate_average_trade_return(trade_returns: pd.Series) -> float:
        """Calculate the average return per trade.

        This is the arithmetic mean of all trade returns. It gives a quick
        sense of the expected return for any single trade.

        Args:
            trade_returns: Series of returns per trade.

        Returns:
            float: Average trade return as a decimal. Returns 0.0 if no trades.
        """
        if len(trade_returns) == 0:
            return 0.0
        return float(trade_returns.mean())

    @staticmethod
    def calculate_correlation_matrix(
        dataframes: Dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        """Calculate the correlation matrix between multiple assets' returns.

        Correlation measures how assets move relative to each other:
            +1.0 = perfectly correlated (move together)
             0.0 = uncorrelated (independent)
            -1.0 = perfectly inversely correlated (move oppositely)

        Useful for portfolio diversification — holding assets with low
        correlation reduces overall portfolio risk.

        Args:
            dataframes: Dictionary mapping asset names to DataFrames,
                each containing a 'close' column.

        Returns:
            pd.DataFrame: Correlation matrix of daily returns.
        """
        returns_dict: Dict[str, pd.Series] = {}
        for name, df in dataframes.items():
            returns_dict[name] = df['close'].pct_change()

        returns_df = pd.DataFrame(returns_dict)
        return returns_df.corr()

    @staticmethod
    def get_summary(
        portfolio_values: pd.Series,
        trade_returns: pd.Series,
        initial_capital: float = 10000.0,
    ) -> Dict[str, Any]:
        """Generate a complete performance summary dictionary.

        Aggregates all key performance metrics into a single dictionary
        for easy reporting and comparison.

        Args:
            portfolio_values: Time series of portfolio values.
            trade_returns: Series of individual trade returns.
            initial_capital: Starting portfolio value (default $10,000).

        Returns:
            Dict with keys:
                - total_return: Absolute dollar return
                - total_return_pct: Percentage return
                - num_trades: Total number of trades executed
                - win_rate: Percentage of winning trades
                - profit_factor: Ratio of gross profits to gross losses
                - avg_trade_return: Mean return per trade
                - best_trade: Highest single-trade return
                - worst_trade: Lowest single-trade return
                - final_value: Ending portfolio value
        """
        final_value = float(portfolio_values.iloc[-1]) if len(portfolio_values) > 0 else initial_capital
        total_return = final_value - initial_capital
        total_return_pct = (total_return / initial_capital) * 100 if initial_capital != 0 else 0.0

        num_trades = len(trade_returns)
        best_trade = float(trade_returns.max()) if num_trades > 0 else 0.0
        worst_trade = float(trade_returns.min()) if num_trades > 0 else 0.0

        return {
            'total_return': round(total_return, 2),
            'total_return_pct': round(total_return_pct, 2),
            'num_trades': num_trades,
            'win_rate': round(
                PerformanceMetrics.calculate_win_rate(trade_returns), 2
            ),
            'profit_factor': round(
                PerformanceMetrics.calculate_profit_factor(trade_returns), 4
            ),
            'avg_trade_return': round(
                PerformanceMetrics.calculate_average_trade_return(trade_returns), 6
            ),
            'best_trade': round(best_trade, 6),
            'worst_trade': round(worst_trade, 6),
            'final_value': round(final_value, 2),
        }
