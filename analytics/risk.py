"""Risk analytics for trading strategy evaluation.

This module provides risk-adjusted performance measures that are essential
for evaluating whether a strategy's returns adequately compensate for the
risk taken. Key concepts:

- **Maximum Drawdown (MDD)**: Worst peak-to-trough decline — tells you the
  worst historical loss an investor would have experienced.
- **Sharpe Ratio**: Risk-adjusted return using total volatility — the
  industry standard for comparing strategies.
- **Sortino Ratio**: Risk-adjusted return using only downside volatility —
  more appropriate when returns are asymmetrically distributed.
- **Risk-Reward Ratio**: Average win size relative to average loss size.

All annualization uses 365 days by default for crypto (24/7 markets).
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple


class RiskAnalytics:
    """Risk analytics for trading strategies.

    All methods are static so they can be used without instantiation.
    This class acts as a namespace for risk-related calculations.

    Example:
        >>> mdd, dd_series = RiskAnalytics.calculate_max_drawdown(portfolio)
        >>> sharpe = RiskAnalytics.calculate_sharpe_ratio(returns)
    """

    @staticmethod
    def calculate_max_drawdown(
        portfolio_values: pd.Series,
    ) -> Tuple[float, pd.Series]:
        """Calculate Maximum Drawdown (MDD) and the full drawdown series.

        Formula:
            Peak_t       = max(Portfolio_value[0 : t])
            Drawdown_t   = (Portfolio_value_t - Peak_t) / Peak_t
            MDD          = min(Drawdown_t)

        Maximum Drawdown measures the largest peak-to-trough decline in
        portfolio value. It answers: "If I invested at the worst possible
        time, what is the most I would have lost before recovering?"

        Interpretation:
            MDD of -0.20 means the portfolio dropped 20% from its peak.

        Args:
            portfolio_values: Time series of portfolio values.

        Returns:
            Tuple of:
                - max_drawdown (float): The worst drawdown as a negative
                  decimal (e.g., -0.25 = -25%). Returns 0.0 if the series
                  is empty or never declines.
                - drawdown_series (pd.Series): Drawdown at each time step.
        """
        if len(portfolio_values) == 0:
            return 0.0, pd.Series(dtype=float)

        # Running maximum (the "high-water mark")
        cumulative_max = portfolio_values.cummax()

        # Drawdown at each point: how far below the peak we are
        drawdown_series = (portfolio_values - cumulative_max) / cumulative_max

        # Replace any NaN/inf from division (e.g., if peak is 0)
        drawdown_series = drawdown_series.replace([np.inf, -np.inf], 0.0).fillna(0.0)

        max_drawdown = float(drawdown_series.min())
        return max_drawdown, drawdown_series

    @staticmethod
    def calculate_sharpe_ratio(
        returns: pd.Series,
        risk_free_rate: float = 0.02,
        annualization_factor: int = 365,
    ) -> float:
        """Calculate the Sharpe Ratio.

        Formula:
            Sharpe = (E[R] - R_f) / σ(R)  ×  √(annualization_factor)

        Where:
            E[R]   = mean daily return
            R_f    = daily risk-free rate  (annual rate / annualization_factor)
            σ(R)   = standard deviation of daily returns

        The Sharpe Ratio measures how much excess return you receive for
        each unit of total risk. Developed by Nobel laureate William Sharpe.

        Interpretation:
            < 0   = Losing money after adjusting for risk
            0 - 1 = Suboptimal risk-adjusted return
            1 - 2 = Good
            2 - 3 = Very good
            > 3   = Excellent (but verify — may indicate overfitting)

        Note:
            For crypto, we annualize using 365 days since markets trade
            continuously, unlike equities (252 days).

        Args:
            returns: Series of periodic (daily) returns.
            risk_free_rate: Annualized risk-free rate (default 2% = 0.02).
            annualization_factor: Trading days per year (365 for crypto).

        Returns:
            float: Annualized Sharpe Ratio. Returns 0.0 if volatility is zero.
        """
        clean_returns = returns.dropna()
        if len(clean_returns) == 0:
            return 0.0

        # Convert annual risk-free rate to daily
        daily_rf = risk_free_rate / annualization_factor

        excess_returns = clean_returns - daily_rf
        mean_excess = excess_returns.mean()
        std_returns = clean_returns.std()

        if std_returns == 0:
            return 0.0

        sharpe = (mean_excess / std_returns) * np.sqrt(annualization_factor)
        return float(sharpe)

    @staticmethod
    def calculate_sortino_ratio(
        returns: pd.Series,
        risk_free_rate: float = 0.02,
        annualization_factor: int = 365,
    ) -> float:
        """Calculate the Sortino Ratio.

        Formula:
            Sortino = (E[R] - R_f) / σ_down(R)  ×  √(annualization_factor)

        Where:
            σ_down(R) = standard deviation of NEGATIVE returns only

        The Sortino Ratio is a modification of the Sharpe Ratio that only
        considers downside risk. This is important because:
        - Investors don't mind upside volatility (big gains are good!)
        - Only downside moves represent actual risk to the portfolio

        A strategy with high upside volatility and low downside volatility
        will have a Sortino much higher than its Sharpe, indicating it
        captures gains without proportional downside risk.

        Args:
            returns: Series of periodic (daily) returns.
            risk_free_rate: Annualized risk-free rate (default 2%).
            annualization_factor: Trading days per year (365 for crypto).

        Returns:
            float: Annualized Sortino Ratio. Returns 0.0 if no downside
                volatility exists.
        """
        clean_returns = returns.dropna()
        if len(clean_returns) == 0:
            return 0.0

        # Convert annual risk-free rate to daily
        daily_rf = risk_free_rate / annualization_factor

        excess_returns = clean_returns - daily_rf
        mean_excess = excess_returns.mean()

        # Downside deviation: std of only the negative returns
        negative_returns = clean_returns[clean_returns < 0]
        if len(negative_returns) == 0:
            # No negative returns — no downside risk
            return float('inf') if mean_excess > 0 else 0.0

        downside_std = negative_returns.std()
        if downside_std == 0:
            return 0.0

        sortino = (mean_excess / downside_std) * np.sqrt(annualization_factor)
        return float(sortino)

    @staticmethod
    def calculate_risk_reward_ratio(avg_win: float, avg_loss: float) -> float:
        """Calculate the Risk-Reward Ratio.

        Formula:
            Risk-Reward Ratio = Average Win / |Average Loss|

        This tells you how many dollars you win on average for every
        dollar you lose. Combined with win rate, it determines whether
        a strategy is profitable:

            Expected Value = (Win Rate × Avg Win) - (Loss Rate × |Avg Loss|)

        A strategy can be profitable with a low win rate if the risk-reward
        ratio is high enough (trend-following strategies often work this way).

        Interpretation:
            < 1.0 → Losses are larger than wins on average
            = 1.0 → Wins and losses are equal
            > 1.0 → Wins are larger than losses on average
            > 2.0 → Very favorable risk-reward profile

        Args:
            avg_win: Average return of winning trades.
            avg_loss: Average return of losing trades (typically negative).

        Returns:
            float: Risk-reward ratio. Returns 0.0 if avg_loss is zero.
        """
        if avg_loss == 0:
            return 0.0
        return float(abs(avg_win / avg_loss))

    @staticmethod
    def get_risk_summary(
        portfolio_values: pd.Series,
        returns: pd.Series,
        trade_returns: pd.Series,
    ) -> Dict[str, Any]:
        """Generate a complete risk analytics summary.

        Aggregates all risk metrics into a single dictionary for easy
        reporting, visualization, and strategy comparison.

        Args:
            portfolio_values: Time series of portfolio values over the
                backtest period.
            returns: Series of periodic (daily) portfolio returns.
            trade_returns: Series of individual trade returns (one value
                per completed trade).

        Returns:
            Dict with keys:
                - max_drawdown: Worst peak-to-trough decline (decimal)
                - sharpe_ratio: Annualized Sharpe Ratio
                - sortino_ratio: Annualized Sortino Ratio
                - annualized_volatility: Annualized standard deviation
                - risk_reward_ratio: Average win / |average loss|
                - drawdown_series: Full drawdown time series
        """
        # Maximum drawdown
        max_drawdown, drawdown_series = RiskAnalytics.calculate_max_drawdown(
            portfolio_values
        )

        # Sharpe & Sortino ratios
        sharpe = RiskAnalytics.calculate_sharpe_ratio(returns)
        sortino = RiskAnalytics.calculate_sortino_ratio(returns)

        # Annualized volatility (crypto = 365 days)
        clean_returns = returns.dropna()
        annualized_vol = float(clean_returns.std() * np.sqrt(365)) if len(clean_returns) > 0 else 0.0

        # Risk-reward ratio from trade-level data
        winning_trades = trade_returns[trade_returns > 0]
        losing_trades = trade_returns[trade_returns < 0]
        avg_win = float(winning_trades.mean()) if len(winning_trades) > 0 else 0.0
        avg_loss = float(losing_trades.mean()) if len(losing_trades) > 0 else 0.0
        risk_reward = RiskAnalytics.calculate_risk_reward_ratio(avg_win, avg_loss)

        return {
            'max_drawdown': round(max_drawdown, 6),
            'sharpe_ratio': round(sharpe, 4),
            'sortino_ratio': round(sortino, 4),
            'annualized_volatility': round(annualized_vol, 6),
            'risk_reward_ratio': round(risk_reward, 4),
            'drawdown_series': drawdown_series,
        }
