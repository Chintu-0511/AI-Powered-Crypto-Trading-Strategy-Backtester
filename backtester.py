"""Backtesting engine for crypto trading strategies.

This module provides a reusable backtesting framework that:
1. Takes historical OHLCV data and a strategy object
2. Simulates trading by applying strategy signals to price data
3. Tracks portfolio value over time
4. Generates a detailed trade log (entry/exit dates, P&L)
5. Calculates comprehensive performance and risk metrics

Key Design Decisions:
- **Look-ahead bias prevention**: Signals are shifted by 1 period before
  applying to returns, ensuring we only trade on PAST information.
- **No fractional shares**: We assume the full portfolio is allocated to
  each position (all-in / all-out for simplicity).
- **Transaction costs**: Not included by default — can be added via
  strategy signal adjustments.

Usage:
    >>> from backtester import Backtester
    >>> bt = Backtester(initial_capital=10000.0)
    >>> results = bt.run(price_data, my_strategy)
    >>> print(results['performance'])
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List

from analytics.metrics import PerformanceMetrics
from analytics.risk import RiskAnalytics


class Backtester:
    """A reusable backtesting engine for trading strategies.

    The backtester simulates trading a strategy on historical data.
    It tracks portfolio value, generates trade logs, and calculates
    comprehensive performance and risk metrics.

    Attributes:
        initial_capital: Starting portfolio value in USD.
        results: Dictionary of backtest results (populated after run()).

    Example:
        >>> bt = Backtester(initial_capital=10000.0)
        >>> results = bt.run(df, sma_crossover_strategy)
        >>> print(f"Return: {results['performance']['total_return_pct']:.2f}%")
        >>> print(f"Sharpe: {results['risk']['sharpe_ratio']:.2f}")
    """

    def __init__(self, initial_capital: float = 10000.0) -> None:
        """Initialize the Backtester.

        Args:
            initial_capital: Starting portfolio value in USD (default $10,000).
        """
        self.initial_capital = initial_capital
        self.results: Optional[Dict[str, Any]] = None

    def run(self, df: pd.DataFrame, strategy: Any) -> Dict[str, Any]:
        """Run a backtest on historical data with a given strategy.

        This is the main entry point. It orchestrates the full backtest:
        signal generation → return calculation → portfolio tracking →
        trade logging → metric computation.

        Args:
            df: DataFrame with OHLCV data. Must contain at least a 'close'
                column. Index should be datetime or sequential.
            strategy: Strategy object that implements a
                ``generate_signals(df) -> pd.DataFrame`` method. The returned
                DataFrame must contain a 'signal' column with values:
                    1  = long position (buy / hold)
                    0  = no position (flat / cash)
                   -1  = short position (optional)

        Returns:
            Dictionary with all backtest results:
                - 'data': DataFrame with signals, returns, and portfolio values
                - 'portfolio_values': Series of portfolio values over time
                - 'trade_log': DataFrame of all individual trades
                - 'performance': Dict of performance metrics
                - 'risk': Dict of risk metrics
                - 'strategy_name': Name of the strategy class

        Raises:
            ValueError: If the DataFrame is empty or missing 'close' column.
            AttributeError: If strategy doesn't have generate_signals method.
        """
        # --- Input Validation ---
        if df is None or df.empty:
            raise ValueError("Input DataFrame is empty or None.")
        if 'close' not in df.columns:
            raise ValueError("DataFrame must contain a 'close' column.")
        if not hasattr(strategy, 'generate_signals'):
            raise AttributeError(
                "Strategy must implement a 'generate_signals(df)' method."
            )

        # --- Step 1: Generate Trading Signals ---
        # The strategy analyzes prices and returns a DataFrame with a
        # 'signal' column (1 = long, 0 = flat, -1 = short).
        data = strategy.generate_signals(df.copy())

        if 'signal' not in data.columns:
            raise ValueError(
                "Strategy's generate_signals() must return a DataFrame "
                "with a 'signal' column."
            )

        # --- Step 2: Calculate Daily Returns ---
        # r_t = (P_t - P_{t-1}) / P_{t-1}
        data['daily_returns'] = PerformanceMetrics.calculate_returns(data)

        # --- Step 3: Calculate Strategy Returns ---
        # CRITICAL: Shift signal by 1 to avoid look-ahead bias.
        # We can only act on yesterday's signal, not today's.
        # If today's signal says "buy" based on today's close, we can only
        # execute at tomorrow's price. Shifting handles this.
        data['strategy_returns'] = data['signal'].shift(1) * data['daily_returns']

        # Fill NaN strategy returns with 0 (first row has no previous signal)
        data['strategy_returns'] = data['strategy_returns'].fillna(0)

        # --- Step 4: Calculate Portfolio Value ---
        # Portfolio_t = Capital × ∏(1 + strategy_return_i) for i=1..t
        data['portfolio_value'] = (
            self.initial_capital * (1 + data['strategy_returns']).cumprod()
        )

        portfolio_values = data['portfolio_value']

        # --- Step 5: Generate Trade Log ---
        trade_log = self.get_trade_log(data)

        # Extract trade returns for metric calculations
        if len(trade_log) > 0 and 'return_pct' in trade_log.columns:
            trade_returns = trade_log['return_pct']
        else:
            trade_returns = pd.Series(dtype=float)

        # --- Step 6: Calculate Performance Metrics ---
        performance = PerformanceMetrics.get_summary(
            portfolio_values=portfolio_values,
            trade_returns=trade_returns,
            initial_capital=self.initial_capital,
        )

        # --- Step 7: Calculate Risk Metrics ---
        returns_series = data['strategy_returns']
        risk = RiskAnalytics.get_risk_summary(
            portfolio_values=portfolio_values,
            returns=returns_series,
            trade_returns=trade_returns,
        )

        # --- Step 8: Get Strategy Name ---
        strategy_name = type(strategy).__name__

        # --- Assemble Results ---
        self.results = {
            'data': data,
            'portfolio_values': portfolio_values,
            'trade_log': trade_log,
            'performance': performance,
            'risk': risk,
            'strategy_name': strategy_name,
        }

        return self.results

    def get_trade_log(self, data: pd.DataFrame) -> pd.DataFrame:
        """Extract individual trades from signal data.

        A "trade" is defined as a period where the position changes from
        flat (0) to active (1 or -1) and then back to flat, or from one
        direction to another.

        The method identifies entry and exit points by detecting changes
        in the signal column, then computes P&L for each trade.

        Args:
            data: DataFrame with 'signal', 'close', and optionally an
                index of dates.

        Returns:
            pd.DataFrame with columns:
                - entry_date: When the trade was opened
                - exit_date: When the trade was closed
                - entry_price: Price at entry
                - exit_price: Price at exit
                - direction: 'long' or 'short'
                - return_pct: Percentage return of the trade (decimal)
                - profit_loss: Dollar P&L based on initial capital allocation
        """
        if 'signal' not in data.columns or len(data) == 0:
            return pd.DataFrame(columns=[
                'entry_date', 'exit_date', 'entry_price', 'exit_price',
                'direction', 'return_pct', 'profit_loss',
            ])

        trades: List[Dict[str, Any]] = []

        # Detect position changes
        # position_change != 0 whenever the signal changes
        signals = data['signal'].fillna(0)
        position_changes = signals.diff().fillna(signals)

        in_trade = False
        entry_idx = None
        entry_price = 0.0
        trade_direction = 0

        for i in range(len(data)):
            current_signal = signals.iloc[i]
            change = position_changes.iloc[i]

            if not in_trade and current_signal != 0:
                # --- ENTRY: Transitioning from flat to a position ---
                in_trade = True
                entry_idx = i
                entry_price = data['close'].iloc[i]
                trade_direction = int(current_signal)

            elif in_trade and (current_signal == 0 or
                               (change != 0 and current_signal != trade_direction)):
                # --- EXIT: Transitioning to flat or reversing direction ---
                exit_price = data['close'].iloc[i]

                # Calculate return based on direction
                if trade_direction > 0:
                    # Long trade: profit when price goes up
                    trade_return = (exit_price - entry_price) / entry_price
                else:
                    # Short trade: profit when price goes down
                    trade_return = (entry_price - exit_price) / entry_price

                # Get dates from index
                entry_date = data.index[entry_idx]
                exit_date = data.index[i]

                trades.append({
                    'entry_date': entry_date,
                    'exit_date': exit_date,
                    'entry_price': round(entry_price, 2),
                    'exit_price': round(exit_price, 2),
                    'direction': 'long' if trade_direction > 0 else 'short',
                    'return_pct': round(trade_return, 6),
                    'profit_loss': round(
                        trade_return * self.initial_capital, 2
                    ),
                })

                # If reversing direction (not going flat), open new trade
                if current_signal != 0 and current_signal != trade_direction:
                    in_trade = True
                    entry_idx = i
                    entry_price = exit_price
                    trade_direction = int(current_signal)
                else:
                    in_trade = False
                    entry_idx = None
                    trade_direction = 0

        # Handle unclosed trade at the end of data
        if in_trade and entry_idx is not None:
            exit_price = data['close'].iloc[-1]
            if trade_direction > 0:
                trade_return = (exit_price - entry_price) / entry_price
            else:
                trade_return = (entry_price - exit_price) / entry_price

            entry_date = data.index[entry_idx]
            exit_date = data.index[-1]

            trades.append({
                'entry_date': entry_date,
                'exit_date': exit_date,
                'entry_price': round(entry_price, 2),
                'exit_price': round(exit_price, 2),
                'direction': 'long' if trade_direction > 0 else 'short',
                'return_pct': round(trade_return, 6),
                'profit_loss': round(
                    trade_return * self.initial_capital, 2
                ),
            })

        if len(trades) == 0:
            return pd.DataFrame(columns=[
                'entry_date', 'exit_date', 'entry_price', 'exit_price',
                'direction', 'return_pct', 'profit_loss',
            ])

        return pd.DataFrame(trades)

    def compare_strategies(
        self, df: pd.DataFrame, strategies: list
    ) -> pd.DataFrame:
        """Run multiple strategies on the same data and compare results.

        This is useful for strategy selection — comparing how different
        approaches perform on identical historical data.

        Args:
            df: DataFrame with OHLCV data (shared across all strategies).
            strategies: List of strategy objects, each implementing
                ``generate_signals(df)``.

        Returns:
            pd.DataFrame: Comparison table with one row per strategy and
                columns for key metrics (total return, Sharpe, drawdown, etc.).
        """
        comparison_rows: List[Dict[str, Any]] = []

        for strategy in strategies:
            try:
                results = self.run(df.copy(), strategy)
                perf = results['performance']
                risk = results['risk']

                comparison_rows.append({
                    'strategy': results['strategy_name'],
                    'total_return_pct': perf['total_return_pct'],
                    'num_trades': perf['num_trades'],
                    'win_rate': perf['win_rate'],
                    'profit_factor': perf['profit_factor'],
                    'avg_trade_return': perf['avg_trade_return'],
                    'max_drawdown': risk['max_drawdown'],
                    'sharpe_ratio': risk['sharpe_ratio'],
                    'sortino_ratio': risk['sortino_ratio'],
                    'annualized_volatility': risk['annualized_volatility'],
                    'risk_reward_ratio': risk['risk_reward_ratio'],
                    'final_value': perf['final_value'],
                })
            except Exception as e:
                # If a strategy fails, log the error but continue with others
                comparison_rows.append({
                    'strategy': type(strategy).__name__,
                    'total_return_pct': None,
                    'num_trades': None,
                    'win_rate': None,
                    'profit_factor': None,
                    'avg_trade_return': None,
                    'max_drawdown': None,
                    'sharpe_ratio': None,
                    'sortino_ratio': None,
                    'annualized_volatility': None,
                    'risk_reward_ratio': None,
                    'final_value': None,
                    'error': str(e),
                })

        if len(comparison_rows) == 0:
            return pd.DataFrame()

        comparison_df = pd.DataFrame(comparison_rows)
        comparison_df = comparison_df.set_index('strategy')
        return comparison_df
