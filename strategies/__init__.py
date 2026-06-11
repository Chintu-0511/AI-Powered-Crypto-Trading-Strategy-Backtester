"""Trading strategies module.

This package contains various trading strategy implementations:
- Moving Average Crossover: Trend-following strategy
- Mean Reversion: Statistical arbitrage strategy
"""
from .moving_average import MovingAverageCrossover
from .mean_reversion import MeanReversion

__all__ = ['MovingAverageCrossover', 'MeanReversion']
