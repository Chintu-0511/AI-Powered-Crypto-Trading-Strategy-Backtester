# 🚀 AI-Powered Crypto Trading Strategy Backtester

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Plotly](https://img.shields.io/badge/Plotly-5.15+-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com)
[![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)

---

## 📋 Project Overview

The **AI-Powered Crypto Trading Strategy Backtester** is a quantitative research platform designed for analyzing cryptocurrency markets, backtesting trading strategies, and generating AI-assisted performance reports. Built entirely in Python, the platform fetches real-time historical data from the Binance public API, applies configurable trading strategies, and evaluates results using institutional-grade risk and performance metrics.

This project is designed as a **portfolio-ready** application suitable for Computer Science, AI & ML, and Finance students targeting roles in **Quantitative Analysis**, **Trading Desk Analytics**, **AI/ML Engineering**, and **Data Analytics**. It demonstrates proficiency in financial engineering, data analysis, software architecture, and interactive visualization — core competencies sought by top firms.

The platform is **not** intended for live trading or high-frequency trading. It serves as a research and education tool for understanding market microstructure, strategy design, backtesting methodology, and risk management principles.

---

## ✨ Features

### 📡 Data Collection
- Download historical OHLCV (Open, High, Low, Close, Volume) data from Binance
- Support for major crypto pairs: **BTCUSDT**, **ETHUSDT**, **SOLUSDT**
- Configurable timeframes: **1h**, **4h**, **1d**
- Automatic CSV storage for offline analysis
- Up to 1000 candlesticks per request

### 📊 Market Analysis
- Daily returns calculation and visualization
- Rolling mean and standard deviation
- Annualized volatility metrics
- Correlation matrix across assets
- Price distribution and return distribution analysis

### 📈 Trading Strategies
- **Moving Average Crossover**: Trend-following strategy using configurable MA windows
- **Mean Reversion**: Statistical arbitrage using z-score deviations from rolling mean
- Both strategies feature signal generation, position tracking, and trade logging

### ⚙️ Backtesting Engine
- Reusable, strategy-agnostic backtesting framework
- Look-ahead bias prevention via signal shifting
- Portfolio value tracking with configurable initial capital
- Complete trade log generation (entry/exit dates, prices, P&L)
- Multi-strategy comparison capability

### 📉 Risk Analytics
- **Maximum Drawdown (MDD)** — Worst peak-to-trough decline
- **Sharpe Ratio** — Risk-adjusted returns (total volatility)
- **Sortino Ratio** — Risk-adjusted returns (downside volatility only)
- **Annualized Volatility** — Standard deviation scaled to yearly
- **Profit Factor** — Gross profits / gross losses
- **Risk-Reward Ratio** — Average win / average loss

### 📊 Interactive Visualization
- Candlestick charts with volume subplots
- Buy/sell signal markers on price charts
- Equity curve with initial capital reference
- Drawdown curve (filled area)
- Return distribution histogram
- Rolling volatility chart
- Strategy comparison overlay charts

### 🤖 AI Analysis Reports
- Automated performance assessment with conditional insights
- Risk regime analysis
- Strategy-specific recommendations
- Improvement suggestions
- Exportable text reports

### 🖥️ Professional Dashboard
- Modern, dark-themed Streamlit interface
- Responsive layout with tabbed navigation
- Interactive Plotly charts
- Real-time metric cards with gradient styling

---

## 🛠️ Technologies Used

| Technology | Purpose | Version |
|-----------|---------|---------|
| **Python** | Core programming language | 3.11+ |
| **Pandas** | Data manipulation and time-series analysis | ≥ 2.0 |
| **NumPy** | Numerical computations and array operations | ≥ 1.24 |
| **Matplotlib** | Static chart generation | ≥ 3.7 |
| **Plotly** | Interactive, web-based visualizations | ≥ 5.15 |
| **Streamlit** | Web application framework and dashboard | ≥ 1.28 |
| **Requests** | HTTP client for Binance API calls | ≥ 2.31 |
| **SciPy** | Statistical functions and distributions | ≥ 1.11 |
| **Scikit-learn** | Machine learning utilities | ≥ 1.3 |
| **Binance API** | Historical market data source | REST v3 |

---

## 📁 Project Structure

```
crypto_backtester/
│
├── data/                          # Auto-generated CSV data storage
│   ├── BTCUSDT_1d_data.csv
│   ├── ETHUSDT_1d_data.csv
│   └── SOLUSDT_1d_data.csv
│
├── strategies/                    # Trading strategy implementations
│   ├── __init__.py                # Package init — exports strategy classes
│   ├── moving_average.py          # MA Crossover strategy (trend-following)
│   └── mean_reversion.py          # Mean Reversion strategy (statistical)
│
├── analytics/                     # Performance & risk analysis
│   ├── __init__.py                # Package init — exports analytics classes
│   ├── metrics.py                 # Performance metrics (returns, win rate, PF)
│   └── risk.py                    # Risk metrics (Sharpe, Sortino, drawdown)
│
├── reports/                       # Auto-generated strategy reports
│   └── strategy_report.txt        # Latest AI analysis report
│
├── app.py                         # 🖥️ Streamlit dashboard (main entry point)
├── data_fetcher.py                # 📡 Binance API data downloader
├── backtester.py                  # ⚙️ Backtesting engine
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

---

## 🚀 Installation

### Prerequisites
- Python 3.11 or higher
- pip package manager
- Internet connection (for Binance API data)

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/crypto-backtester.git
cd crypto-backtester

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the dashboard
streamlit run app.py
```

The dashboard will open in your browser at `http://localhost:8501`.

---

## 📖 Usage

### Quick Start

1. **Select a coin** — Choose from BTCUSDT, ETHUSDT, or SOLUSDT in the sidebar
2. **Select a timeframe** — Pick 1h (intraday), 4h (swing), or 1d (daily)
3. **Fetch data** — Click "📥 Fetch Data" to download from Binance
4. **Configure strategy** — Choose Moving Average Crossover or Mean Reversion
5. **Run backtest** — Click "▶️ Run Backtest" to simulate the strategy
6. **Analyze results** — Explore the tabs for charts, metrics, and comparisons
7. **Generate report** — Click "📝 Generate Report" for AI-assisted analysis

### Command-Line Usage

```python
# Fetch data programmatically
from data_fetcher import fetch_binance_data, save_data

df = fetch_binance_data(symbol='BTCUSDT', interval='1d', limit=500)
save_data(df, 'BTCUSDT', '1d')

# Run a backtest
from strategies import MovingAverageCrossover
from backtester import Backtester

strategy = MovingAverageCrossover(short_window=20, long_window=50)
bt = Backtester(initial_capital=10000)
results = bt.run(df, strategy)

print(f"Total Return: {results['performance']['total_return_pct']:.2f}%")
print(f"Sharpe Ratio: {results['risk']['sharpe_ratio']:.4f}")
print(f"Max Drawdown: {results['risk']['max_drawdown']*100:.2f}%")
```

---

## 📊 Trading Strategies

### Strategy 1: Moving Average Crossover

A **trend-following** strategy that uses two Simple Moving Averages (SMA):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `short_window` | 20 | Fast MA period (captures recent momentum) |
| `long_window` | 50 | Slow MA period (captures the trend) |

**Signal Logic:**
```
BUY  → MA(20) crosses ABOVE MA(50)  [Golden Cross]
SELL → MA(20) crosses BELOW MA(50)  [Death Cross]
```

**Formula:**
```
SMA(N) = (1/N) × Σ(Price_i) for i = t-N+1 to t
```

**Best suited for:** Trending markets with clear directional momentum.

---

### Strategy 2: Mean Reversion

A **statistical arbitrage** strategy based on z-score deviations:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `window` | 20 | Rolling window for mean and standard deviation |
| `z_entry` | -2.0 | Z-score threshold for BUY (oversold) |
| `z_exit` | +2.0 | Z-score threshold for SELL (overbought) |

**Signal Logic:**
```
BUY  → Z-score < -2.0  (price is 2 std devs below mean — oversold)
SELL → Z-score > +2.0  (price is 2 std devs above mean — overbought)
```

**Formula:**
```
Z-score = (Price - Rolling_Mean) / Rolling_Std
```

**Best suited for:** Ranging (sideways) markets with mean-reverting behavior.

---

## 📈 Risk Metrics

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **Max Drawdown** | `MDD = min[(V_t - Peak_t) / Peak_t]` | Worst historical loss from peak. <-20% is concerning. |
| **Sharpe Ratio** | `SR = (E[R] - R_f) / σ(R) × √365` | Return per unit of risk. >1 good, >2 very good, >3 excellent. |
| **Sortino Ratio** | `So = (E[R] - R_f) / σ_down(R) × √365` | Like Sharpe but only penalizes downside moves. |
| **Volatility** | `σ_annual = σ_daily × √365` | Annualized standard deviation. Crypto typically 60-100%. |
| **Profit Factor** | `PF = Σ(Profits) / |Σ(Losses)|` | >1 is profitable, >2 is very good. |
| **Risk-Reward** | `RR = Avg_Win / |Avg_Loss|` | How much you win vs. lose per trade. >1 is favorable. |

> **Note:** Crypto annualization uses **365 days** (24/7 markets) instead of the **252 trading days** used for equities.

---

## 🖼️ Screenshots

> *Screenshots will be added after first run of the dashboard.*

| View | Description |
|------|-------------|
| **Market Data Tab** | Candlestick chart with volume, price statistics |
| **Backtest Results** | Equity curve, buy/sell signals, trade log |
| **Risk Analytics** | Return distribution, rolling volatility, metrics |
| **Strategy Comparison** | Side-by-side equity curves and metric bars |
| **AI Report** | Generated analysis with insights and recommendations |

---

## 🔮 Future Improvements

- 🧠 **Machine Learning Integration**: LSTM/Transformer-based price prediction models
- 📊 **Additional Strategies**: RSI, MACD, Bollinger Bands, Ichimoku Cloud
- 📡 **Live Paper Trading**: Real-time simulation with WebSocket data feeds
- 📈 **Portfolio Optimization**: Markowitz mean-variance optimization, Black-Litterman
- 🗄️ **Database Integration**: PostgreSQL/TimescaleDB for large-scale data storage
- 🌐 **REST API**: FastAPI endpoint for programmatic strategy execution
- 🔧 **Walk-Forward Optimization**: Out-of-sample testing to reduce overfitting
- 📱 **Multi-Asset Backtesting**: Simultaneous backtesting across asset baskets
- ⚡ **Transaction Costs**: Slippage and commission modeling for realistic P&L
- 🔐 **Authentication**: User accounts with saved strategies and backtest history

---

## 📝 Resume Bullet Points

Use these when showcasing this project on your resume:

> - **Engineered a full-stack quantitative research platform** in Python that downloads cryptocurrency market data via Binance REST API, backtests configurable trading strategies (Moving Average Crossover, Mean Reversion), and evaluates performance using institutional-grade risk metrics (Sharpe Ratio, Maximum Drawdown, Sortino Ratio).

> - **Built an interactive Streamlit dashboard** with Plotly visualizations including candlestick charts, equity curves, drawdown analysis, and multi-strategy comparison — enabling data-driven trading decisions through a professional web interface.

> - **Implemented a modular backtesting engine** with look-ahead bias prevention, comprehensive trade logging, and automated AI-assisted strategy reports that analyze return profiles, risk characteristics, and market regime suitability.

> - **Applied quantitative finance concepts** including z-score based statistical arbitrage, rolling volatility analysis, risk-adjusted return metrics (Sharpe/Sortino), and profit factor calculation to evaluate strategy robustness across different market conditions.

> - **Demonstrated software engineering best practices** with clean modular architecture, comprehensive type hints, detailed docstrings with financial formula documentation, and a reusable strategy interface pattern supporting extensible strategy development.

> - **Designed automated reporting system** that generates conditional AI-driven insights based on strategy performance, risk metrics, and market regime analysis — producing actionable recommendations for strategy optimization.

---

## 📄 License

This project is licensed under the MIT License.

```
MIT License

Copyright (c) 2024

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
```

---

## ⚠️ Disclaimer

This project is for **educational and research purposes only**. It does not constitute financial advice. Cryptocurrency trading involves significant risk, and past performance does not guarantee future results. Always do your own research before making investment decisions.

---

<div align="center">

**Built with ❤️ using Python, Streamlit & Plotly**

</div>
