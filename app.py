"""
AI-Powered Crypto Trading Strategy Backtester — Streamlit Dashboard
=====================================================================

This is the main entry point for the application. It provides a modern,
interactive web dashboard for:

1. Fetching historical cryptocurrency data from Binance
2. Running backtests with configurable strategies
3. Visualizing performance with interactive Plotly charts
4. Analyzing risk metrics
5. Comparing strategies side-by-side
6. Generating AI-assisted strategy reports

Launch:
    streamlit run app.py

The dashboard uses Streamlit's session state to persist data between
interactions, ensuring a smooth user experience without redundant API calls.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import os
from datetime import datetime
from typing import Dict, Any, Optional

# --- Local Module Imports ---
from data_fetcher import (
    fetch_binance_data,
    save_data,
    load_data,
    get_available_symbols,
    get_available_intervals,
)
from strategies import MovingAverageCrossover, MeanReversion
from backtester import Backtester
from analytics.metrics import PerformanceMetrics
from analytics.risk import RiskAnalytics


# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Crypto Strategy Backtester",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================================
# CUSTOM CSS — Premium Dark Theme
# ============================================================================
st.markdown("""
<style>
    /* --- Import Google Font --- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* --- Global Styles --- */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* --- Metric Card Styling --- */
    .metric-card {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.15) 0%, rgba(139, 92, 246, 0.10) 100%);
        border: 1px solid rgba(139, 92, 246, 0.25);
        border-radius: 16px;
        padding: 1.25rem 1.5rem;
        text-align: center;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        backdrop-filter: blur(10px);
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(139, 92, 246, 0.5);
        box-shadow: 0 8px 25px rgba(139, 92, 246, 0.15);
    }
    .metric-label {
        font-size: 0.8rem;
        font-weight: 500;
        color: #a5b4fc;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.35rem;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        background: linear-gradient(135deg, #c7d2fe 0%, #a78bfa 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .metric-value.positive { background: linear-gradient(135deg, #6ee7b7 0%, #34d399 100%); -webkit-background-clip: text; background-clip: text; }
    .metric-value.negative { background: linear-gradient(135deg, #fca5a5 0%, #f87171 100%); -webkit-background-clip: text; background-clip: text; }

    /* --- Header Styling --- */
    .dashboard-header {
        text-align: center;
        padding: 1rem 0 0.5rem 0;
    }
    .dashboard-header h1 {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #818cf8 0%, #a78bfa 50%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.25rem;
    }
    .dashboard-header p {
        color: #94a3b8;
        font-size: 0.95rem;
        font-weight: 400;
    }

    /* --- Sidebar Styling --- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(30, 27, 75, 0.95) 0%, rgba(15, 23, 42, 0.98) 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown h2 {
        font-size: 1.1rem;
        color: #c7d2fe;
        border-bottom: 1px solid rgba(139, 92, 246, 0.3);
        padding-bottom: 0.4rem;
    }

    /* --- Tab Styling --- */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 8px 20px;
        font-weight: 500;
    }

    /* --- Trade Log Table --- */
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
    }

    /* --- Report Block --- */
    .report-block {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.8) 0%, rgba(15, 23, 42, 0.9) 100%);
        border: 1px solid rgba(100, 116, 139, 0.3);
        border-radius: 12px;
        padding: 1.5rem;
        font-family: 'Inter', monospace;
        font-size: 0.88rem;
        line-height: 1.7;
        white-space: pre-wrap;
        color: #cbd5e1;
    }

    /* --- Info Badge --- */
    .info-badge {
        display: inline-block;
        background: rgba(99, 102, 241, 0.2);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 20px;
        padding: 0.2rem 0.75rem;
        font-size: 0.75rem;
        color: #a5b4fc;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# HELPER: Plotly Chart Theme
# ============================================================================
def apply_chart_theme(fig: go.Figure, title: str = "", height: int = 500) -> go.Figure:
    """Apply a consistent dark theme to all Plotly charts.

    This ensures visual consistency across the entire dashboard.
    Uses transparent backgrounds to blend with Streamlit's dark theme.

    Args:
        fig: Plotly figure to style.
        title: Chart title text.
        height: Chart height in pixels.

    Returns:
        The styled figure (modified in place).
    """
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#c7d2fe")),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#94a3b8"),
        height=height,
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis=dict(
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.08)",
            zeroline=False,
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.08)",
            zeroline=False,
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor="rgba(139,92,246,0.2)",
            borderwidth=1,
            font=dict(size=11),
        ),
        hovermode="x unified",
    )
    return fig


def render_metric_card(label: str, value: str, color_class: str = "") -> str:
    """Generate HTML for a styled metric card.

    Args:
        label: Metric name (displayed above the value).
        value: Formatted metric value.
        color_class: CSS class for color ('positive', 'negative', or '').

    Returns:
        HTML string for the metric card.
    """
    return f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value {color_class}">{value}</div>
    </div>
    """


# ============================================================================
# AI REPORT GENERATOR
# ============================================================================
def generate_ai_report(
    results: Dict[str, Any],
    symbol: str,
    interval: str,
) -> str:
    """Generate an AI-assisted strategy analysis report.

    This function creates a comprehensive text report analyzing backtest
    results. It provides conditional insights based on the actual
    performance and risk characteristics of the strategy.

    The report mimics what a junior quant analyst would produce:
    performance summary, risk breakdown, trade statistics, and
    actionable insights for improvement.

    Args:
        results: Dictionary returned by Backtester.run() containing
            'performance', 'risk', 'trade_log', and 'strategy_name'.
        symbol: Trading pair symbol (e.g., 'BTCUSDT').
        interval: Candlestick interval (e.g., '1d').

    Returns:
        Formatted report string (also saved to reports/strategy_report.txt).
    """
    perf = results["performance"]
    risk = results["risk"]
    trade_log = results["trade_log"]
    strategy_name = results["strategy_name"]
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # --- Build report sections ---
    separator = "=" * 70
    thin_sep = "-" * 70

    report_lines = [
        separator,
        "  AI-POWERED CRYPTO TRADING STRATEGY REPORT",
        separator,
        "",
        f"  Generated     : {now}",
        f"  Symbol        : {symbol}",
        f"  Timeframe     : {interval}",
        f"  Strategy      : {strategy_name}",
        f"  Initial Capital: $10,000.00",
        "",
        separator,
        "  1. PERFORMANCE SUMMARY",
        thin_sep,
        "",
        f"  Final Portfolio Value  : ${perf['final_value']:,.2f}",
        f"  Total Return           : ${perf['total_return']:,.2f}",
        f"  Total Return (%)       : {perf['total_return_pct']:.2f}%",
        f"  Number of Trades       : {perf['num_trades']}",
        f"  Win Rate               : {perf['win_rate']:.2f}%",
        f"  Profit Factor          : {perf['profit_factor']:.4f}",
        f"  Avg Trade Return       : {perf['avg_trade_return'] * 100:.4f}%",
        f"  Best Trade             : {perf['best_trade'] * 100:.4f}%",
        f"  Worst Trade            : {perf['worst_trade'] * 100:.4f}%",
        "",
        separator,
        "  2. RISK ANALYSIS",
        thin_sep,
        "",
        f"  Maximum Drawdown       : {risk['max_drawdown'] * 100:.2f}%",
        f"  Sharpe Ratio           : {risk['sharpe_ratio']:.4f}",
        f"  Sortino Ratio          : {risk['sortino_ratio']:.4f}",
        f"  Annualized Volatility  : {risk['annualized_volatility'] * 100:.2f}%",
        f"  Risk-Reward Ratio      : {risk['risk_reward_ratio']:.4f}",
        "",
        separator,
        "  3. TRADE STATISTICS",
        thin_sep,
        "",
    ]

    if len(trade_log) > 0:
        winning = trade_log[trade_log["return_pct"] > 0]
        losing = trade_log[trade_log["return_pct"] < 0]
        report_lines.extend([
            f"  Total Trades           : {len(trade_log)}",
            f"  Winning Trades         : {len(winning)}",
            f"  Losing Trades          : {len(losing)}",
            f"  Largest Win ($)        : ${winning['profit_loss'].max():,.2f}" if len(winning) > 0 else "  Largest Win ($)        : $0.00",
            f"  Largest Loss ($)       : ${losing['profit_loss'].min():,.2f}" if len(losing) > 0 else "  Largest Loss ($)       : $0.00",
            f"  Avg Holding Period     : {_avg_holding_period(trade_log)}",
        ])
    else:
        report_lines.append("  No trades were executed during the backtest period.")

    report_lines.extend([
        "",
        separator,
        "  4. AI-GENERATED INSIGHTS",
        thin_sep,
        "",
    ])

    # --- Conditional AI Insights ---
    insights = []

    # Overall performance assessment
    if perf["total_return_pct"] > 20:
        insights.append(
            "  ✅ STRONG PERFORMANCE: The strategy generated a return exceeding 20%,\n"
            "     outperforming a simple buy-and-hold approach in many market conditions.\n"
            "     Consider stress-testing across different market regimes to validate\n"
            "     robustness."
        )
    elif perf["total_return_pct"] > 0:
        insights.append(
            "  📊 POSITIVE RETURN: The strategy is profitable but returns are modest.\n"
            "     Consider optimizing entry/exit parameters or combining with additional\n"
            "     filters (e.g., volume confirmation, RSI divergence) to improve signal\n"
            "     quality."
        )
    else:
        insights.append(
            "  ⚠️  NEGATIVE RETURN: The strategy lost money during this period.\n"
            "     This may indicate the strategy is unsuitable for the current market\n"
            "     regime. Mean reversion strategies struggle in trending markets, while\n"
            "     trend-following strategies suffer in ranging conditions."
        )

    # Sharpe ratio assessment
    if risk["sharpe_ratio"] > 2.0:
        insights.append(
            "  ✅ EXCELLENT RISK-ADJUSTED RETURNS: Sharpe Ratio > 2.0 indicates the\n"
            "     strategy delivers strong returns relative to its volatility. However,\n"
            "     verify this isn't due to overfitting on historical data."
        )
    elif risk["sharpe_ratio"] > 1.0:
        insights.append(
            "  📊 GOOD RISK-ADJUSTED RETURNS: Sharpe Ratio between 1.0 and 2.0\n"
            "     suggests acceptable compensation for risk taken. The strategy is\n"
            "     performing above the risk-free rate on a risk-adjusted basis."
        )
    elif risk["sharpe_ratio"] > 0:
        insights.append(
            "  ⚠️  LOW RISK-ADJUSTED RETURNS: Sharpe Ratio below 1.0 means the\n"
            "     returns may not adequately compensate for the risk. Consider reducing\n"
            "     position sizes or adding stop-loss mechanisms."
        )
    else:
        insights.append(
            "  🔴 NEGATIVE SHARPE: The strategy underperforms the risk-free rate on\n"
            "     a risk-adjusted basis. Fundamental strategy redesign is recommended."
        )

    # Drawdown assessment
    if abs(risk["max_drawdown"]) < 0.10:
        insights.append(
            "  ✅ LOW DRAWDOWN: Maximum drawdown under 10% indicates excellent\n"
            "     capital preservation. The strategy manages risk well."
        )
    elif abs(risk["max_drawdown"]) < 0.20:
        insights.append(
            "  📊 MODERATE DRAWDOWN: Maximum drawdown between 10-20% is within\n"
            "     acceptable limits for most crypto strategies, given the asset\n"
            "     class's inherent volatility."
        )
    else:
        insights.append(
            f"  ⚠️  HIGH DRAWDOWN: Maximum drawdown of {abs(risk['max_drawdown'])*100:.1f}% is significant.\n"
            "     High volatility periods amplified losses. Consider implementing\n"
            "     position sizing rules, stop-losses, or volatility-based filters\n"
            "     to reduce drawdown severity."
        )

    # Win rate assessment
    if perf["win_rate"] > 60:
        insights.append(
            "  ✅ HIGH WIN RATE: Win rate above 60% indicates strong signal accuracy.\n"
            "     The strategy correctly identifies profitable opportunities more often\n"
            "     than not."
        )
    elif perf["win_rate"] > 45:
        insights.append(
            "  📊 MODERATE WIN RATE: Win rate around 50% is typical for trend-following\n"
            "     strategies. Profitability depends on the risk-reward ratio ensuring\n"
            "     that average wins exceed average losses."
        )
    else:
        insights.append(
            "  ⚠️  LOW WIN RATE: Win rate below 45% means most trades are losers.\n"
            "     This can still be profitable IF the risk-reward ratio is high\n"
            "     (big winners compensate for frequent small losses)."
        )

    # Volatility regime insight
    if risk["annualized_volatility"] > 0.80:
        insights.append(
            "  📊 HIGH VOLATILITY ENVIRONMENT: Annualized volatility exceeds 80%.\n"
            "     The strategy operated during a highly volatile period, which may\n"
            "     inflate both returns and drawdowns. Results may differ significantly\n"
            "     in calmer market conditions."
        )

    # Market regime analysis
    if "MovingAverage" in strategy_name or "MA" in strategy_name:
        insights.append(
            "  💡 STRATEGY INSIGHT: Moving Average Crossover strategies perform best\n"
            "     during sustained trending markets. They tend to generate whipsaw\n"
            "     losses in ranging/sideways conditions. Consider adding an ADX\n"
            "     (Average Directional Index) filter to trade only when trend\n"
            "     strength is above a threshold (e.g., ADX > 25)."
        )
    elif "MeanReversion" in strategy_name or "Mean" in strategy_name:
        insights.append(
            "  💡 STRATEGY INSIGHT: Mean Reversion strategies excel in ranging markets\n"
            "     where prices oscillate around a stable mean. They struggle in strong\n"
            "     trending environments where z-scores remain extreme for extended\n"
            "     periods. Consider combining with a trend filter to avoid trading\n"
            "     against strong momentum."
        )

    # Improvement suggestions
    insights.append(
        "\n  5. RECOMMENDATIONS FOR IMPROVEMENT\n"
        "  " + thin_sep + "\n"
        "\n"
        "  • Add transaction costs (0.1% per trade) to simulate real-world slippage\n"
        "  • Implement dynamic position sizing based on volatility (e.g., Kelly Criterion)\n"
        "  • Add stop-loss and take-profit levels for better risk management\n"
        "  • Combine multiple timeframes for signal confirmation\n"
        "  • Test across multiple market regimes (bull, bear, sideways)\n"
        "  • Consider walk-forward optimization to reduce overfitting risk\n"
        "  • Add volume-based confirmation filters for higher conviction trades"
    )

    report_lines.extend(insights)
    report_lines.extend([
        "",
        separator,
        f"  Report generated by AI-Powered Crypto Strategy Backtester",
        f"  Disclaimer: This is for educational and research purposes only.",
        f"  Past performance does not guarantee future results.",
        separator,
    ])

    report_text = "\n".join(report_lines)

    # --- Save report to file ---
    os.makedirs("reports", exist_ok=True)
    report_path = os.path.join("reports", "strategy_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    return report_text


def _avg_holding_period(trade_log: pd.DataFrame) -> str:
    """Calculate the average holding period from the trade log.

    Args:
        trade_log: DataFrame with 'entry_date' and 'exit_date' columns.

    Returns:
        Formatted string like '3.5 days' or 'N/A'.
    """
    try:
        entry = pd.to_datetime(trade_log["entry_date"])
        exit_ = pd.to_datetime(trade_log["exit_date"])
        deltas = (exit_ - entry).dt.total_seconds() / 86400  # days
        avg = deltas.mean()
        if avg < 1:
            return f"{avg * 24:.1f} hours"
        return f"{avg:.1f} days"
    except Exception:
        return "N/A"


# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.markdown("# 🚀 Crypto Backtester")
    st.markdown(
        '<span class="info-badge">Quantitative Research Platform</span>',
        unsafe_allow_html=True,
    )
    st.divider()

    # --- Data Settings ---
    st.markdown("## 📡 Data Settings")
    symbol = st.selectbox(
        "Select Coin",
        get_available_symbols(),
        index=0,
        help="Choose the cryptocurrency trading pair to analyze.",
    )
    interval = st.selectbox(
        "Select Timeframe",
        get_available_intervals(),
        index=2,  # default = '1d'
        help="Candlestick interval: 1h (intraday), 4h (swing), 1d (position).",
    )
    limit = st.slider(
        "Number of Candles",
        min_value=100,
        max_value=1000,
        value=500,
        step=50,
        help="How many historical candlesticks to download (max 1000).",
    )
    fetch_btn = st.button("📥 Fetch Data", use_container_width=True, type="primary")

    st.divider()

    # --- Strategy Settings ---
    st.markdown("## ⚙️ Strategy Settings")
    strategy_choice = st.selectbox(
        "Select Strategy",
        ["Moving Average Crossover", "Mean Reversion"],
        help="Choose the trading strategy to backtest.",
    )

    if strategy_choice == "Moving Average Crossover":
        short_window = st.slider("Short MA Window", 5, 50, 20, help="Fast moving average period.")
        long_window = st.slider("Long MA Window", 20, 200, 50, help="Slow moving average period.")
        if short_window >= long_window:
            st.warning("⚠️ Short window must be less than long window.")
    else:
        mr_window = st.slider("Lookback Window", 10, 50, 20, help="Rolling window for mean & std dev.")
        z_threshold = st.slider(
            "Z-Score Threshold",
            1.0, 3.0, 2.0, 0.1,
            help="Entry at -Z, exit at +Z. Higher = fewer but more extreme trades.",
        )

    initial_capital = st.number_input(
        "Initial Capital ($)",
        min_value=1000,
        max_value=1_000_000,
        value=10_000,
        step=1000,
    )
    run_btn = st.button("▶️ Run Backtest", use_container_width=True, type="primary")

    st.divider()

    # --- AI Report ---
    st.markdown("## 🤖 AI Report")
    report_btn = st.button("📝 Generate Report", use_container_width=True)


# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================
if "df" not in st.session_state:
    st.session_state.df = None
if "results" not in st.session_state:
    st.session_state.results = None
if "comparison" not in st.session_state:
    st.session_state.comparison = None
if "report_text" not in st.session_state:
    st.session_state.report_text = None
if "comparison_results" not in st.session_state:
    st.session_state.comparison_results = None


# ============================================================================
# DATA FETCHING
# ============================================================================
if fetch_btn:
    with st.spinner(f"📡 Fetching {limit} candles for {symbol} ({interval}) from Binance..."):
        try:
            df = fetch_binance_data(symbol=symbol, interval=interval, limit=limit)
            save_data(df, symbol=symbol, interval=interval)
            st.session_state.df = df
            st.session_state.results = None  # Reset backtest on new data
            st.session_state.comparison = None
            st.session_state.comparison_results = None
            st.session_state.report_text = None
            st.sidebar.success(f"✅ Loaded {len(df)} candles!")
        except Exception as e:
            st.sidebar.error(f"❌ Failed to fetch data: {e}")


# ============================================================================
# BACKTEST EXECUTION
# ============================================================================
if run_btn:
    if st.session_state.df is None:
        st.sidebar.error("⚠️ Please fetch data first!")
    else:
        with st.spinner("⚙️ Running backtest..."):
            try:
                # Create strategy
                if strategy_choice == "Moving Average Crossover":
                    strategy = MovingAverageCrossover(
                        short_window=short_window,
                        long_window=long_window,
                    )
                else:
                    strategy = MeanReversion(
                        window=mr_window,
                        z_entry=-z_threshold,
                        z_exit=z_threshold,
                    )

                # Run backtest
                bt = Backtester(initial_capital=float(initial_capital))
                results = bt.run(st.session_state.df, strategy)
                st.session_state.results = results

                # Also run comparison with both strategies
                try:
                    ma_strat = MovingAverageCrossover(short_window=20, long_window=50)
                    mr_strat = MeanReversion(window=20, z_entry=-2.0, z_exit=2.0)
                    bt_comp = Backtester(initial_capital=float(initial_capital))

                    # Run both strategies and store individual results
                    comp_results = {}
                    for s in [ma_strat, mr_strat]:
                        bt_temp = Backtester(initial_capital=float(initial_capital))
                        comp_results[s.name] = bt_temp.run(st.session_state.df.copy(), s)

                    comparison = bt_comp.compare_strategies(
                        st.session_state.df.copy(), [ma_strat, mr_strat]
                    )
                    st.session_state.comparison = comparison
                    st.session_state.comparison_results = comp_results
                except Exception:
                    st.session_state.comparison = None
                    st.session_state.comparison_results = None

                st.sidebar.success("✅ Backtest complete!")
            except Exception as e:
                st.sidebar.error(f"❌ Backtest failed: {e}")


# ============================================================================
# AI REPORT GENERATION
# ============================================================================
if report_btn:
    if st.session_state.results is None:
        st.sidebar.error("⚠️ Please run a backtest first!")
    else:
        with st.spinner("🤖 Generating AI analysis report..."):
            try:
                report = generate_ai_report(
                    st.session_state.results, symbol, interval
                )
                st.session_state.report_text = report
                st.sidebar.success("✅ Report generated!")
            except Exception as e:
                st.sidebar.error(f"❌ Report generation failed: {e}")


# ============================================================================
# MAIN AREA — HEADER
# ============================================================================
st.markdown(
    """
    <div class="dashboard-header">
        <h1>📈 AI-Powered Crypto Strategy Backtester</h1>
        <p>Quantitative research platform for cryptocurrency trading strategies</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================================
# TABS
# ============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Market Data",
    "📈 Backtest Results",
    "📉 Risk Analytics",
    "🔄 Strategy Comparison",
    "🤖 AI Report",
])

# ============================================================================
# TAB 1: MARKET DATA
# ============================================================================
with tab1:
    if st.session_state.df is not None:
        df = st.session_state.df

        # --- Price Statistics Row ---
        col1, col2, col3, col4, col5 = st.columns(5)
        latest = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else latest
        price_change = ((latest["close"] - prev["close"]) / prev["close"]) * 100

        with col1:
            color = "positive" if price_change >= 0 else "negative"
            st.markdown(render_metric_card("Current Price", f"${latest['close']:,.2f}", color), unsafe_allow_html=True)
        with col2:
            st.markdown(render_metric_card("24h Change", f"{price_change:+.2f}%", color), unsafe_allow_html=True)
        with col3:
            st.markdown(render_metric_card("Period High", f"${df['high'].max():,.2f}"), unsafe_allow_html=True)
        with col4:
            st.markdown(render_metric_card("Period Low", f"${df['low'].min():,.2f}"), unsafe_allow_html=True)
        with col5:
            avg_vol = df["volume"].mean()
            vol_str = f"{avg_vol/1e6:.1f}M" if avg_vol > 1e6 else f"{avg_vol/1e3:.1f}K"
            st.markdown(render_metric_card("Avg Volume", vol_str), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # --- Candlestick Chart with Volume ---
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.03,
            row_heights=[0.75, 0.25],
            subplot_titles=("", ""),
        )

        # Candlestick
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df["open"],
                high=df["high"],
                low=df["low"],
                close=df["close"],
                name="OHLC",
                increasing_line_color="#34d399",
                decreasing_line_color="#f87171",
                increasing_fillcolor="#34d399",
                decreasing_fillcolor="#f87171",
            ),
            row=1, col=1,
        )

        # Volume bars
        colors = ["#34d399" if c >= o else "#f87171" for c, o in zip(df["close"], df["open"])]
        fig.add_trace(
            go.Bar(
                x=df.index,
                y=df["volume"],
                name="Volume",
                marker_color=colors,
                opacity=0.5,
            ),
            row=2, col=1,
        )

        fig.update_layout(xaxis_rangeslider_visible=False)
        apply_chart_theme(fig, f"{symbol} — {interval} Candlestick Chart", height=600)
        fig.update_yaxes(title_text="Price (USDT)", row=1, col=1)
        fig.update_yaxes(title_text="Volume", row=2, col=1)
        st.plotly_chart(fig, use_container_width=True)

        # --- Price Statistics Table ---
        with st.expander("📋 Detailed Price Statistics", expanded=False):
            returns = PerformanceMetrics.calculate_returns(df)
            stats_data = {
                "Metric": [
                    "Total Candles", "Date Range", "Open (First)", "Close (Latest)",
                    "All-Time High", "All-Time Low", "Avg Daily Return",
                    "Annualized Volatility", "Total Volume",
                ],
                "Value": [
                    f"{len(df)}",
                    f"{df.index[0].strftime('%Y-%m-%d')} → {df.index[-1].strftime('%Y-%m-%d')}",
                    f"${df['open'].iloc[0]:,.2f}",
                    f"${df['close'].iloc[-1]:,.2f}",
                    f"${df['high'].max():,.2f}",
                    f"${df['low'].min():,.2f}",
                    f"{returns.mean() * 100:.4f}%",
                    f"{PerformanceMetrics.calculate_volatility(returns) * 100:.2f}%",
                    f"{df['volume'].sum():,.0f}",
                ],
            }
            st.dataframe(pd.DataFrame(stats_data), use_container_width=True, hide_index=True)
    else:
        st.info("👈 Use the sidebar to **fetch market data** and get started.")


# ============================================================================
# TAB 2: BACKTEST RESULTS
# ============================================================================
with tab2:
    if st.session_state.results is not None:
        results = st.session_state.results
        perf = results["performance"]
        risk = results["risk"]
        data = results["data"]

        # --- Metric Cards Row ---
        cols = st.columns(6)
        metrics = [
            ("Total Return", f"{perf['total_return_pct']:+.2f}%", "positive" if perf['total_return_pct'] >= 0 else "negative"),
            ("Win Rate", f"{perf['win_rate']:.1f}%", "positive" if perf['win_rate'] > 50 else ""),
            ("Sharpe Ratio", f"{risk['sharpe_ratio']:.2f}", "positive" if risk['sharpe_ratio'] > 1 else ""),
            ("Max Drawdown", f"{risk['max_drawdown'] * 100:.2f}%", "negative" if risk['max_drawdown'] < -0.1 else ""),
            ("Profit Factor", f"{perf['profit_factor']:.2f}", "positive" if perf['profit_factor'] > 1 else "negative"),
            ("Trades", f"{perf['num_trades']}", ""),
        ]
        for col, (label, value, cls) in zip(cols, metrics):
            with col:
                st.markdown(render_metric_card(label, value, cls), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # --- Price Chart with Buy/Sell Markers ---
        fig_signals = go.Figure()

        fig_signals.add_trace(go.Scatter(
            x=data.index, y=data["close"],
            mode="lines", name="Close Price",
            line=dict(color="#818cf8", width=1.5),
        ))

        # Buy signals
        buys = data[data["position"] == 1.0]
        if len(buys) > 0:
            fig_signals.add_trace(go.Scatter(
                x=buys.index, y=buys["close"],
                mode="markers", name="BUY",
                marker=dict(
                    symbol="triangle-up", size=14,
                    color="#34d399", line=dict(width=1, color="#065f46"),
                ),
            ))

        # Sell signals
        sells = data[data["position"] == -1.0]
        if len(sells) > 0:
            fig_signals.add_trace(go.Scatter(
                x=sells.index, y=sells["close"],
                mode="markers", name="SELL",
                marker=dict(
                    symbol="triangle-down", size=14,
                    color="#f87171", line=dict(width=1, color="#7f1d1d"),
                ),
            ))

        # Add strategy-specific overlays
        if "MA_short" in data.columns:
            fig_signals.add_trace(go.Scatter(
                x=data.index, y=data["MA_short"],
                mode="lines", name=f"MA Short",
                line=dict(color="#fbbf24", width=1, dash="dot"),
            ))
            fig_signals.add_trace(go.Scatter(
                x=data.index, y=data["MA_long"],
                mode="lines", name=f"MA Long",
                line=dict(color="#fb923c", width=1, dash="dot"),
            ))

        apply_chart_theme(fig_signals, "Price Chart with Trading Signals", height=500)
        st.plotly_chart(fig_signals, use_container_width=True)

        # --- Equity Curve and Drawdown ---
        col_eq, col_dd = st.columns(2)

        with col_eq:
            fig_eq = go.Figure()
            fig_eq.add_trace(go.Scatter(
                x=data.index,
                y=results["portfolio_values"],
                mode="lines",
                name="Portfolio Value",
                line=dict(color="#a78bfa", width=2),
                fill="tozeroy",
                fillcolor="rgba(167, 139, 250, 0.1)",
            ))
            fig_eq.add_hline(
                y=10000, line_dash="dash",
                line_color="rgba(148, 163, 184, 0.4)",
                annotation_text="Initial Capital",
            )
            apply_chart_theme(fig_eq, "Equity Curve", height=400)
            st.plotly_chart(fig_eq, use_container_width=True)

        with col_dd:
            dd_series = risk["drawdown_series"]
            fig_dd = go.Figure()
            fig_dd.add_trace(go.Scatter(
                x=dd_series.index,
                y=dd_series.values * 100,
                mode="lines",
                name="Drawdown",
                line=dict(color="#f87171", width=1.5),
                fill="tozeroy",
                fillcolor="rgba(248, 113, 113, 0.15)",
            ))
            apply_chart_theme(fig_dd, "Drawdown Curve (%)", height=400)
            fig_dd.update_yaxes(title_text="Drawdown %")
            st.plotly_chart(fig_dd, use_container_width=True)

        # --- Trade Log ---
        st.markdown("### 📋 Trade Log")
        trade_log = results["trade_log"]
        if len(trade_log) > 0:
            display_log = trade_log.copy()
            display_log["return_pct"] = (display_log["return_pct"] * 100).round(2)
            display_log.columns = [
                "Entry Date", "Exit Date", "Entry Price", "Exit Price",
                "Direction", "Return (%)", "Profit/Loss ($)"
            ]
            st.dataframe(
                display_log.style.map(
                    lambda v: "color: #34d399" if isinstance(v, (int, float)) and v > 0
                    else ("color: #f87171" if isinstance(v, (int, float)) and v < 0 else ""),
                    subset=["Return (%)", "Profit/Loss ($)"],
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No trades were executed during this backtest period.")
    else:
        st.info("👈 Fetch data and **run a backtest** to see results.")


# ============================================================================
# TAB 3: RISK ANALYTICS
# ============================================================================
with tab3:
    if st.session_state.results is not None:
        results = st.session_state.results
        risk = results["risk"]
        data = results["data"]

        # --- Risk Metrics Display ---
        st.markdown("### 📊 Risk Metrics Dashboard")
        cols = st.columns(5)
        risk_items = [
            ("Max Drawdown", f"{risk['max_drawdown']*100:.2f}%", "negative"),
            ("Sharpe Ratio", f"{risk['sharpe_ratio']:.4f}", "positive" if risk['sharpe_ratio'] > 1 else ""),
            ("Sortino Ratio", f"{risk['sortino_ratio']:.4f}", "positive" if risk['sortino_ratio'] > 1 else ""),
            ("Ann. Volatility", f"{risk['annualized_volatility']*100:.2f}%", ""),
            ("Risk-Reward", f"{risk['risk_reward_ratio']:.4f}", "positive" if risk['risk_reward_ratio'] > 1 else ""),
        ]
        for col, (label, value, cls) in zip(cols, risk_items):
            with col:
                st.markdown(render_metric_card(label, value, cls), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        col_r1, col_r2 = st.columns(2)

        # --- Return Distribution Histogram ---
        with col_r1:
            returns = data["strategy_returns"].dropna()
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(
                x=returns * 100,
                nbinsx=50,
                name="Returns",
                marker_color="#818cf8",
                opacity=0.75,
            ))
            fig_hist.add_vline(
                x=0, line_dash="dash",
                line_color="rgba(248, 113, 113, 0.6)",
                annotation_text="Zero",
            )
            fig_hist.add_vline(
                x=returns.mean() * 100,
                line_dash="dot",
                line_color="#34d399",
                annotation_text=f"Mean: {returns.mean()*100:.3f}%",
            )
            apply_chart_theme(fig_hist, "Return Distribution (%)", height=400)
            fig_hist.update_xaxes(title_text="Daily Return (%)")
            fig_hist.update_yaxes(title_text="Frequency")
            st.plotly_chart(fig_hist, use_container_width=True)

        # --- Rolling Volatility Chart ---
        with col_r2:
            rolling_vol = returns.rolling(window=20).std() * np.sqrt(365) * 100
            fig_vol = go.Figure()
            fig_vol.add_trace(go.Scatter(
                x=rolling_vol.index,
                y=rolling_vol.values,
                mode="lines",
                name="20-Period Rolling Volatility",
                line=dict(color="#fbbf24", width=1.5),
                fill="tozeroy",
                fillcolor="rgba(251, 191, 36, 0.1)",
            ))
            apply_chart_theme(fig_vol, "Rolling Volatility (Annualized %)", height=400)
            fig_vol.update_yaxes(title_text="Volatility %")
            st.plotly_chart(fig_vol, use_container_width=True)

        # --- Risk Metrics Explanation ---
        with st.expander("📖 Understanding Risk Metrics", expanded=False):
            st.markdown(
                "| Metric | Formula | Interpretation |\n"
                "|--------|---------|----------------|\n"
                "| **Max Drawdown** | `(Trough - Peak) / Peak` | Worst peak-to-trough decline. Lower is better. |\n"
                "| **Sharpe Ratio** | `(E[R] - Rf) / σ(R) × √365` | Return per unit of total risk. >1 is good, >2 is very good. |\n"
                "| **Sortino Ratio** | `(E[R] - Rf) / σ_down(R) × √365` | Like Sharpe but only penalizes downside volatility. |\n"
                "| **Volatility** | `σ(R) × √365` | Annualized standard deviation of returns. |\n"
                "| **Risk-Reward** | `Avg Win / abs(Avg Loss)` | How much you win vs. lose on average. >1 is good. |"
            )
    else:
        st.info("👈 Run a backtest to see risk analytics.")


# ============================================================================
# TAB 4: STRATEGY COMPARISON
# ============================================================================
with tab4:
    if st.session_state.comparison is not None and st.session_state.comparison_results is not None:
        comparison = st.session_state.comparison
        comp_results = st.session_state.comparison_results

        st.markdown("### 🔄 Strategy Comparison")
        st.markdown("Both strategies run with default parameters on the same data.")

        # --- Comparison Table ---
        display_comp = comparison.copy()
        format_cols = {
            "total_return_pct": "{:.2f}%",
            "win_rate": "{:.1f}%",
            "max_drawdown": "{:.4f}",
            "sharpe_ratio": "{:.4f}",
            "sortino_ratio": "{:.4f}",
            "profit_factor": "{:.4f}",
            "annualized_volatility": "{:.4f}",
            "risk_reward_ratio": "{:.4f}",
            "avg_trade_return": "{:.6f}",
            "final_value": "${:,.2f}",
        }
        st.dataframe(display_comp, use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)

        col_ov, col_bar = st.columns(2)

        # --- Overlay Equity Curves ---
        with col_ov:
            fig_overlay = go.Figure()
            colors = ["#818cf8", "#f472b6"]
            for (name, res), color in zip(comp_results.items(), colors):
                pv = res["portfolio_values"]
                fig_overlay.add_trace(go.Scatter(
                    x=pv.index, y=pv.values,
                    mode="lines", name=name,
                    line=dict(color=color, width=2),
                ))
            fig_overlay.add_hline(
                y=float(initial_capital),
                line_dash="dash",
                line_color="rgba(148,163,184,0.4)",
                annotation_text="Initial Capital",
            )
            apply_chart_theme(fig_overlay, "Equity Curve Comparison", height=450)
            st.plotly_chart(fig_overlay, use_container_width=True)

        # --- Bar Chart: Key Metrics ---
        with col_bar:
            bar_metrics = ["total_return_pct", "win_rate", "sharpe_ratio", "profit_factor"]
            bar_labels = ["Total Return %", "Win Rate %", "Sharpe Ratio", "Profit Factor"]
            strategies = comparison.index.tolist()

            fig_bar = go.Figure()
            bar_colors = ["#818cf8", "#f472b6"]
            for i, strat in enumerate(strategies):
                vals = [float(comparison.loc[strat, m]) if comparison.loc[strat, m] is not None else 0 for m in bar_metrics]
                fig_bar.add_trace(go.Bar(
                    name=strat,
                    x=bar_labels,
                    y=vals,
                    marker_color=bar_colors[i % len(bar_colors)],
                ))
            fig_bar.update_layout(barmode="group")
            apply_chart_theme(fig_bar, "Key Metrics Comparison", height=450)
            st.plotly_chart(fig_bar, use_container_width=True)
    elif st.session_state.results is not None:
        st.info("Strategy comparison will be available after running a backtest.")
    else:
        st.info("👈 Run a backtest to compare strategies.")


# ============================================================================
# TAB 5: AI REPORT
# ============================================================================
with tab5:
    if st.session_state.report_text is not None:
        st.markdown("### 🤖 AI-Generated Strategy Report")
        st.markdown(
            f'<div class="report-block">{st.session_state.report_text}</div>',
            unsafe_allow_html=True,
        )
        st.download_button(
            label="📥 Download Report",
            data=st.session_state.report_text,
            file_name="strategy_report.txt",
            mime="text/plain",
            use_container_width=True,
        )
    else:
        st.info("👈 Run a backtest and click **Generate Report** in the sidebar.")


# ============================================================================
# FOOTER
# ============================================================================
st.divider()
st.markdown(
    """
    <div style="text-align: center; color: #64748b; font-size: 0.8rem; padding: 0.5rem;">
        AI-Powered Crypto Strategy Backtester · Built with Python, Streamlit & Plotly ·
        For educational and research purposes only
    </div>
    """,
    unsafe_allow_html=True,
)
