import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from scipy import stats
import datetime

st.set_page_config(page_title="Stock Analysis App", layout="wide")

# ── SIDEBAR ──────────────────────────────────────────────────────────────────
st.sidebar.title("📈 Stock Analysis App")
st.sidebar.markdown("---")

with st.sidebar.expander("ℹ️ About & Methodology"):
    st.write("""
    **What this app does:**
    This app lets you compare and analyze multiple stocks using historical price data.

    **Key Assumptions:**
    - Returns are simple (arithmetic) returns: daily % change in price
    - Annualization uses 252 trading days per year
    - Annualized return = mean daily return × 252
    - Annualized volatility = daily std × √252
    - Adjusted closing prices are used (accounts for dividends & splits)

    **Data Source:** Yahoo Finance via yfinance
    """)

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Inputs")

ticker_input = st.sidebar.text_input(
    "Enter 2–5 ticker symbols (comma separated)",
    value="AAPL, MSFT, GOOGL"
)

col1, col2 = st.sidebar.columns(2)
with col1:
    start_date = st.date_input("Start Date", value=datetime.date(2020, 1, 1))
with col2:
    end_date = st.date_input("End Date", value=datetime.date.today())

run_button = st.sidebar.button("🚀 Run Analysis", use_container_width=True)

# ── DATA DOWNLOAD ─────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def download_data(tickers, start, end):
    all_data = {}
    failed = []
    for ticker in tickers:
        try:
            df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
            if df.empty or len(df) < 30:
                failed.append(ticker)
            else:
                all_data[ticker] = df["Close"]
        except Exception:
            failed.append(ticker)
    try:
        bench = yf.download("^GSPC", start=start, end=end, auto_adjust=True, progress=False)
        sp500 = bench["Close"] if not bench.empty else None
    except Exception:
        sp500 = None
    return all_data, sp500, failed

def align_data(all_data, sp500):
    price_df = pd.DataFrame(all_data)
    price_df = price_df.dropna(how="all")
    # warn if any ticker has >5% missing
    pct_missing = price_df.isnull().mean()
    bad = pct_missing[pct_missing > 0.05].index.tolist()
    if bad:
        st.warning(f"Dropping tickers with >5% missing data: {bad}")
        price_df = price_df.drop(columns=bad)
    price_df = price_df.dropna()
    if sp500 is not None:
        sp500_aligned = sp500.reindex(price_df.index).dropna()
        price_df = price_df.reindex(sp500_aligned.index)
    else:
        sp500_aligned = None
    return price_df, sp500_aligned

# ── MAIN ──────────────────────────────────────────────────────────────────────
if not run_button:
    st.title("📈 Stock Comparison & Analysis App")
    st.info("👈 Enter your tickers and date range in the sidebar, then click **Run Analysis**!")
    st.stop()

# Parse tickers
raw_tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]
if len(raw_tickers) < 2:
    st.error("❌ Please enter at least 2 ticker symbols.")
    st.stop()
if len(raw_tickers) > 5:
    st.error("❌ Please enter no more than 5 ticker symbols.")
    st.stop()

# Validate date range
if (end_date - start_date).days < 365:
    st.error("❌ Please select a date range of at least 1 year.")
    st.stop()

# Download
with st.spinner("⏳ Downloading data from Yahoo Finance..."):
    all_data, sp500, failed = download_data(raw_tickers, str(start_date), str(end_date))

if failed:
    st.error(f"❌ Could not download data for: {', '.join(failed)}. Please check these ticker symbols.")

valid_tickers = [t for t in raw_tickers if t not in failed and t in all_data]
if len(valid_tickers) < 2:
    st.error("❌ Need at least 2 valid tickers to proceed.")
    st.stop()

price_df, sp500_series = align_data({t: all_data[t] for t in valid_tickers}, sp500)

if price_df.empty or len(price_df) < 30:
    st.error("❌ Not enough overlapping data for the selected tickers and date range.")
    st.stop()

# Compute returns
returns = price_df.pct_change().dropna()
sp500_returns = sp500_series.pct_change().dropna() if sp500_series is not None else None

st.success(f"✅ Loaded data for: {', '.join(price_df.columns.tolist())} | {len(price_df)} trading days")

# ── TABS ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📊 Price & Returns", "📉 Risk & Distribution", "🔗 Correlation & Portfolio"])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — PRICE & RETURNS
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.header("Price & Return Analysis")

    # Price chart with multiselect
    st.subheader("Adjusted Closing Prices")
    selected_for_price = st.multiselect(
        "Select stocks to display:",
        options=price_df.columns.tolist(),
        default=price_df.columns.tolist()
    )
    if selected_for_price:
        fig_price = go.Figure()
        for ticker in selected_for_price:
            fig_price.add_trace(go.Scatter(x=price_df.index, y=price_df[ticker], name=ticker, mode="lines"))
        fig_price.update_layout(title="Adjusted Closing Prices", xaxis_title="Date", yaxis_title="Price (USD)", hovermode="x unified")
        st.plotly_chart(fig_price, use_container_width=True)
    else:
        st.warning("Please select at least one stock.")

    # Summary statistics
    st.subheader("Summary Statistics")
    def compute_stats(ret_series, name):
        ann_ret = ret_series.mean() * 252
        ann_vol = ret_series.std() * np.sqrt(252)
        skew = ret_series.skew()
        kurt = ret_series.kurtosis()
        min_r = ret_series.min()
        max_r = ret_series.max()
        return {"Ticker": name, "Ann. Return": f"{ann_ret:.2%}", "Ann. Volatility": f"{ann_vol:.2%}",
                "Skewness": f"{skew:.3f}", "Kurtosis": f"{kurt:.3f}",
                "Min Daily Return": f"{min_r:.2%}", "Max Daily Return": f"{max_r:.2%}"}

    stats_rows = [compute_stats(returns[t], t) for t in price_df.columns]
    if sp500_returns is not None:
        stats_rows.append(compute_stats(sp500_returns, "S&P 500"))
    st.dataframe(pd.DataFrame(stats_rows).set_index("Ticker"), use_container_width=True)

    # Cumulative wealth index
    st.subheader("Cumulative Wealth Index ($10,000 Investment)")
    wealth = (1 + returns).cumprod() * 10000
    eq_weight_ret = returns.mean(axis=1)
    eq_wealth = (1 + eq_weight_ret).cumprod() * 10000

    fig_wealth = go.Figure()
    for ticker in wealth.columns:
        fig_wealth.add_trace(go.Scatter(x=wealth.index, y=wealth[ticker], name=ticker, mode="lines"))
    fig_wealth.add_trace(go.Scatter(x=eq_wealth.index, y=eq_wealth, name="Equal-Weight Portfolio", mode="lines", line=dict(dash="dash", width=2)))
    if sp500_returns is not None:
        sp500_wealth = (1 + sp500_returns).cumprod() * 10000
        fig_wealth.add_trace(go.Scatter(x=sp500_wealth.index, y=sp500_wealth, name="S&P 500", mode="lines", line=dict(dash="dot", width=2)))
    fig_wealth.update_layout(title="Growth of $10,000 Investment", xaxis_title="Date", yaxis_title="Portfolio Value (USD)", hovermode="x unified")
    st.plotly_chart(fig_wealth, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — RISK & DISTRIBUTION
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("Risk & Distribution Analysis")

    # Rolling volatility
    st.subheader("Rolling Annualized Volatility")
    roll_window = st.select_slider("Rolling window (days):", options=[20, 30, 60, 90], value=30)
    roll_vol = returns.rolling(roll_window).std() * np.sqrt(252)
    fig_vol = go.Figure()
    for ticker in roll_vol.columns:
        fig_vol.add_trace(go.Scatter(x=roll_vol.index, y=roll_vol[ticker], name=ticker, mode="lines"))
    fig_vol.update_layout(title=f"{roll_window}-Day Rolling Annualized Volatility", xaxis_title="Date", yaxis_title="Annualized Volatility", hovermode="x unified")
    st.plotly_chart(fig_vol, use_container_width=True)

    # Distribution analysis
    st.subheader("Return Distribution Analysis")
    selected_stock = st.selectbox("Select a stock:", options=price_df.columns.tolist())
    stock_ret = returns[selected_stock].dropna()

    plot_type = st.radio("Plot type:", ["Histogram + Normal Fit", "Q-Q Plot"], horizontal=True)

    if plot_type == "Histogram + Normal Fit":
        mu, sigma = stats.norm.fit(stock_ret)
        x_range = np.linspace(stock_ret.min(), stock_ret.max(), 200)
        pdf_fitted = stats.norm.pdf(x_range, mu, sigma)
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(x=stock_ret, nbinsx=60, histnorm="probability density", name="Daily Returns", opacity=0.6))
        fig_hist.add_trace(go.Scatter(x=x_range, y=pdf_fitted, mode="lines", name="Normal Fit", line=dict(color="red", width=2)))
        fig_hist.update_layout(title=f"{selected_stock} Return Distribution", xaxis_title="Daily Return", yaxis_title="Density")
        st.plotly_chart(fig_hist, use_container_width=True)
    else:
        qq = stats.probplot(stock_ret)
        theoretical_q = qq[0][0]
        sample_q = qq[0][1]
        slope, intercept = qq[1][0], qq[1][1]
        line_y = slope * theoretical_q + intercept
        fig_qq = go.Figure()
        fig_qq.add_trace(go.Scatter(x=theoretical_q, y=sample_q, mode="markers", name="Returns", marker=dict(size=4)))
        fig_qq.add_trace(go.Scatter(x=theoretical_q, y=line_y, mode="lines", name="Normal Line", line=dict(color="red")))
        fig_qq.update_layout(title=f"{selected_stock} Q-Q Plot", xaxis_title="Theoretical Quantiles", yaxis_title="Sample Quantiles")
        st.plotly_chart(fig_qq, use_container_width=True)

    # Jarque-Bera test
    jb_stat, jb_p = stats.jarque_bera(stock_ret)
    st.markdown(f"**Jarque-Bera Test:** Statistic = {jb_stat:.2f}, p-value = {jb_p:.4f}")
    if jb_p < 0.05:
        st.error("❌ Rejects normality (p < 0.05)")
    else:
        st.success("✅ Fails to reject normality (p ≥ 0.05)")

    # Box plot
    st.subheader("Daily Return Distributions — Box Plot")
    fig_box = go.Figure()
    for ticker in returns.columns:
        fig_box.add_trace(go.Box(y=returns[ticker], name=ticker))
    fig_box.update_layout(title="Daily Return Box Plot", xaxis_title="Stock", yaxis_title="Daily Return")
    st.plotly_chart(fig_box, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — CORRELATION & PORTFOLIO
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("Correlation & Diversification")

    # Correlation heatmap
    st.subheader("Correlation Heatmap")
    corr_matrix = returns.corr()
    fig_heat = px.imshow(corr_matrix, text_auto=".2f", color_continuous_scale="RdBu_r",
                         zmin=-1, zmax=1, title="Pairwise Correlation of Daily Returns")
    fig_heat.update_layout(xaxis_title="Stock", yaxis_title="Stock")
    st.plotly_chart(fig_heat, use_container_width=True)

    # Scatter plot
    st.subheader("Return Scatter Plot")
    tickers_list = price_df.columns.tolist()
    col_a, col_b = st.columns(2)
    with col_a:
        scatter_a = st.selectbox("Stock A:", tickers_list, index=0, key="scatter_a")
    with col_b:
        scatter_b = st.selectbox("Stock B:", tickers_list, index=min(1, len(tickers_list)-1), key="scatter_b")

    if scatter_a != scatter_b:
        fig_scatter = px.scatter(x=returns[scatter_a], y=returns[scatter_b],
                                 labels={"x": f"{scatter_a} Daily Return", "y": f"{scatter_b} Daily Return"},
                                 title=f"{scatter_a} vs {scatter_b} Daily Returns",
                                 trendline="ols")
        st.plotly_chart(fig_scatter, use_container_width=True)
    else:
        st.warning("Please select two different stocks.")

    # Rolling correlation
    st.subheader("Rolling Correlation")
    col_c, col_d = st.columns(2)
    with col_c:
        roll_a = st.selectbox("Stock A:", tickers_list, index=0, key="roll_a")
    with col_d:
        roll_b = st.selectbox("Stock B:", tickers_list, index=min(1, len(tickers_list)-1), key="roll_b")
    roll_corr_window = st.slider("Rolling window (days):", min_value=20, max_value=120, value=60, step=10)

    if roll_a != roll_b:
        rolling_corr = returns[roll_a].rolling(roll_corr_window).corr(returns[roll_b])
        fig_rcorr = go.Figure()
        fig_rcorr.add_trace(go.Scatter(x=rolling_corr.index, y=rolling_corr, mode="lines", name=f"{roll_a} vs {roll_b}"))
        fig_rcorr.update_layout(title=f"{roll_corr_window}-Day Rolling Correlation: {roll_a} vs {roll_b}",
                                 xaxis_title="Date", yaxis_title="Correlation")
        st.plotly_chart(fig_rcorr, use_container_width=True)
    else:
        st.warning("Please select two different stocks.")

    # Two-asset portfolio explorer
    st.subheader("🎯 Two-Asset Portfolio Explorer")
    st.info("""
    **What does this show?** When you combine two stocks into a portfolio, the overall risk (volatility)
    can actually be *lower* than either stock alone — this is the magic of diversification!
    The curve below shows portfolio volatility at every possible mix of the two stocks.
    The dip in the curve is the diversification benefit — and it's stronger when the two stocks
    have lower correlation with each other.
    """)

    col_e, col_f = st.columns(2)
    with col_e:
        port_a = st.selectbox("Stock A:", tickers_list, index=0, key="port_a")
    with col_f:
        port_b = st.selectbox("Stock B:", tickers_list, index=min(1, len(tickers_list)-1), key="port_b")

    if port_a != port_b:
        weight_a = st.slider(f"Weight on {port_a} (%):", min_value=0, max_value=100, value=50, step=1) / 100
        weight_b = 1 - weight_a

        ann_returns = returns.mean() * 252
        ann_cov = returns.cov() * 252

        port_ret = weight_a * ann_returns[port_a] + weight_b * ann_returns[port_b]
        port_var = (weight_a**2 * ann_cov.loc[port_a, port_a] +
                    weight_b**2 * ann_cov.loc[port_b, port_b] +
                    2 * weight_a * weight_b * ann_cov.loc[port_a, port_b])
        port_vol = np.sqrt(port_var)

        col1, col2 = st.columns(2)
        col1.metric("Portfolio Annualized Return", f"{port_ret:.2%}")
        col2.metric("Portfolio Annualized Volatility", f"{port_vol:.2%}")

        weights_range = np.linspace(0, 1, 101)
        vols = []
        rets = []
        for w in weights_range:
            v = (w**2 * ann_cov.loc[port_a, port_a] +
                 (1-w)**2 * ann_cov.loc[port_b, port_b] +
                 2 * w * (1-w) * ann_cov.loc[port_a, port_b])
            vols.append(np.sqrt(v))
            rets.append(w * ann_returns[port_a] + (1-w) * ann_returns[port_b])

        fig_port = go.Figure()
        fig_port.add_trace(go.Scatter(x=weights_range * 100, y=vols, mode="lines", name="Portfolio Volatility"))
        fig_port.add_trace(go.Scatter(x=[weight_a * 100], y=[port_vol], mode="markers",
                                      marker=dict(size=12, color="red", symbol="star"),
                                      name="Current Weight"))
        fig_port.add_hline(y=ann_cov.loc[port_a, port_a]**0.5, line_dash="dot", line_color="blue",
                           annotation_text=f"{port_a} solo vol")
        fig_port.add_hline(y=ann_cov.loc[port_b, port_b]**0.5, line_dash="dot", line_color="green",
                           annotation_text=f"{port_b} solo vol")
        fig_port.update_layout(title=f"Portfolio Volatility vs Weight on {port_a}",
                                xaxis_title=f"Weight on {port_a} (%)",
                                yaxis_title="Annualized Volatility")
        st.plotly_chart(fig_port, use_container_width=True)
    else:
        st.warning("Please select two different stocks.")