import sqlite3
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from Sim import PortfolioConfig, simulate_portfolio
from history_db import build_database, read_window


st.set_page_config(page_title="Retirement Monte Carlo", layout="wide")
st.title("Retirement Monte Carlo Simulator")

try:
    build_database()
except (ValueError, OSError, sqlite3.Error) as exc:
    st.error(f"Cannot load historical inputs. {exc}")
    st.stop()

with st.sidebar:
    st.header("Settings")
    years = st.number_input("Years to simulate", min_value=1, max_value=80, value=35)
    n_sims = st.number_input("Number of simulations", min_value=100, max_value=200000, value=10000, step=100)
    initial_balance = st.number_input("Initial balance ($)", min_value=0.0, value=0.0, step=1000.0, format="%.2f")
    sampling = st.selectbox("Return sampling", ["iid", "block"], index=0)
    block_size = st.slider("Block size (years)", min_value=2, max_value=10, value=3)
    seed = st.number_input("Random seed (set -1 for random)", min_value=-1, value=42)
    use_inflation = st.checkbox("Show real (inflation-adjusted) results", value=True)
    st.markdown("---")
    st.subheader("Market history")
    dataset = st.radio("Source", ["etf", "proxy"], format_func={
        "etf": "ETF returns", "proxy": "Long-run US proxies"
    }.get)
    defaults = ["VOO", "BND"] if dataset == "etf" else ["SP500", "UST10"]
    if dataset == "proxy":
        st.caption("SP500 includes dividends. UST10 represents 10-year US Treasury returns. It differs from a broad bond fund like BND.")
    try:
        history = read_window(dataset, real=use_inflation)["returns_annual"].index
    except ValueError as exc:
        st.warning(f"{exc} Turn off inflation adjustment to use nominal data.")
        st.stop()
    bounds = (int(history.min()), int(history.max()))
    if bounds[0] == bounds[1]:
        start, end = bounds
    else:
        start, end = st.slider("Historical years (inclusive)", *bounds, value=bounds,
                               key=f"window_{dataset}_{use_inflation}")
    market = read_window(dataset, start, end, real=use_inflation)
    available_tickers = list(market["returns_annual"].columns)
    sample_size = len(market["returns_annual"])
    st.caption(f"{sample_size} historical years available for sampling.")
    if sampling == "block" and sample_size <= block_size:
        st.warning("Choose more years than the block size for varied paths.")
    picked = st.multiselect("Assets", available_tickers, default=defaults, key=dataset)
    weights_inputs = {}
    for t in picked:
        default = 0.5 if t in defaults else 0.0
        weights_inputs[t] = st.number_input(f"Weight for {t}", min_value=0.0, value=default, step=0.05)

if len(weights_inputs) == 0:
    st.stop()
w_series = pd.Series(weights_inputs, dtype=float)
if w_series.sum() <= 0:
    st.stop()
weights = (w_series / w_series.sum()).to_dict()

st.subheader("Contribution Schedule")
default_years = list(range(years))
default_contrib = [5000.0] * min(years, 5) + [10000.0] * max(0, years - 5)
contrib_df = pd.DataFrame({"year_idx": default_years, "contribution": default_contrib[:years]})
edited = st.data_editor(
    contrib_df,
    num_rows="fixed",
    width="stretch",
    hide_index=True,
    column_config={
        "year_idx": st.column_config.NumberColumn("Year (0-based)", step=1, disabled=True),
        "contribution": st.column_config.NumberColumn("Contribution ($)", step=500.0, format="%.2f"),
    },
)
contributions_series = edited.set_index("year_idx")["contribution"].reindex(range(years)).fillna(0.0)

run = st.button("Run Simulation", type="primary")
if run:
    cfg = PortfolioConfig(
        weights=weights,
        years=int(years),
        n_sims=int(n_sims),
        initial_balance=float(initial_balance),
        sampling=sampling,
        block_size=int(block_size),
        seed=(None if int(seed) == -1 else int(seed)),
    )
    try:
        res = simulate_portfolio(market, cfg, contributions_series, use_inflation)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    history = res["history_years"]
    st.caption(f"Historical sample · {history[0]}–{history[-1]} · {len(history)} years")
    st.caption("Deposits occur at the start of each year. Shaded bands cover the middle 50% and 90% of simulated balances at each year.")

    def fan_chart(df: pd.DataFrame, title: str):
        x = df.index
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(x)+list(x[::-1]), y=list(df["p75"])+list(df["p25"][::-1]),
                                 fill="toself", fillcolor="rgba(0,0,0,0.08)", line=dict(color="rgba(0,0,0,0)"),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=list(x)+list(x[::-1]), y=list(df["p95"])+list(df["p5"][::-1]),
                                 fill="toself", fillcolor="rgba(0,0,0,0.03)", line=dict(color="rgba(0,0,0,0)"),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=df["p95"], mode="lines", name="95th", line=dict(dash="dot")))
        fig.add_trace(go.Scatter(x=x, y=df["p75"], mode="lines", name="75th", line=dict(dash="dash")))
        fig.add_trace(go.Scatter(x=x, y=df["p50"], mode="lines", name="50th", line=dict(width=3)))
        fig.add_trace(go.Scatter(x=x, y=df["p25"], mode="lines", name="25th", line=dict(dash="dash")))
        fig.add_trace(go.Scatter(x=x, y=df["p5"], mode="lines", name="5th", line=dict(dash="dot")))
        fig.update_layout(title=title, xaxis_title="Year", yaxis_title="Portfolio Value ($)",
                          hovermode="x unified", template="plotly_white",
                          legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        return fig

    col1, col2 = st.columns(2)
    col1.plotly_chart(fan_chart(res["percentiles_nominal"], "Nominal Portfolio Value (Percentiles)"), width="stretch")
    if res["percentiles_real"] is not None:
        col2.plotly_chart(fan_chart(res["percentiles_real"], "Real (Inflation-Adjusted) Portfolio Value (Percentiles)"), width="stretch")
    else:
        col2.info("Inflation adjustment is off or CPI data missing.")

    st.subheader("Download Results")
    def to_csv_bytes(df: pd.DataFrame) -> bytes:
        return df.to_csv(index=True).encode("utf-8")
    st.download_button("Download nominal percentiles (CSV)", data=to_csv_bytes(res["percentiles_nominal"]),
                       file_name="mc_percentiles_nominal.csv", mime="text/csv")
    if res["percentiles_real"] is not None:
        st.download_button("Download real percentiles (CSV)", data=to_csv_bytes(res["percentiles_real"]),
                           file_name="mc_percentiles_real.csv", mime="text/csv")
    st.write("**Nominal percentiles (head):**")
    st.dataframe(res["percentiles_nominal"].head(12))
    if res["percentiles_real"] is not None:
        st.write("**Real percentiles (head):**")
        st.dataframe(res["percentiles_real"].head(12))
