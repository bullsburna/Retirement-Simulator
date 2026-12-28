import sqlite3
import secrets

import charts
from analysis_tools import backtest, compare
import pandas as pd
from dataclasses import replace
import streamlit as st

from Sim import PortfolioConfig, Spending, simulate_portfolio
from history_db import build_database, read_window


st.set_page_config(page_title="Retirement lab", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 3.5rem; max-width: 1500px}
[data-testid="stMetric"] {background: white; border: 1px solid #dce5ea;
 border-radius: 12px; padding: 12px 16px}
[data-testid="stMetricValue"] {font-size: clamp(1.3rem,2vw,2rem); font-weight:600}
h1, h2, h3 {letter-spacing: -0.03em}
</style>
""", unsafe_allow_html=True)

st.title("Retirement lab")

try:
    build_database()
except (ValueError, OSError, sqlite3.Error) as exc:
    st.error(f"Cannot load historical inputs. {exc}")
    st.stop()

if st.sidebar.toggle("Advanced mode", key="advanced_mode",
                     help="Plan across five account types, taxes and life events."):
    from advanced.dashboard import show
    show()
    st.stop()

with st.sidebar:
    st.header("Your plan")
    years = st.number_input("Years until retirement", min_value=0, max_value=80, value=35)
    retirement = st.number_input("Years in retirement", 0, 60, 30)
    budget = st.number_input("Annual spending ($)", 0.0, value=25000.0, step=1000.0,
                             disabled=not retirement)
    n_sims = st.number_input("Number of simulations", min_value=100, max_value=200000, value=10000, step=100)
    initial_balance = st.number_input("Initial balance ($)", min_value=0.0, value=0.0, step=1000.0, format="%.2f")
    sampling = st.selectbox("Return sampling", ["iid", "block"], index=0,
                            help="iid draws independent years. Block samples consecutive years together.")
    block_size = st.slider("Block size (years)", min_value=2, max_value=10, value=3, disabled=sampling != "block")
    seed = st.number_input("Random seed (set -1 for random)", min_value=-1, value=42)
    use_inflation = st.checkbox("Adjust spending and balances for inflation", value=True)
    st.caption("Spending rises with sampled CPI. Deposits stay nominal." if use_inflation
               else "Both spending and deposits stay fixed in nominal dollars.")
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
    if sampling == "block" and sample_size < block_size:
        st.warning("Choose more years than the block size for varied paths.")
    picked = st.multiselect("Assets", available_tickers, default=defaults, key=dataset)
    weights_inputs = {}
    for t in picked:
        default = 0.5 if t in defaults else 0.0
        weights_inputs[t] = st.number_input(f"Weight for {t}", min_value=0.0, value=default, step=0.05)


w_series = pd.Series(weights_inputs, dtype=float)
if w_series.sum() <= 0 or not (years or retirement):
    st.info("Choose positive portfolio weights and at least one year.")
    st.stop()
weights = (w_series / w_series.sum()).to_dict()

basis = "Starting-year dollars" if use_inflation else "Nominal dollars"
st.write("  ·  ".join(f"**{asset}** {weight:.1%}" for asset, weight in weights.items() if weight)
         + f"  ·  {years} years saving  ·  {retirement} years spending")
st.caption(f"Historical sample · {start}–{end} · {sample_size} years · {basis}")
if years:
    with st.expander("Annual deposits  /  edit schedule"):
        st.caption("Deposits earn returns from the start of each year. Year 1 starts today.")
        deposits = st.data_editor(
            pd.DataFrame({"Year": range(1, years + 1),
                          "Deposit": [5000.0 if y < 5 else 10000.0 for y in range(years)]}),
            disabled=["Year"], hide_index=True, key=f"deposits_{years}",
            column_config={"Deposit": st.column_config.NumberColumn(
                "Nominal deposit ($)", min_value=0.0, step=500.0, required=True)},
        )["Deposit"]
else:
    deposits = pd.Series(dtype=float)

plan = Spending(retirement, budget if retirement else 0)
run = st.button("Run simulation", type="primary", key="simulate")
# Preserve a random run through tab changes and downloads until explicitly resampled.
if run or "draw_seed" not in st.session_state:
    st.session_state.draw_seed = secrets.randbelow(2**32)
actual_seed = seed if seed >= 0 else st.session_state.draw_seed
cfg = PortfolioConfig(weights, years, n_sims, initial_balance, sampling, block_size, actual_seed)
signature = (repr(cfg), plan, tuple(deposits), dataset, start, end, use_inflation,
             market["returns_annual"].to_numpy().tobytes(),
             market["inflation_annual"].to_numpy().tobytes() if use_inflation else None)
state = st.session_state
if run or state.get("signature") != signature:
    try:
        result = simulate_portfolio(market, cfg, deposits, use_inflation,
                                    spending=plan, keep_paths=False)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    state.signature = signature
    state.result = result
    state.pop("comparison", None)
    state.pop("validation", None)
result = state.result
q = result["percentiles_real" if use_inflation else "percentiles_nominal"]
cards = st.columns(3)
cards[0].metric("Median at retirement", f"${q.loc[years, 'p50']:,.0f}")
cards[1].metric("Median ending balance", f"${q.iloc[-1].p50:,.0f}")
cards[2].metric("All payments covered", f"{result['success']:.1%}" if retirement else "N/A")
st.caption(f"{n_sims:,} paths · Seed {actual_seed} · Results update with inputs. "
           + ("Run again for new draws." if seed < 0 else "Set seed to −1 for new draws."))
if not retirement:
    st.info("Accumulation only. Set years in retirement above zero to test withdrawals.")
elif not budget:
    st.info("With no spending, every path covers the requested payments.")
if sample_size == 1 or (sampling == "block" and sample_size == block_size):
    st.warning("This window produces a single market sequence. Percentiles will coincide.")

def export(label, frame, filename, index=True):
    st.download_button(label, frame.to_csv(index=index).encode(), file_name=filename,
                       mime="text/csv", on_click="ignore")


overview, scenarios, validation, data = st.tabs(
    ["Projection", "Compare plans", "Backtest", "Data & exports"])
with overview:
    st.subheader("Portfolio balance")
    chart_basis = st.radio("Chart units", ["Starting-year dollars", "Nominal dollars"],
                           horizontal=True, label_visibility="collapsed") if use_inflation else basis
    shown = q if chart_basis == basis else result["percentiles_nominal"]
    st.plotly_chart(charts.projection(shown, years), width="stretch", theme=None)
    st.caption(f"{chart_basis}. Bands show the middle 50% and 90% at each date. One path may move between bands.")
    if retirement:
        st.subheader("Paths still covering every payment")
        st.plotly_chart(charts.survival(result["funded"]), width="stretch", theme=None)
        missed = result["first_shortfall"]
        st.caption(f"{(missed > 0).sum():,} paths missed at least one payment. "
                   "A final payment that uses the remaining balance counts as covered.")

with scenarios:
    st.subheader("How sensitive is the plan?")
    st.write("Change all deposits or annual spending by the same percentage. Each plan uses the same market draws.")
    if not retirement:
        st.info("Add retirement years to compare spending plans.")
    else:
        change = st.slider("Change in either direction (%)", 5, 50, 20, 5)
        if st.button("Compare five plans", key="compare"):
            state.comparison = (change, compare(market, cfg, deposits, plan, use_inflation, change / 100))
        if "comparison" in state and state.comparison[0] == change:
            frame = state.comparison[1]
            st.plotly_chart(charts.sensitivity(frame), theme=None)
            st.dataframe(frame, hide_index=True, column_config={
                "scenario": "Plan", "change_pp": st.column_config.NumberColumn("Change (pp)", format="%+.2f"),
                "success": st.column_config.NumberColumn("Funded", format="percent"),
                **{k: st.column_config.NumberColumn(label, format="dollar") for k, label in
                   [("budget", "Spending"), ("total_deposits", "Nominal deposits"),
                    ("median_at_retirement", "Retirement median"), ("median_ending", "Ending median")]}})
            export("Download comparison", frame, "scenarios.csv", False)

with validation:
    st.subheader("How well did past forecasts hold up?")
    st.write("Invest $100 with the selected weights and no cash flows. Train on at least 20 years, then test every later window using only earlier observations.")
    horizon = st.selectbox("Forecast length (years)", [1, 3, 5, 10, 20], index=2)
    if sample_size < 20 + horizon:
        st.info(f"Select at least {20 + horizon} years. Try long-run US proxies in the sidebar.")
    else:
        if st.button("Run historical test", key="backtest"):
            test_cfg = replace(cfg, n_sims=min(n_sims, 10000))
            state.validation = (horizon, backtest(market, test_cfg, use_inflation, horizon=horizon))
        if "validation" in state and state.validation[0] == horizon:
            scores = state.validation[1]
            left, middle, right = st.columns(3)
            left.metric("Inside 90% interval", f"{scores.covered.mean():.1%}")
            middle.metric("Mean absolute error", f"${scores.absolute_error.mean():.2f}")
            right.metric("Test windows", len(scores))
            st.plotly_chart(charts.validation(scores), theme=None)
            st.caption(f"{basis} · {min(n_sims, 10000):,} paths per cutoff. Orange marks misses. Overlapping windows share outcomes. This checks growth forecasts only.")
            export("Download backtest", scores, "backtest.csv", False)

with data:
    st.subheader("Year-by-year percentiles")
    st.caption("Row 0 precedes all payments. The retirement boundary precedes the first withdrawal.")
    st.dataframe(q, column_config={c: st.column_config.NumberColumn(c, format="dollar") for c in q}, width="stretch")
    export("Nominal CSV", result["percentiles_nominal"], "mc_percentiles_nominal.csv")
    if use_inflation:
        export("Inflation-adjusted CSV", q, "mc_percentiles_real.csv")
    st.caption("Annual rebalancing. No taxes, fees or outside income. Historical resampling cannot generate unseen market regimes. Results are illustrative.")
