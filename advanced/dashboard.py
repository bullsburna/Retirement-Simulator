"""Streamlit controls for the multi-account engine. No user input is stored in SQLite."""

import pandas as pd
import plotly.express as px
import streamlit as st

import charts

from .funds import MUTUAL, catalog, common_market, lookup, stats, validate_custom
from .plan import ACCOUNTS, EVENTS, ORDERS, Plan, project, schedule

EXPENSES = {
    "VOO": 0.0003,
    "BND": 0.0003,
    "VTI": 0.0003,
    "VTSAX": 0.0004,
    "FXAIX": 0.00015,
    "FSKAX": 0.00015,
}
DEFAULTS = pd.DataFrame(
    {
        "Account": ACCOUNTS,
        "Balance": [15000.0, 5000.0, 0.0, 5000.0, 5000.0],
        "Save %": [8.0, 4.0, 0.0, 3.0, 2.0],
        "Extra fee %": [0.0] * 5,
    }
)


def cash(label, value):
    return st.number_input(label, 0.0, 1e8, float(value), step=1000.0, format="%.0f")


def settings():
    with st.sidebar:
        st.header("Timeline")
        age = st.number_input("Current age", 18, 100, 30)
        retire = st.number_input("Retire at", 18, 110, 65)
        end = st.number_input("Plan until age (exclusive)", 19, 111, 95)
        pay = cash("Annual salary ($)", 80000)
        growth = st.number_input("Real salary growth (%)", -10.0, 15.0, 1.0, step=0.5)
        spend = cash("Annual retirement spending ($)", 55000)
        with st.expander("Employer match"):
            match = st.number_input("Match per dollar (%)", 0.0, 200.0, 50.0)
            cap = st.number_input("Match up to this % of pay", 0.0, 100.0, 6.0)
            st.caption("Match goes to the traditional 401(k).")
        with st.expander("Social Security"):
            ss = cash("Annual benefit ($)", 18000)
            claim = st.number_input("Claim at age", 62, 70, 67)
        with st.expander("Taxes and conversions"):
            state = st.number_input("Flat state rate (%)", 0.0, 15.0, 0.0, step=0.25)
            income = st.number_input(
                "Brokerage distribution yield (%)", 0.0, 20.0, 2.0, step=0.25
            )
            qualified = st.number_input("Qualified share (%)", 0.0, 100.0, 75.0)
            conv = cash("Annual Roth conversion ($)", 0)
            low, high = st.slider("Conversion ages (inclusive)", 60, 110, (65, 72))
            st.caption("Conversions begin in retirement, after required distributions.")
        with st.expander("Monte Carlo settings"):
            n = st.select_slider(
                "Paths", options=[250, 500, 1000, 2500, 5000, 10000], value=1000
            )
            block = st.number_input(
                "Consecutive years per draw",
                1,
                10,
                3,
                help="One draws independent years.",
            )
            seed = st.number_input("Seed", 0, 999999, 42)
    return Plan(
        age=age,
        retire=retire,
        end=end,
        salary=pay,
        growth=growth / 100,
        budget=spend,
        match_rate=match / 100,
        match_cap=cap / 100,
        social=ss,
        claim=claim,
        state=state / 100,
        conversion=conv,
        convert_from=low,
        convert_until=high,
        yield_rate=income / 100,
        qualified=qualified / 100,
        paths=n,
        seed=seed,
        block=block,
    )


def accounts():
    st.subheader("Balances and savings")
    st.caption(
        "Save % is your share of salary. Use zero for an unused account. Only enter fees beyond those in fund returns."
    )
    number = st.column_config.NumberColumn
    table = st.data_editor(
        DEFAULTS,
        hide_index=True,
        disabled=["Account"],
        key="accounts",
        column_config={
            "Balance": number(
                "Balance ($)", min_value=0.0, max_value=1e9, required=True
            ),
            "Save %": number(min_value=0.0, max_value=100.0, required=True),
            "Extra fee %": number(min_value=0.0, max_value=5.0, required=True),
        },
    )
    with st.expander("Opening cost basis and Roth contributions"):
        st.caption(
            "Enter unrecovered contributions and purchase cost. Defaults assume the entire opening balance is basis."
        )
        basis = [
            cash(label, table.Balance.iloc[i])
            for label, i in [
                ("Roth 401(k) contributions ($)", 1),
                ("Roth IRA contributions ($)", 3),
                ("Brokerage basis ($)", 4),
            ]
        ]
    return (
        table.Balance.tolist(),
        table["Save %"].to_numpy() / 100,
        table["Extra fee %"].to_numpy() / 100,
        basis,
    )


def universe():
    frame = catalog()
    with st.expander("Search funds or add your own history"):
        st.write(
            "The bundled catalog works offline. An optional lookup sends only the ticker to Yahoo Finance. Uploaded histories stay in this session."
        )
        symbol = st.text_input("US ticker", max_chars=12).strip().upper()
        if st.button("Look up ticker"):
            if symbol in frame:
                st.info("Already in the catalog. Select it below.")
            else:
                try:
                    found = lookup(symbol)
                except Exception:  # noqa: BLE001 - isolate optional provider failures
                    st.warning("No usable history returned. Try the annual CSV option.")
                else:
                    st.session_state.setdefault("lookups", {})[symbol] = found
                    st.success(f"Added {symbol}. Select it below and assign a weight.")
        for data in st.session_state.get("lookups", {}).values():
            frame = frame.join(data, how="outer")
        upload = st.file_uploader(
            "Annual returns CSV",
            type="csv",
            help="Columns: year,MYFUND. Enter 0.08 for 8%. Include all complete years and no personal information.",
        )
        if upload:
            if upload.size > 100000:
                raise ValueError("Keep the CSV below 100 KB.")
            extra = validate_custom(pd.read_csv(upload, index_col=0))
            if set(extra).intersection(frame.columns):
                raise ValueError("Use unique symbols for uploaded holdings.")
            frame = frame.join(extra, how="outer")
        meta = []
        for ticker in frame:
            series = frame[ticker].dropna()
            kind = (
                "Benchmark"
                if ticker in ("SP500", "UST10")
                else "Mutual fund"
                if ticker in MUTUAL
                else "ETF or custom"
            )
            meta.append(
                [
                    ticker,
                    kind,
                    series.index.min(),
                    series.index.max(),
                    f"{EXPENSES[ticker]:.3%}" if ticker in EXPENSES else "—",
                ]
            )
        st.dataframe(
            pd.DataFrame(
                meta, columns=["Symbol", "Type", "From", "To", "Expense ratio"]
            ),
            hide_index=True,
        )
        st.caption(
            "Selected published expenses are for reference only. A dash means unlisted. Adjusted returns already reflect fund expenses."
        )
    return frame


def portfolio(plan):
    st.subheader("Investments")
    frame = universe()
    picked = st.multiselect(
        "Search symbols for your accounts",
        list(frame),
        default=["SP500", "UST10"],
        max_selections=10,
    )
    if not picked:
        raise ValueError("Choose at least one investment.")
    st.caption(
        "SP500 and UST10 are historical benchmarks. Enter relative weights in each row. Each account is rebalanced annually."
    )
    initial = pd.DataFrame({"Account": ACCOUNTS})
    for j, ticker in enumerate(picked):
        initial[ticker] = [70.0 if j == 0 else 30.0 if j == 1 else 0.0] * 5
    raw = st.data_editor(
        initial,
        hide_index=True,
        disabled=["Account"],
        key="weights_" + "_".join(picked),
        column_config={
            t: st.column_config.NumberColumn(
                min_value=0.0, max_value=100.0, required=True
            )
            for t in picked
        },
    )
    weights = raw.set_index("Account")
    if (weights.sum(axis=1) <= 0).any():
        raise ValueError(
            "Each row needs an allocation, including accounts that may receive transfers."
        )
    weights = weights.div(weights.sum(axis=1), axis=0)
    active = weights.loc[:, weights.sum() > 0]
    m = common_market(frame, active.columns)
    first, last = map(
        int, [m["returns_annual"].index.min(), m["returns_annual"].index.max()]
    )
    start, stop = st.slider(
        "History to sample", first, last, (first, last), key=f"range_{first}_{last}"
    )
    market = {key: series.loc[start:stop] for key, series in m.items()}
    returns = market["returns_annual"]
    st.caption(
        f"{len(returns)} overlapping years with inflation. Only symbols with nonzero weight enter the sample."
    )
    if len(returns) <= plan.block:
        raise ValueError("Use more history than the block length.")
    if len(returns) < 20:
        st.warning("Short sample. The results can depend heavily on a few years.")
    with st.expander("Normalized allocations, performance and correlations"):
        fig = px.bar(
            active.reset_index(),
            y="Account",
            x=list(active.columns),
            orientation="h",
            color_discrete_sequence=[
                "#076E62",
                "#183E54",
                "#DC783C",
                "#529FCC",
                "#B69040",
                "#7D5782",
                "#72BB89",
                "#934432",
                "#5073A2",
                "#8F969C",
            ],
        )
        fig.update_layout(
            height=300,
            xaxis_tickformat=".0%",
            xaxis_title="",
            legend_title="",
            yaxis_title="",
        )
        st.plotly_chart(fig, theme=None)
        st.dataframe(stats(returns).map(lambda v: f"{v:.2%}"))
        st.write("Annual return correlations")
        st.dataframe(returns.corr().round(3))
    return active.to_dict("records"), market


def life_events():
    st.subheader("Life events")
    st.caption(
        "Add rows as needed. Amounts are annual dollars unless marked %. A saving change adds percentage points to traditional 401(k) savings. Career breaks suspend salary and contributions. Use one year for promotions or one-time costs."
    )
    frame = pd.DataFrame(
        {
            "Event": pd.Series(dtype=str),
            "Age": pd.Series(dtype=int),
            "Years": pd.Series(dtype=int),
            "Amount": pd.Series(dtype=float),
        }
    )
    col = st.column_config
    rows = st.data_editor(
        frame,
        key="events",
        hide_index=True,
        num_rows="dynamic",
        column_config={
            "Event": col.SelectboxColumn(options=EVENTS, required=True),
            "Age": col.NumberColumn(min_value=18, max_value=110, step=1, required=True),
            "Years": col.NumberColumn(
                min_value=1, max_value=93, step=1, default=1, required=True
            ),
            "Amount": col.NumberColumn(
                min_value=-1e7, max_value=1e7, default=0.0, required=True
            ),
        },
    )
    if rows.isna().any().any():
        raise ValueError("Complete or remove the unfinished event.")
    return list(rows.itertuples(index=False, name=None))


def display(results, calendar, plan):
    scores = pd.DataFrame([summary for _, summary in results.values()]).set_index(
        "Order"
    )
    st.subheader("Withdrawal strategies")
    st.caption(
        "Funding includes planned costs before retirement. All orders share market draws. Balance columns show medians. Taxes are path averages, including wages."
    )
    st.dataframe(
        scores,
        column_config={
            c: st.column_config.NumberColumn(c, format="dollar")
            for c in scores
            if c not in ["Funded", "Effective rate"]
        }
        | {
            c: st.column_config.NumberColumn(c, format="percent")
            for c in ["Funded", "Effective rate"]
        },
    )
    st.caption(
        "After tax estimates immediate liquidation at retirement without other income. Effective rate divides total retirement taxes by gross modeled retirement income (including conversions, gains and full benefits) across all paths."
    )
    selected = st.radio("Inspect strategy", list(ORDERS), horizontal=True)
    annual, summary = results[selected]
    a, b, c = st.columns(3)
    a.metric("Fully funded", f"{summary['Funded']:.1%}")
    b.metric("At retirement", f"${summary['At retirement']:,.0f}")
    c.metric("After tax if liquidated", f"${summary['After tax']:,.0f}")
    fig = px.line(
        annual,
        y=["p5", "p50", "p95"],
        labels={"value": "End-of-year balance ($)", "variable": "Percentile"},
        color_discrete_sequence=[charts.RUST, charts.TEAL, charts.INK],
    )
    fig.add_vline(x=plan.retire, line_dash="dot", annotation_text="Retirement")
    st.plotly_chart(fig)
    st.caption(
        "Annual balances are end-of-year medians by account. Their sum can differ from the portfolio median. Cash flows are means."
    )
    st.dataframe(annual.round(2))
    for col, label, frame in zip(
        st.columns(3),
        ["Strategies", "Annual results", "Contribution schedule"],
        [scores, annual, calendar],
    ):
        col.download_button(
            label + " CSV",
            frame.to_csv(),
            file_name=label.lower().replace(" ", "_") + ".csv",
            mime="text/csv",
            on_click="ignore",
        )


def show():
    st.caption("ADVANCED   /   SINGLE FILER   /   CONSTANT 2026 DOLLARS")
    st.info(
        "Illustrative tax estimates. Assumes deductible traditional IRA deposits only and qualified Roth withdrawals from age 60. A flat state rate is optional. No payroll tax or household spending budget before retirement."
    )
    st.markdown(
        "[Tax assumptions, exclusions and sources](https://github.com/bullsburna/Retirement-Simulator/blob/main/ADVANCED.md)"
    )
    try:
        plan = settings()
        balances, rates, fees, basis = accounts()
        allocations, market = portfolio(plan)
        events = life_events()
        calendar = schedule(plan, rates, events)
        if calendar.unallocated.sum() > 0.01:
            st.warning(
                f"${calendar.unallocated.sum():,.0f} of requested deposits excluded over the plan by contribution or eligibility assumptions. These amounts are not reinvested."
            )
        with st.expander("Check annual deposits, salary and employer match"):
            st.dataframe(calendar.round(2))
        signature = (
            plan,
            tuple(balances),
            tuple(basis),
            tuple(fees),
            repr(allocations),
            calendar.to_csv(),
            market["returns_annual"].to_csv(),
            market["inflation_annual"].to_csv(),
        )
        if st.button("Run advanced simulation", key="run_advanced", type="primary"):
            with st.spinner("Comparing three withdrawal orders…"):
                results = {
                    name: project(
                        plan, calendar, balances, basis, allocations, market, name, fees
                    )
                    for name in ORDERS
                }
                st.session_state.advanced_results = (signature, results)
        saved = st.session_state.get("advanced_results")
        if saved and saved[0] == signature:
            display(saved[1], calendar, plan)
        elif saved:
            st.info("Inputs changed. Run the simulation to refresh results.")
    except (ValueError, ArithmeticError, TypeError, UnicodeError) as exc:
        st.error(str(exc))
