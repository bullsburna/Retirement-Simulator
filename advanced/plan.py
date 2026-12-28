"""Single-person, five-account planning model. Inputs are 2026 purchasing power."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from Sim import PortfolioConfig, _draw_years

from .taxes import income_tax, rmd_divisor

ACCOUNTS = (
    "Traditional 401(k)",
    "Roth 401(k)",
    "Traditional IRA",
    "Roth IRA",
    "Brokerage",
)
ORDERS = {
    "Brokerage first": (4, 0, 2, 3, 1),
    "Traditional first": (0, 2, 4, 3, 1),
    "Roth first": (3, 1, 4, 0, 2),
}
EVENTS = (
    "Promotion %",
    "Career break",
    "Saving rate change (pp)",
    "One-time cost",
    "Other taxable income",
    "Spending change",
)


@dataclass(frozen=True)
class Plan:
    age: int = 30
    retire: int = 65
    end: int = 95
    salary: float = 80000
    growth: float = 0.01
    budget: float = 45000
    match_rate: float = 0.5
    match_cap: float = 0.06
    social: float = 18000
    claim: int = 67
    state: float = 0
    conversion: float = 0
    convert_from: int = 60
    convert_until: int = 72
    yield_rate: float = 0.02
    qualified: float = 0.75
    paths: int = 1000
    seed: int = 42
    block: int = 1


def schedule(plan, rates, events):
    """Build a deterministic cash-flow calendar shared by all strategies.

    Percentages in events are human-readable. Dollar events repeat for the
    stated duration, except a promotion or one-time cost, which happens once.
    """
    if not 18 <= plan.age <= plan.retire < plan.end <= 111:
        raise ValueError(
            "Check your ages. The end age must be after retirement and at most 111."
        )
    if not (
        0 <= plan.match_cap <= 1
        and 0 <= plan.match_rate <= 2
        and 62 <= plan.claim <= 70
    ):
        raise ValueError("Check employer match or benefit age.")
    if (
        len(rates) != 5
        or not np.isfinite(rates).all()
        or min(rates) < 0
        or sum(rates) > 1
    ):
        raise ValueError("Requested savings rates must total at most 100% of pay.")
    if not np.isfinite(list(vars(plan).values())).all() or not 1 <= plan.paths <= 10000:
        raise ValueError("Check plan inputs and path count.")
    if (
        min(plan.salary, plan.budget, plan.social, plan.conversion) < 0
        or plan.growth <= -1
    ):
        raise ValueError("Check income and spending inputs.")
    if (
        not 0 <= plan.state <= 0.15
        or not 0 <= plan.qualified <= 1
        or not 0 <= plan.yield_rate <= 0.2
    ):
        raise ValueError("Check tax and distribution assumptions.")
    if plan.conversion and not 60 <= plan.convert_from <= plan.convert_until:
        raise ValueError(
            "Conversions start at 60 or later and require an ordered range."
        )
    for kind, start, duration, value in events:
        if (
            kind not in EVENTS
            or not plan.age <= start < plan.end
            or duration < 1
            or start + duration > plan.end
            or not np.isfinite(value)
        ):
            raise ValueError("Check event type, start age, amount and duration.")
        if kind in ("Promotion %", "One-time cost") and duration != 1:
            raise ValueError(
                "Use one year for a permanent promotion or a one-time cost."
            )
        if (
            kind in ("Promotion %", "Other taxable income", "One-time cost")
            and value < 0
        ):
            raise ValueError("Raise, income and one-time cost must be nonnegative.")
        if kind == "Spending change" and start < plan.retire:
            raise ValueError("Use Spending change only during retirement.")
        if (
            kind in ("Promotion %", "Saving rate change (pp)", "Career break")
            and start + duration > plan.retire
        ):
            raise ValueError("Work events must finish before retirement.")
    calendar = []
    pay = plan.salary
    previous_pay = 0
    for age in range(plan.age, plan.end):
        e = dict.fromkeys(EVENTS, 0.0)
        for kind, start, duration, value in events:
            if start <= age < start + duration:
                e[kind] += 1 if kind == "Career break" else value
        if e["Promotion %"] > 500:
            raise ValueError("Limit combined promotions to 500% per year.")
        pay *= 1 + e["Promotion %"] / 100
        working = age < plan.retire
        salary = pay if working and not e["Career break"] else 0
        extra = e["Other taxable income"]
        requested = np.array(rates, dtype=float)
        requested[0] += e["Saving rate change (pp)"] / 100
        if min(requested) < 0 or sum(requested) > 1 + 1e-10:
            raise ValueError(f"Check the saving rate change at age {age}.")
        desired = requested * salary
        catch = 11250 if 60 <= age <= 63 else 8000 if age >= 50 else 0
        cap = min(salary, 24500 + catch)
        traditional = min(desired[0], cap)
        roth = min(desired[1], cap - traditional)
        # High earners' catch-up dollars are routed to the workplace Roth.
        if previous_pay > 150000 and traditional > 24500:
            roth += traditional - 24500
            traditional = 24500
        match = min(
            plan.match_rate
            * min(traditional + roth, plan.match_cap * min(salary, 360000)),
            max(0, min(72000, salary) - min(24500, traditional + roth)),
        )
        magi = salary + extra - traditional
        ira = 7500 + 1100 * (age >= 50)
        # Only model deductible traditional contributions. No after-tax IRA basis.
        deductible = (
            np.clip((91000 - magi) / 10000, 0, 1)
            if traditional + roth + match > 0
            else 1
        )
        ira_room = min(ira, max(0, salary - traditional))
        pretax = min(desired[2], ira_room, ira * deductible)
        roth_ira = min(
            desired[3], ira_room - pretax, ira * np.clip((168000 - magi) / 15000, 0, 1)
        )
        contributed = [traditional, roth, pretax, roth_ira, desired[4]]
        spending = (0 if working else plan.budget + e["Spending change"]) + e[
            "One-time cost"
        ]
        if spending < 0:
            raise ValueError(f"Negative spending at age {age}.")
        calendar.append(
            dict(
                age=age,
                salary=salary,
                other=extra,
                benefits=plan.social if age >= plan.claim else 0,
                spending=spending,
                match=match,
                unallocated=max(0, desired.sum() - sum(contributed)),
                **dict(zip(ACCOUNTS, contributed)),
            )
        )
        previous_pay = salary
        pay *= 1 + plan.growth
    return pd.DataFrame(calendar).set_index("age")


def fraction(basis, value):
    return np.divide(basis, value, out=np.zeros_like(value), where=value > 0)


def settle(bal, basis, order, age, need, ordinary, gains, benefits, state):
    """Find gross sales that fund spending plus taxes, vectorized across paths.

    The first three basis rows represent Roth 401(k), Roth IRA and brokerage.
    Sell only the incremental shortfall at each iteration. Taxes on an extra
    dollar shrink on subsequent iterations under the modeled marginal rates.
    """
    penalty = np.zeros(bal.shape[1])
    sold = np.zeros_like(penalty)
    for _ in range(64):
        tax = income_tax(ordinary, gains, benefits, state) + penalty
        remaining = need + tax - sold
        if not np.any(remaining > 0.005):
            break
        to_raise = np.maximum(remaining, 0)
        before = sold.copy()
        for i in order:
            amount = np.minimum(to_raise, bal[i])
            if not amount.any():
                continue
            if i == 4:
                cost = amount * fraction(basis[2], bal[i])
                gains += np.maximum(amount - cost, 0)
                basis[2] -= cost
            elif i in (0, 2):
                ordinary += amount
                if age < 60:
                    penalty += 0.1 * amount
            else:
                row = 0 if i == 1 else 1
                principal = (
                    amount * fraction(basis[row], bal[i])
                    if i == 1
                    else np.minimum(amount, basis[row])
                )
                basis[row] -= principal
                if age < 60:
                    taxable = np.maximum(amount - principal, 0)
                    ordinary += taxable
                    penalty += 0.1 * taxable
            bal[i] -= amount
            sold += amount
            to_raise -= amount
            if not np.any(to_raise > 0):
                break
        if np.array_equal(before, sold):
            break
    else:
        raise ArithmeticError("The withdrawal calculation did not converge.")
    # Keep surplus required distributions available for future spending.
    surplus = np.maximum(-remaining, 0)
    bal[4] += surplus
    basis[2] += surplus
    return tax, penalty, sold, remaining > 0.005


def liquidation(bal, basis, age, state):
    """Standalone one-year liquidation estimate, with no other taxable income."""
    ordinary = bal[0] + bal[2]
    penalty = 0
    if age < 60:
        ordinary += np.maximum(bal[1] - basis[0], 0) + np.maximum(bal[3] - basis[1], 0)
        penalty = 0.10 * ordinary
    gains = np.maximum(bal[4] - basis[2], 0)
    return bal.sum(axis=0) - income_tax(ordinary, gains, 0, state) - penalty


def project(plan, calendar, balances, cost, allocations, market, strategy, fees=None):
    """Each account follows the same historical year in a path. All dollars are real."""
    holdings = market["returns_annual"]
    cpi = market["inflation_annual"].reindex(holdings.index).to_numpy()
    if not np.isfinite(cpi).all() or (cpi <= -1).any():
        raise ValueError("Missing or invalid inflation.")
    matrix = pd.DataFrame(allocations).fillna(0)
    if (
        len(matrix) != 5
        or not set(matrix).issubset(holdings.columns)
        or not np.isfinite(matrix.values).all()
        or (matrix < 0).any().any()
        or not np.allclose(matrix.sum(axis=1), 1)
    ):
        raise ValueError("Set each account allocation to 100%.")
    returns = holdings[matrix.columns].values @ matrix.values.T
    if fees is not None:
        if len(fees) != 5 or min(fees) < 0 or max(fees) >= 1:
            raise ValueError("Invalid annual fee.")
        returns = (1 + returns) * (1 - np.array(fees)) - 1
    if not np.isfinite(returns).all() or (returns < -1).any():
        raise ValueError("Invalid portfolio returns.")
    if (
        len(balances) != 5
        or len(cost) != 3
        or min(balances) < 0
        or min(cost) < 0
        or not np.isfinite([*balances, *cost]).all()
    ):
        raise ValueError("Balances and bases must be finite and nonnegative.")
    n = plan.paths
    bal = np.repeat(np.asarray(balances, float)[:, None], n, axis=1)
    basis = np.repeat(np.asarray(cost, float)[:, None], n, axis=1)
    cfg = PortfolioConfig({}, len(calendar), n, sampling="block", block_size=plan.block)
    draws = _draw_years(
        holdings.index.to_numpy(), cfg, np.random.default_rng(plan.seed)
    )
    funded = np.ones(n, bool)
    total_tax = np.zeros(n)
    retirement_tax = np.zeros(n)
    gross_income = np.zeros(n)
    rows = []
    for (age, row), draw in zip(calendar.iterrows(), draws):
        if age == plan.retire:
            at_retire = bal.sum(axis=0)
            after_tax = liquidation(bal, basis, age, plan.state)
        # Take the required distribution on opening balances, before conversions.
        divisor = rmd_divisor(age, plan.age)
        rmd = np.zeros(n)
        if divisor:
            for i in (0, 2):
                amount = bal[i] / divisor
                rmd += amount
                bal[i] -= amount
        conversion = np.zeros(n)
        if age >= plan.retire and plan.convert_from <= age <= plan.convert_until:
            for i in (2, 0):
                amount = np.minimum(bal[i], plan.conversion - conversion)
                bal[i] -= amount
                conversion += amount
            bal[3] += conversion
        deposits = row[list(ACCOUNTS)].to_numpy()
        taxable_pay = row.salary - deposits[0] - deposits[2]
        # Working expenses absorb salary left after planned deposits and wage tax.
        salary_support = min(
            row.salary - deposits.sum(), income_tax(taxable_pay, 0, 0, plan.state)
        )
        other_cash = row.other + row.benefits + rmd
        need = row.spending - other_cash - salary_support
        distributions = bal[4] * plan.yield_rate
        # Reinvested distributions add basis before proportional sales.
        basis[2] += distributions
        ordinary = (
            taxable_pay
            + row.other
            + rmd
            + conversion
            + distributions * (1 - plan.qualified)
        )
        preferred = distributions * plan.qualified
        # Contributions enter after sales to prevent same-year recycling.
        order = ORDERS[strategy] if age >= plan.retire else ORDERS["Brokerage first"]
        taxes, penalty, sold, short = settle(
            bal, basis, order, age, need, ordinary, preferred, row.benefits, plan.state
        )
        funded &= ~short
        total_tax += taxes
        if age >= plan.retire:
            retirement_tax += taxes
            gross_income += ordinary + preferred + row.benefits
        bal += deposits[:, None]
        bal[0] += row.match
        basis[0] += deposits[1]
        basis[1] += deposits[3]
        # Total returns include reinvestment. Increase basis only, never wealth.
        basis[2] += deposits[4]
        bal *= (1 + returns[draw].T) / (1 + cpi[draw])
        basis /= 1 + cpi[draw]
        wealth = bal.sum(axis=0)
        low, mid, high = np.percentile(wealth, [5, 50, 95])
        rows.append(
            {
                "Age": age,
                "p5": low,
                "p50": mid,
                "p95": high,
                "Funded": funded.mean(),
                "Tax": taxes.mean(),
                "Penalty": penalty.mean(),
                "RMD": rmd.mean(),
                "Converted": conversion.mean(),
                "Voluntary sales": sold.mean(),
                **dict(zip(ACCOUNTS, np.median(bal, axis=1))),
            }
        )
    return pd.DataFrame(rows).set_index("Age"), {
        "Order": strategy,
        "Funded": funded.mean(),
        "At retirement": np.median(at_retire),
        "After tax": np.median(after_tax),
        "Ending": np.median(wealth),
        "Total tax": total_tax.mean(),
        "Retirement tax": retirement_tax.mean(),
        "Effective rate": retirement_tax.sum() / gross_income.sum()
        if gross_income.sum() > 0
        else np.nan,
    }
