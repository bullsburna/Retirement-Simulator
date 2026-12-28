"""Federal single-filer approximation in constant 2026 dollars. See ADVANCED.md."""

import numpy as np

# IRS Rev. Proc. 2025-32, 2026 ordinary and preferential thresholds.
THRESHOLDS = np.array([0, 12400, 50400, 105700, 201775, 256225, 640600])
RATES = np.array([0.10, 0.12, 0.22, 0.24, 0.32, 0.35, 0.37])
BASE = np.r_[0, np.cumsum(np.diff(THRESHOLDS) * RATES[:-1])]
# IRS Publication 590-B, Appendix B, Table III, ages 73 to 110.
DIVISORS = (
    26.5,
    25.5,
    24.6,
    23.7,
    22.9,
    22,
    21.1,
    20.2,
    19.4,
    18.5,
    17.7,
    16.8,
    16,
    15.2,
    14.4,
    13.7,
    12.9,
    12.2,
    11.5,
    10.8,
    10.1,
    9.5,
    8.9,
    8.4,
    7.8,
    7.3,
    6.8,
    6.4,
    6,
    5.6,
    5.2,
    4.9,
    4.6,
    4.3,
    4.1,
    3.9,
    3.7,
    3.5,
)


def ordinary_tax(taxable):
    value = np.maximum(taxable, 0)
    i = np.searchsorted(THRESHOLDS, value, side="right") - 1
    return BASE[i] + (value - THRESHOLDS[i]) * RATES[i]


def income_tax(ordinary, preferred, benefits, state):
    """Stack qualified dividends and long-term gains above taxable ordinary income."""
    provisional = ordinary + preferred + benefits / 2
    taxable_ss = np.minimum(
        0.85 * benefits,
        np.minimum(0.5 * benefits, 0.5 * np.clip(provisional - 25000, 0, 9000))
        + 0.85 * np.maximum(provisional - 34000, 0),
    )
    net = ordinary + taxable_ss - 16100
    ordinary_base = np.maximum(net, 0)
    combined = np.maximum(net + preferred, 0)
    gains_tax = 0.15 * np.maximum(
        combined - np.maximum(ordinary_base, 49450), 0
    ) + 0.05 * np.maximum(combined - np.maximum(ordinary_base, 545500), 0)
    return ordinary_tax(ordinary_base) + gains_tax + state * combined


def rmd_divisor(age, current_age):
    first = 75 if 2026 - current_age >= 1960 else 73
    return DIVISORS[age - 73] if age >= first else None
