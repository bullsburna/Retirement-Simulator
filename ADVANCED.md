# Advanced mode

Turn on **Advanced mode** in the sidebar. Run the defaults first, then change one input and rerun with the same seed. All amounts use constant 2026 US dollars. The end age is exclusive. Simple mode retains its original cash flows and backtest.

## 9 · Investments

Search for up to ten symbols. Editing the symbol list resets the weights, so choose symbols first. Weights start at 70/30 for the first two selections and zero for others. Each account row is normalized to 100% and rebalanced annually. Keep a mix for empty accounts that could receive transfers. Only symbols with positive weight somewhere enter the sample.

The catalog combines two [long-run proxies](METHODOLOGY.md) with 18 ETFs and ten mutual funds. The annual nominal total returns in data/fund_history.csv come from the calendar-year tables at [Total Real Returns](https://totalrealreturns.com/n/VTI). Replace VTI in the URL with each column symbol to audit the source. Use the nominal dividend-reinvested series through 2025, omit the first potentially partial year, divide published percentages by 100 and leave unavailable cells blank. The snapshot is independent of the workbook refresh. Check usage rights before redistributing market data.

* For another ticker, the optional lookup requests adjusted monthly prices from Yahoo Finance via yfinance. It takes December-to-December changes for completed years with twelve months of observations. Provider availability and adjustments can vary.
* Alternatively upload a CSV under 100 KB with a header like `year,MYFUND` and rows like `2020,0.08`. Use unique integer years, uppercase symbols and decimal nominal total returns. Uploaded data is processed on the server in the current session. Do not include personal identifiers.
* Only overlapping complete years with CPI are sampled. A shorter history can change results for every account. Inspect the dates, annual geometric return, sample standard deviation, worst return and Pearson correlations. Fewer than 20 years triggers a warning. A constant series has undefined correlation.
* The six expense examples are reference values from [Vanguard](https://investor.vanguard.com/investment-products/list/etfs) and [Fidelity](https://www.fidelity.com/mutual-funds/investing-ideas/index-funds). Check current prospectuses. Fund returns reflect fund expenses. Extra fee applies multiplicatively to gross returns for separate account costs.

## 10 · Cash flows

Enter balances, employee savings as percentages of gross pay and opening basis. Review the annual schedule before simulating. Traditional contributions take priority within each shared limit. The match applies across both workplace accounts and enters the traditional 401(k). Excluded savings are left outside the plan.

The 2026 assumptions include a $24,500 employee deferral limit, $8,000 catch-up from 50 ($11,250 at 60–63), $72,000 annual additions before catch-up and $360,000 compensation cap for matching. Prior simulated pay above $150,000 routes catch-up dollars to Roth. First-year prior pay is unknown and assumed zero. IRA room is $7,500 plus $1,100 from 50. Only deductible traditional deposits are modeled. Workplace coverage is inferred from contributions. Linear phaseouts use salary plus other taxable income less traditional deferrals as a simplified income proxy. Investment income, special rounding rules and nondeductible contributions are omitted.

Salary left after deposits pays wage income tax first. Remaining pay is assumed spent. Extra income, benefits and required distributions can cover costs and taxes. Excess goes to brokerage. Spending, taxes and withdrawals occur before new savings and growth. Each path draws the same historical year for all assets and inflation, in consecutive blocks without spanning gaps. Block size one draws independent years. Balances grow by gross nominal return divided by gross inflation. Basis also deflates.

## 11 · Taxes and withdrawals

Single filer, fixed real thresholds, $16,100 standard deduction, progressive ordinary brackets and stacked preferential rates. The optional flat state rate uses federal taxable income. Social Security uses an approximate taxable portion based on combined income. Excludes payroll tax, credits, senior deductions, itemization, net investment income tax and state-specific rules. This is a planning illustration, unsuitable for tax filing.

* Opening traditional balances generate required minimum distributions using Uniform Lifetime factors from 75 for birth years 1960 onward and 73 for earlier entrants. Birth year is 2026 minus current age. No delayed first payment or working exception. Annual retirement conversions from age 60 follow distributions, moving traditional IRA then traditional 401(k) assets to Roth IRA.
* Brokerage yield is an assumed reinvested distribution already included in total returns. Increase basis before sales. Split distributions by qualified share and treat proportional positive gains as long term. Ignore loss credits, tax lots and rebalancing taxes.
* Before 60, traditional withdrawals and taxable Roth earnings incur ordinary tax plus 10%. Roth IRA principal comes out first, workplace Roth basis proportionally. Assume qualified Roth access from 60. No exceptions or five-year tests.
* Working years use brokerage first. Retirement compares brokerage first, traditional first and Roth first on identical draws. Sales cover incremental taxes to half a cent or asset exhaustion. Any missed payment permanently marks a path unfunded, including pre-retirement costs. Tax totals include assessed penalties even on depleted paths.
* At retirement is the median opening portfolio. After tax estimates a separate immediate full sale with no other income. Effective rate divides summed retirement taxes and penalties by summed gross modeled retirement income including conversions, distributions, realized gains and full benefits. A zero denominator leaves it blank. Ending balances are before liquidation. Annual account medians need not sum to portfolio medians. CSV rates are fractions.

## 12 · Life events

Add a promotion of 10 for a permanent 10% raise, or a saving change of 2 for two additional percentage points into the traditional 401(k) during the specified years. A career break pauses salary and deposits while underlying pay growth continues. Enter living costs during a break as one-time costs. A home purchase is a cash outflow only. Use other taxable income for part-time retirement work and a signed spending change for temporary retirement expenses. Enter annual Social Security directly at the chosen claiming age. Benefit amounts do not adjust automatically with claim age.

## References and checks

[IRS contribution limits](https://www.irs.gov/newsroom/401k-limit-increases-to-24500-for-2026-ira-limit-increases-to-7500) · [Catch-up rules](https://www.irs.gov/retirement-plans/retirement-topics-catch-up-contributions) · [Federal brackets](https://www.irs.gov/pub/irs-drop/rp-25-32.pdf) · [Social Security](https://www.irs.gov/publications/p915) · [Distributions and Table III](https://www.irs.gov/publications/p590b) · [Early withdrawals](https://www.irs.gov/taxtopics/tc557)

Run `python -m unittest discover -s tests -v`. Tests cover tax boundaries, withdrawal gross-up, depletion, savings limits, events, sample alignment, mocked provider results and dashboard transitions. Historical resampling cannot generate unobserved market regimes or guarantee future funding.
