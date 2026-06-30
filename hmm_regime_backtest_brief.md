# Build Brief: HMM Regime-Detection Backtest (Paper / Simulation Only)

Paste this whole file into Claude Code as the project brief.

## Goal
Build a **historical simulation** of a Hidden Markov Model (HMM) market-regime
strategy on a single index ETF. No live trading, no broker connection. The point
is to answer one honest question: *if I had run this strategy over the last ~18
years, starting with $10,000, how much would I have ended with — versus just
buying and holding?*

Optimize for **honesty over impressive numbers.** A realistic, cost-aware result
that modestly beats or matches buy-and-hold on risk-adjusted terms is a SUCCESS.
A result that crushes buy-and-hold is almost always a bug — hunt for it.

## Stack
- Python 3.11+
- `yfinance` (data), `hmmlearn` (Gaussian HMM), `numpy`, `pandas`, `matplotlib`
- Single repo, runnable with `python run_backtest.py`. Print a summary table and
  save plots to `/reports`.

## Asset & data
- Ticker: `QQQ` (make it a config variable so I can swap to `SPY` later).
- Daily OHLCV, max available history (roughly 2007–present, so it includes 2008,
  2018, 2020, and 2022 drawdowns).
- Use **adjusted** close.

## Features (computed from PAST data only)
1. Daily log return.
2. Rolling 20-day realized volatility (annualized).
3. Rolling 10-day return (momentum).
Standardize features using only the training window (see walk-forward rules).

## Model
- `GaussianHMM` with `n_components = 3` (make it configurable; also try 4).
- Covariance type: `full`.
- Fit on returns + vol + momentum features.
- After fitting, label states by their **in-sample mean return**: highest-mean
  state = "risk-on", lowest = "risk-off", middle = "neutral". Do this mapping
  using TRAINING data only — never future data.

## Walk-forward backtest — THESE RULES ARE THE WHOLE POINT
This is where viral versions cheat. Enforce all of it:
1. **Expanding window.** Train on data from start up to month M. Then trade
   month M+1 using that frozen model. Re-fit at the start of each new month.
2. **No lookahead.** The regime label used to decide today's position must be
   computed only from data available as of *yesterday's close*. Decide position
   at close, apply it to the NEXT day's return.
3. **No peeking in state-mapping.** The risk-on/off labeling must come from the
   training slice only, re-derived at each refit.
4. Warm-up: require at least 3 years of data before the first trade.

## Trading logic (start simple)
- Risk-on regime → 100% long QQQ.
- Neutral regime → 50% long (configurable; also test 0%).
- Risk-off regime → 0% (cash, earning a simple ~2%/yr cash yield — configurable).
- Long/flat only for v1. We can add shorting later.

## Costs (do not skip)
- Transaction cost: 3 basis points (0.03%) per change in position, on the traded
  notional. Make it configurable.
- Apply costs every time the target weight changes.

## Outputs / report
Print and save:
1. **Final equity** starting from $10,000, strategy vs. buy-and-hold. State it
   plainly: "Strategy: $X. Buy & hold: $Y."
2. CAGR, annualized volatility, Sharpe, max drawdown — for both.
3. Number of trades, total turnover, total dollars paid in costs.
4. % of time spent in each regime.
5. Plots saved to `/reports`: equity curve (strategy vs B&H, log scale),
   drawdown chart, and a price chart color-shaded by detected regime.

## Verification checklist (run before trusting any number)
- Print the first 15 position changes with their dates and the regime that
  triggered them; confirm by eye they follow the rules.
- Confirm no row uses data from its own day or later to set its position.
- Report **in-sample vs out-of-sample** performance separately. If out-of-sample
  is wildly worse, say so loudly — that's overfitting.
- Run once with costs = 0 and once with costs on; show how much costs eat.
- Sanity check: does the strategy actually go to cash during 2008 and 2022? If
  it's fully invested through a crash, the regime detection isn't working.

## Deliverables
- `run_backtest.py` (orchestration)
- `data.py`, `features.py`, `model.py`, `backtest.py`, `report.py`
- A short `README.md` with how to run it and a plain-English summary of results.
- The final printed summary must answer: starting at $10k, ending value strategy
  vs buy-and-hold, and whether the edge survives costs and out-of-sample testing.
