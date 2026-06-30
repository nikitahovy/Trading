# Paper-Trading Sandbox (simulation only)

A small, **honest** harness for testing short-holding-period strategies against
real market data without ever sending an order. The point of the project is to
find out — cheaply — whether fast trading actually nets out positive after
realistic frictions, or quietly bleeds through commissions and slippage.

## Hard rule

This repo never connects to a broker, never holds keys to a funded account,
never sends an order. Every "fill" is a simulated print against downloaded
bars. If you ever wire this to live execution, that is a separate, deliberate
project — not a flag flip.

## What gets modeled

1. **Signal at bar close → fill at next bar's open.** No same-bar fills, ever.
   Enforced inside `strategies.py` (raw signal at `t` shifted to target weight
   at `t+1`) and consumed by the execution layer.
2. **Slippage:** `slippage_bps + market_impact_bps` per side, charged on
   `|Δweight| × equity` at the rebalance bar's open. Defaults: 2 bps + 1 bp.
3. **Commission:** flat $ per side, default $0 but always a visible line item.
4. **Risk:** intraday equity dropping more than `daily_loss_stop_pct` (default
   2%) forces flat for the rest of that session — the strategy can't override
   that.

## Strategies (all long/flat, no shorting, no leverage)

| Name | Logic |
|---|---|
| `momentum` | Long if last `lookback_bars` net positive AND close > short EMA. |
| `meanrev`  | Long when RSI < 30, flat when RSI > 70 (Wilder's smoothing). |
| `breakout` | Long on close above prior `high_lookback` high, flat below prior `stop_lookback` low. |

Knobs live in `config.py` (`MomentumParams`, `MeanRevParams`, `BreakoutParams`).

## Install & run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_paper.py                                       # defaults: QQQ 5m, all 3 strategies, 2 windows
python run_paper.py --interval 15m --strategy momentum
python run_paper.py --interval 1d --strategy breakout --window-days 252 --n-windows 2
python run_paper.py --strategy meanrev --slippage-bps 5   # crank costs to see fragility
```

Notes on `--interval`: yfinance caps history at ~7 days for `1m`,
~60 days for `5m/15m/30m`, ~730 days for `1h`, unlimited for `1d`. The
sandbox shrinks the two-window default to fit those caps.

Outputs all land in `reports/`:

- `summary.txt` — full transcript: per-window per-strategy stats (CAGR,
  Sharpe, max DD, win rate, expectancy, costs paid, trades/day, annualized
  cost as % of equity), the first 15 trades, and a DOA flag for any strategy
  that only "works" with slippage = 0.
- `equity_<strategy>_<interval>_W<n>_costed.png`, `_zerocost.png`
- `drawdown_<...>.png`
- `trades_<...>.png` (price line with entry ▲ / exit ▼ markers)

Bar data is cached under `data/`; pass `--refresh` to redownload.

## Files

| File | Role |
|---|---|
| `config.py`     | All knobs (run, execution, risk, per-strategy params). |
| `data.py`       | yfinance loader + parquet cache + window selection. |
| `strategies.py` | momentum / meanrev / breakout, all returning shifted target weights. |
| `execution.py`  | Bar-by-bar fill simulator, slippage & commission accounting, trade ledger. |
| `risk.py`       | Per-session loss stop. |
| `report.py`     | Metrics, formatted summaries, plots. |
| `run_paper.py`  | CLI orchestrator: two windows × strategies × {costed, zero-cost}. |

## What I learned (fill this in after a run)

After running this sandbox on your chosen interval / strategy / window:

- **Did fast trading beat buy-and-hold after costs?**  yes / no — by ____%.
- **Headline:**  Strategy ended at $______ vs B&H $______ on $10,000 in.
- **Cost burden:** $______ paid in slippage + commission; that's ___% of starting
  equity *annualized*.
- **Trades per day:** ___ . Win rate ___%. Avg win $___, avg loss $___,
  expectancy per trade $___.
- **Slippage-zero counterfactual:** the same strategy would have ended at
  $______ with no frictions. The delta between that and the costed number is
  the cost of being a trader.
- **Robustness across windows:** the strategy ____ (held / fell apart) in the
  second time window.
- **Any DEAD ON ARRIVAL labels?** ____.

If the answer to the first question is "no" by a meaningful margin, that *is*
the lesson — fast trading on a liquid ETF, with retail-realistic frictions,
is hard for a reason.
