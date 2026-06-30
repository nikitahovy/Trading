# HMM Regime-Detection Backtest (paper / simulation only)

Honest, cost-aware walk-forward simulation of a Gaussian-HMM regime strategy
on a single index ETF (default `QQQ`). Implements every guard-rail in
`hmm_regime_backtest_brief.md`:

- **Expanding window**, monthly refit. No daily re-fits (too noisy).
- **No lookahead**: features for day `t` use rolling windows on data ≤ `t`;
  the position for day `t` is decided from features strictly before `t` and
  applied to day `t`'s return.
- **State labeling** (`RISK_ON` / `NEUTRAL` / `RISK_OFF`) comes from each
  refit's training slice — never from the future.
- **3 bps** per |Δweight|, applied every time the target weight changes.
- **Cash leg** earns a 2 %/yr daily yield on the unallocated fraction.
- **In-sample (full-fit, lookahead permitted)** is reported alongside the
  walk-forward (OOS) numbers so the overfitting gap is visible.

## Install & run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_backtest.py                       # defaults: QQQ, n=3 and n=4
python run_backtest.py --ticker SPY --refresh
python run_backtest.py --n-components 3      # just n=3
```

Outputs land in `reports/`:

- `summary.txt` — printed transcript (final equity, CAGR, Sharpe, max DD,
  cost drag, regime-time %, first 15 position changes, crash sanity).
- `equity_n{k}_oos.png`, `drawdown_n{k}_oos.png`, `regime_n{k}_oos.png` and
  the `_is` variants.

Data is cached in `data/` as parquet; pass `--refresh` to force a re-download.

## Files

| File              | Role                                                         |
|-------------------|--------------------------------------------------------------|
| `config.py`       | Single dataclass with every knob.                            |
| `data.py`         | yfinance loader + parquet cache; explicit adjusted close.    |
| `features.py`     | log return, 20d realized vol, 10d momentum (all causal).     |
| `model.py`        | GaussianHMM wrapper + training-only scaling + label mapping. |
| `backtest.py`     | Walk-forward + full-fit IS engines, cost model, equity curve.|
| `report.py`       | Metrics, formatted summaries, plots.                         |
| `run_backtest.py` | CLI orchestrator.                                            |

## Reading the result honestly

The brief is explicit: a result that **crushes** buy-and-hold is almost always
a bug. Use these red flags before celebrating:

1. **OOS Sharpe ≪ IS Sharpe** → the model is fitting noise. The script prints
   a loud warning when OOS Sharpe < 50 % of IS Sharpe.
2. **0 % time in `RISK_OFF` during 2008 or 2022** → the regime detector isn't
   actually finding bad regimes. Loud warning printed if observed.
3. **Cost drag is trivial** → either turnover is suspiciously low or costs are
   miscalibrated. The script prints the no-cost vs costed equity gap.

## Headline

After running, copy the line that looks like:

> `Strategy: $X. Buy & hold: $Y.`

from the OOS-with-costs block — that's the answer the brief asks for.
