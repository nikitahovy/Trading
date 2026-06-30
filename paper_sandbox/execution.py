"""Execution simulator with realistic fills.

Rules baked in (these ARE the point of the sandbox):

  1. Signal at bar t-1 close → fill at bar t open. The strategy module
     already shifted the raw signal by one bar; this layer trusts that
     contract.
  2. Slippage: |Δweight| * (slippage_bps + impact_bps) / 1e4, charged at the
     rebalance bar's open against current equity. Per-side cost — both
     entries and exits get charged.
  3. Commission: flat $ per side, charged when |Δweight| > 0.
  4. Per-bar return: w_t * (open_{t+1}/open_t - 1) — i.e. you hold the
     weight set at bar t's open through to the next rebalance opportunity.
     For the final bar we mark to close.
  5. Risk: a per-session loss stop can override the strategy and force flat
     for the rest of that day.

Output is a per-bar DataFrame with the audit trail plus a trade ledger
extracted from weight changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from config import ExecutionConfig, RiskConfig, RunConfig
from risk import DailyStopState, apply_risk_overrides


@dataclass
class Trade:
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp
    exit_price: float
    weight: float            # the held weight (long/flat only -> typically 1.0)
    pnl_dollars: float       # net after costs
    pnl_pct: float           # net after costs, on the trade's notional
    cost_dollars: float      # slippage + commission across entry + exit
    bars_held: int
    entry_signal: float      # the raw signal value at the bar that triggered entry


@dataclass
class SimResult:
    df: pd.DataFrame       # per-bar audit
    trades: list[Trade]
    bh_equity: pd.Series   # buy-and-hold benchmark over the same window
    cfg_execution: ExecutionConfig
    cfg_risk: RiskConfig


# --------------------------------------------------------------------- engine
def simulate(
    bars: pd.DataFrame,
    target_weight: pd.Series,
    raw_signal: pd.Series,
    run_cfg: RunConfig,
    execution: ExecutionConfig | None = None,
    risk: RiskConfig | None = None,
) -> SimResult:
    execution = execution if execution is not None else run_cfg.execution
    risk = risk if risk is not None else run_cfg.risk

    bars = bars.copy()
    target_weight = target_weight.reindex(bars.index).fillna(0.0)
    raw_signal = raw_signal.reindex(bars.index).fillna(0.0)

    opens = bars["open"].to_numpy(dtype=float)
    closes = bars["close"].to_numpy(dtype=float)
    tgt = target_weight.to_numpy(dtype=float)
    n = len(bars)

    # Per-bar arithmetic return open->next-open (for the held weight) is the
    # cleanest "I was filled at open" accounting. The final bar marks to close.
    next_open = np.empty(n, dtype=float)
    next_open[:-1] = opens[1:]
    next_open[-1] = closes[-1]
    bar_ret = np.where(opens > 0, next_open / opens - 1.0, 0.0)

    cost_per_side = execution.total_cost_bps_per_side / 1e4
    commission = execution.commission_per_trade

    equity = np.empty(n, dtype=float)
    weight = np.empty(n, dtype=float)
    cost_frac = np.zeros(n, dtype=float)
    cost_dollars = np.zeros(n, dtype=float)
    stop_hit = np.zeros(n, dtype=bool)

    state = DailyStopState()
    prev_w = 0.0
    eq = float(run_cfg.starting_equity)

    for i in range(n):
        ts = bars.index[i]
        state.update_session(ts, eq)
        # We must check the stop using equity AT the open of this bar, before
        # we rebalance. If it's tripped, override target to flat.
        state.check(eq, risk.daily_loss_stop_pct)
        w = apply_risk_overrides(tgt[i], state, risk)

        dw = w - prev_w
        if abs(dw) > 1e-12:
            slip = cost_per_side * abs(dw)
            slip_dollars = slip * eq
            comm = commission  # one side
            eq -= (slip_dollars + comm)
            cost_frac[i] = slip
            cost_dollars[i] = slip_dollars + comm

        # Hold weight w through bar i.
        eq *= (1.0 + w * bar_ret[i])

        equity[i] = eq
        weight[i] = w
        stop_hit[i] = state.tripped
        prev_w = w

    # Buy-and-hold benchmark: in at first open, out at last close, no costs.
    bh = run_cfg.starting_equity * (opens / opens[0])
    bh[-1] = run_cfg.starting_equity * (closes[-1] / opens[0])
    bh_series = pd.Series(bh, index=bars.index, name="bh_equity")

    audit = pd.DataFrame(
        {
            "open": opens,
            "close": closes,
            "bar_ret": bar_ret,
            "target_weight": tgt,
            "weight": weight,
            "cost_frac": cost_frac,
            "cost_dollars": cost_dollars,
            "stop_hit": stop_hit,
            "equity": equity,
            "raw_signal": raw_signal.to_numpy(),
        },
        index=bars.index,
    )

    trades = _extract_trades(audit, commission_per_side=commission)
    return SimResult(df=audit, trades=trades, bh_equity=bh_series, cfg_execution=execution, cfg_risk=risk)


# ---------------------------------------------------------- trade extraction
def _extract_trades(df: pd.DataFrame, commission_per_side: float) -> list[Trade]:
    """Convert the bar-by-bar weight series into discrete long/flat trades.

    Long-only: a trade starts on the bar whose `weight` flips above 0 and
    ends on the bar whose weight drops back to 0 (or at the last bar if
    still open).
    """
    w = df["weight"].to_numpy()
    opens = df["open"].to_numpy()
    n = len(df)
    trades: list[Trade] = []

    in_trade = False
    entry_idx = -1
    cost_accum = 0.0

    for i in range(n):
        prev = w[i - 1] if i > 0 else 0.0
        # Entry: weight just turned positive.
        if not in_trade and w[i] > 1e-12 and prev <= 1e-12:
            in_trade = True
            entry_idx = i
            cost_accum = float(df["cost_dollars"].iloc[i])
        elif in_trade:
            cost_accum += float(df["cost_dollars"].iloc[i])
            # Exit: weight dropped to (effectively) zero.
            if w[i] <= 1e-12:
                _close_trade(df, entry_idx, i, cost_accum, trades)
                in_trade = False

    if in_trade:
        _close_trade(df, entry_idx, n - 1, cost_accum, trades, mark_to_close=True)

    return trades


def _close_trade(
    df: pd.DataFrame,
    entry_idx: int,
    exit_idx: int,
    cost_dollars: float,
    sink: list[Trade],
    mark_to_close: bool = False,
) -> None:
    entry_price = float(df["open"].iloc[entry_idx])
    if mark_to_close or exit_idx == len(df) - 1:
        exit_price = float(df["close"].iloc[exit_idx])
    else:
        exit_price = float(df["open"].iloc[exit_idx])
    weight = float(df["weight"].iloc[entry_idx])

    eq_at_entry = float(df["equity"].iloc[entry_idx - 1]) if entry_idx > 0 else float(df["equity"].iloc[entry_idx])
    eq_at_exit = float(df["equity"].iloc[exit_idx])
    pnl_dollars = eq_at_exit - eq_at_entry
    notional = weight * eq_at_entry
    pnl_pct = pnl_dollars / notional if notional > 0 else 0.0

    sink.append(
        Trade(
            entry_time=df.index[entry_idx],
            entry_price=entry_price,
            exit_time=df.index[exit_idx],
            exit_price=exit_price,
            weight=weight,
            pnl_dollars=pnl_dollars,
            pnl_pct=pnl_pct,
            cost_dollars=cost_dollars,
            bars_held=exit_idx - entry_idx,
            entry_signal=float(df["raw_signal"].iloc[entry_idx - 1]) if entry_idx > 0 else float(df["raw_signal"].iloc[entry_idx]),
        )
    )
