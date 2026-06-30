"""Metrics, formatted summaries, and plots for the paper-trading sandbox."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import TRADING_DAYS_PER_YEAR, bars_per_year
from execution import SimResult, Trade


# ----------------------------------------------------------------- metrics
def _max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    return float((equity / peak - 1.0).min())


def _bar_returns(equity: pd.Series, starting_equity: float) -> pd.Series:
    eq = equity.copy()
    return (eq / eq.shift(1).fillna(starting_equity)) - 1.0


def _sharpe(returns: pd.Series, ann_factor: float) -> float:
    sd = returns.std(ddof=1)
    if sd == 0 or np.isnan(sd):
        return float("nan")
    return float(np.sqrt(ann_factor) * returns.mean() / sd)


def _cagr(equity: pd.Series, starting_equity: float) -> float:
    if equity.empty:
        return float("nan")
    span = equity.index[-1] - equity.index[0]
    days = span.total_seconds() / 86400.0
    if days <= 0:
        return float("nan")
    years = days / 365.25
    return float((equity.iloc[-1] / starting_equity) ** (1.0 / years) - 1.0)


def summarize(
    res: SimResult,
    starting_equity: float,
    interval: str,
    strategy_name: str,
    label: str,
) -> dict:
    eq = res.df["equity"]
    bh = res.bh_equity
    bar_rets = _bar_returns(eq, starting_equity)
    ann = bars_per_year(interval)

    trades = res.trades
    wins = [t for t in trades if t.pnl_dollars > 0]
    losses = [t for t in trades if t.pnl_dollars <= 0]
    win_rate = len(wins) / len(trades) if trades else float("nan")
    avg_win = float(np.mean([t.pnl_dollars for t in wins])) if wins else 0.0
    avg_loss = float(np.mean([t.pnl_dollars for t in losses])) if losses else 0.0
    expectancy = float(np.mean([t.pnl_dollars for t in trades])) if trades else 0.0
    total_cost = float(res.df["cost_dollars"].sum())

    # Annualization helpers for "scary" metrics.
    span_days = (eq.index[-1] - eq.index[0]).total_seconds() / 86400.0
    trading_days_in_window = max(span_days * (252.0 / 365.25), 1.0)
    trades_per_day = len(trades) / trading_days_in_window
    final_equity = float(eq.iloc[-1])
    ann_cost_pct = (total_cost / starting_equity) * (TRADING_DAYS_PER_YEAR / trading_days_in_window) * 100

    bh_bar_rets = _bar_returns(bh, starting_equity)

    summary = {
        "label": label,
        "strategy": strategy_name,
        "interval": interval,
        "window_start": eq.index[0],
        "window_end": eq.index[-1],
        "bars": len(eq),
        "starting_equity": starting_equity,
        "final_equity": final_equity,
        "total_return_pct": (final_equity / starting_equity - 1.0) * 100,
        "cagr": _cagr(eq, starting_equity),
        "sharpe": _sharpe(bar_rets.iloc[1:], ann),
        "max_dd": _max_drawdown(eq),
        "bh_final_equity": float(bh.iloc[-1]),
        "bh_total_return_pct": (float(bh.iloc[-1]) / starting_equity - 1.0) * 100,
        "bh_cagr": _cagr(bh, starting_equity),
        "bh_sharpe": _sharpe(bh_bar_rets.iloc[1:], ann),
        "bh_max_dd": _max_drawdown(bh),
        "n_trades": len(trades),
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "expectancy": expectancy,
        "total_cost_dollars": total_cost,
        "trades_per_day": trades_per_day,
        "ann_cost_pct_of_equity": ann_cost_pct,
        "stop_days": int(res.df["stop_hit"].groupby(res.df.index.normalize()).any().sum()),
    }
    return summary


# ---------------------------------------------------------------- formatting
def format_summary(s: dict) -> str:
    L = []
    head = (
        f"{s['strategy']}  {s['interval']}  {s['label']}  "
        f"{s['window_start']} -> {s['window_end']}  ({s['bars']} bars)"
    )
    L.append("=" * len(head))
    L.append(head)
    L.append("")
    L.append(
        f"Strategy: ${s['final_equity']:,.2f}  ({s['total_return_pct']:+.2f}%).  "
        f"Buy & hold: ${s['bh_final_equity']:,.2f}  ({s['bh_total_return_pct']:+.2f}%)."
    )
    L.append("")
    L.append(f"{'':12}{'CAGR':>10}{'Sharpe':>10}{'MaxDD':>10}{'Final$':>14}")
    L.append(
        f"  {'strategy':10}{s['cagr']*100:>9.2f}%{s['sharpe']:>10.2f}"
        f"{s['max_dd']*100:>9.2f}%{s['final_equity']:>14,.2f}"
    )
    L.append(
        f"  {'buy_hold':10}{s['bh_cagr']*100:>9.2f}%{s['bh_sharpe']:>10.2f}"
        f"{s['bh_max_dd']*100:>9.2f}%{s['bh_final_equity']:>14,.2f}"
    )
    L.append("")
    L.append(
        f"trades: {s['n_trades']}   win rate: {s['win_rate']*100:5.1f}%   "
        f"avg win: ${s['avg_win']:,.2f}   avg loss: ${s['avg_loss']:,.2f}   "
        f"expectancy: ${s['expectancy']:,.2f}"
    )
    L.append(
        f"costs paid: ${s['total_cost_dollars']:,.2f}   "
        f"trades/day: {s['trades_per_day']:.2f}   "
        f"annualized cost as % of equity: {s['ann_cost_pct_of_equity']:.2f}%"
    )
    if s["stop_days"]:
        L.append(f"daily stop-loss fired on {s['stop_days']} day(s)")
    return "\n".join(L)


def format_first_trades(trades: list[Trade], n: int = 15) -> str:
    L = [f"first {min(n, len(trades))} trades:"]
    L.append(
        f"  {'#':>3}  {'entry':<20} {'exit':<20} "
        f"{'entry$':>10} {'exit$':>10} {'bars':>5} {'pnl$':>10} {'cost$':>8} sig"
    )
    for i, t in enumerate(trades[:n], start=1):
        L.append(
            f"  {i:>3}  {str(t.entry_time):<20} {str(t.exit_time):<20} "
            f"{t.entry_price:>10.2f} {t.exit_price:>10.2f} {t.bars_held:>5d} "
            f"{t.pnl_dollars:>10.2f} {t.cost_dollars:>8.2f} {t.entry_signal:.2f}"
        )
    return "\n".join(L)


def label_dead_on_arrival(s_with_costs: dict, s_no_costs: dict) -> str:
    """If strategy is only profitable when slippage is zero, label it loudly."""
    profit_with = s_with_costs["final_equity"] - s_with_costs["starting_equity"]
    profit_no = s_no_costs["final_equity"] - s_no_costs["starting_equity"]
    if profit_no > 0 and profit_with <= 0:
        return (
            ">>> DEAD ON ARRIVAL: strategy is profitable at zero slippage "
            f"(${profit_no:+,.2f}) but loses money with realistic costs "
            f"(${profit_with:+,.2f}). The edge does not exist net of frictions."
        )
    return ""


# -------------------------------------------------------------------- plots
def plot_equity(res: SimResult, starting_equity: float, out: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(res.df.index, res.df["equity"], label="Strategy", lw=1.5)
    ax.plot(res.bh_equity.index, res.bh_equity, label="Buy & Hold", lw=1.2, alpha=0.85)
    ax.axhline(starting_equity, color="grey", linestyle=":", lw=0.8, alpha=0.7)
    ax.set_title(title)
    ax.set_ylabel("Equity ($)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_drawdown(res: SimResult, out: Path, title: str) -> None:
    eq = res.df["equity"]
    dd = eq / eq.cummax() - 1.0
    bh = res.bh_equity
    bh_dd = bh / bh.cummax() - 1.0
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.fill_between(eq.index, dd * 100, 0, alpha=0.5, label="Strategy")
    ax.plot(bh.index, bh_dd * 100, color="black", lw=1.0, alpha=0.7, label="Buy & Hold")
    ax.set_title(title)
    ax.set_ylabel("Drawdown (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_trades(res: SimResult, out: Path, title: str) -> None:
    df = res.df
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(df.index, df["close"], color="black", lw=0.8, label="Close")
    for t in res.trades:
        ax.scatter(t.entry_time, t.entry_price, marker="^", color="green", s=40, zorder=3)
        ax.scatter(t.exit_time, t.exit_price, marker="v", color="red", s=40, zorder=3)
    ax.set_title(title + f"  ({len(res.trades)} trades)")
    ax.set_ylabel("Price")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def save_all_plots(res: SimResult, starting_equity: float, reports_dir: Path, tag: str, title_prefix: str) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    plot_equity(res, starting_equity, reports_dir / f"equity_{tag}.png", title_prefix + " — equity")
    plot_drawdown(res, reports_dir / f"drawdown_{tag}.png", title_prefix + " — drawdown")
    plot_trades(res, reports_dir / f"trades_{tag}.png", title_prefix + " — trades")
