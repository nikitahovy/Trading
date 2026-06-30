"""Metrics, summary tables, and plots.

Sharpe assumes rf=0 (the cash leg is already baked into strat_ret via the
2%/yr daily accrual). That is intentional — the brief asks for the headline
Sharpe of the realized strategy return series, not an excess-return Sharpe.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest import BacktestResult
from model import LABELS, NEUTRAL, RISK_OFF, RISK_ON

TRADING_DAYS = 252


# ---------------------------------------------------------------- metrics ---
def _annualized(ret: pd.Series) -> tuple[float, float]:
    mu = ret.mean() * TRADING_DAYS
    sd = ret.std(ddof=1) * np.sqrt(TRADING_DAYS)
    return mu, sd


def _sharpe(ret: pd.Series) -> float:
    sd = ret.std(ddof=1)
    if sd == 0 or np.isnan(sd):
        return float("nan")
    return float(np.sqrt(TRADING_DAYS) * ret.mean() / sd)


def _max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return float(dd.min())


def _cagr(equity: pd.Series) -> float:
    n_days = (equity.index[-1] - equity.index[0]).days
    if n_days <= 0:
        return float("nan")
    years = n_days / 365.25
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)


def summarize_series(equity: pd.Series, daily_ret: pd.Series) -> dict[str, float]:
    _, vol = _annualized(daily_ret)
    return {
        "final_equity": float(equity.iloc[-1]),
        "cagr": _cagr(equity),
        "ann_vol": vol,
        "sharpe": _sharpe(daily_ret),
        "max_dd": _max_drawdown(equity),
    }


def summarize_result(res: BacktestResult, starting_equity: float) -> dict:
    df = res.df
    strat = summarize_series(df["equity"], df["strat_ret"])
    bh = summarize_series(df["bh_equity"], df["ret"])
    weight_changes = (df["weight"].diff().abs() > 1e-12).fillna(df["weight"].abs() > 1e-12)
    n_trades = int(weight_changes.sum())
    turnover = float(df["weight"].diff().abs().fillna(df["weight"].abs()).sum())
    # Cost is fractional per-day; convert to $ on rolling equity at each step.
    cost_dollars = float((df["cost"] * df["equity"].shift(1).fillna(starting_equity)).sum())
    regime_pct = regime_time_pct(df)
    return {
        "mode": res.mode,
        "n_components": res.n_components,
        "cost_bps": res.cost_bps,
        "strategy": strat,
        "buy_hold": bh,
        "n_trades": n_trades,
        "turnover": turnover,
        "cost_dollars": cost_dollars,
        "regime_pct": regime_pct,
        "start": df.index[0],
        "end": df.index[-1],
    }


def regime_time_pct(df: pd.DataFrame) -> dict[str, float]:
    counts = df["label"].value_counts(normalize=True)
    return {lbl: float(counts.get(lbl, 0.0)) for lbl in LABELS}


# --------------------------------------------------------------- printing ---
def format_summary(s: dict) -> str:
    L = []
    tag = f"n_components={s['n_components']}  mode={s['mode']}  cost_bps={s['cost_bps']:.1f}"
    L.append("=" * 78)
    L.append(tag)
    L.append(f"window: {s['start'].date()} -> {s['end'].date()}")
    L.append("")
    L.append(
        f"Strategy: ${s['strategy']['final_equity']:,.2f}.  "
        f"Buy & hold: ${s['buy_hold']['final_equity']:,.2f}."
    )
    L.append("")
    L.append(
        f"{'':14}{'CAGR':>10}{'AnnVol':>10}{'Sharpe':>10}{'MaxDD':>10}{'Final$':>14}"
    )
    for name, m in (("strategy", s["strategy"]), ("buy_hold", s["buy_hold"])):
        L.append(
            f"  {name:12}{m['cagr']*100:>9.2f}%{m['ann_vol']*100:>9.2f}%"
            f"{m['sharpe']:>10.2f}{m['max_dd']*100:>9.2f}%{m['final_equity']:>14,.2f}"
        )
    L.append("")
    L.append(
        f"trades: {s['n_trades']}   turnover (sum|Δw|): {s['turnover']:.2f}   "
        f"costs paid: ${s['cost_dollars']:,.2f}"
    )
    pct = s["regime_pct"]
    L.append(
        f"regime time:  RISK_ON {pct[RISK_ON]*100:5.1f}%   "
        f"NEUTRAL {pct[NEUTRAL]*100:5.1f}%   RISK_OFF {pct[RISK_OFF]*100:5.1f}%"
    )
    return "\n".join(L)


def format_first_changes(df: pd.DataFrame, n: int = 15) -> str:
    diffs = df["weight"].diff().abs() > 1e-12
    diffs.iloc[0] = df["weight"].iloc[0] != 0
    chg = df.loc[diffs, ["label", "weight"]].head(n)
    lines = [f"first {len(chg)} position changes:"]
    prev_w = 0.0
    for ts, row in chg.iterrows():
        lines.append(
            f"  {ts.date()}  label={row['label']:<8}  "
            f"weight {prev_w:.2f} -> {row['weight']:.2f}"
        )
        prev_w = row["weight"]
    return "\n".join(lines)


def regime_pct_in_year(df: pd.DataFrame, year: int) -> dict[str, float]:
    sub = df.loc[df.index.year == year]
    if sub.empty:
        return {lbl: float("nan") for lbl in LABELS}
    counts = sub["label"].value_counts(normalize=True)
    return {lbl: float(counts.get(lbl, 0.0)) for lbl in LABELS}


# ------------------------------------------------------------------ plots ---
_REGIME_COLORS = {RISK_ON: "#2ca02c", NEUTRAL: "#ff7f0e", RISK_OFF: "#d62728"}


def plot_equity(res: BacktestResult, out: Path) -> None:
    df = res.df
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(df.index, df["equity"], label="Strategy", lw=1.5)
    ax.plot(df.index, df["bh_equity"], label="Buy & Hold", lw=1.5, alpha=0.8)
    ax.set_yscale("log")
    ax.set_title(f"Equity (log) — n={res.n_components} {res.mode} cost={res.cost_bps:.1f}bps")
    ax.set_ylabel("Equity ($)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_drawdown(res: BacktestResult, out: Path) -> None:
    df = res.df
    eq_s = df["equity"]
    eq_b = df["bh_equity"]
    dd_s = eq_s / eq_s.cummax() - 1.0
    dd_b = eq_b / eq_b.cummax() - 1.0
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.fill_between(df.index, dd_s * 100, 0, alpha=0.5, label="Strategy")
    ax.plot(df.index, dd_b * 100, label="Buy & Hold", lw=1.0, color="black", alpha=0.8)
    ax.set_title(f"Drawdown (%) — n={res.n_components} {res.mode}")
    ax.set_ylabel("Drawdown (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_regimes(res: BacktestResult, prices: pd.DataFrame, out: Path) -> None:
    df = res.df
    px = prices["adj_close"].reindex(df.index)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(df.index, px, color="black", lw=1.0)
    # Shade contiguous runs of each label.
    label_arr = df["label"].to_numpy()
    dates = df.index
    i = 0
    n = len(label_arr)
    while i < n:
        j = i
        while j + 1 < n and label_arr[j + 1] == label_arr[i]:
            j += 1
        lbl = label_arr[i]
        color = _REGIME_COLORS.get(lbl, "#999999")
        # extend half a day on each side to avoid gaps
        left = dates[i]
        right = dates[j]
        ax.axvspan(left, right, color=color, alpha=0.18, lw=0)
        i = j + 1
    ax.set_yscale("log")
    ax.set_title(f"Price with detected regimes — n={res.n_components} {res.mode}")
    ax.set_ylabel("Adj Close (log)")
    legend_handles = [
        plt.Line2D([0], [0], color=_REGIME_COLORS[l], lw=8, alpha=0.4, label=l) for l in LABELS
    ]
    ax.legend(handles=legend_handles, loc="upper left")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def save_all_plots(res: BacktestResult, prices: pd.DataFrame, reports_dir: Path, tag: str) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    plot_equity(res, reports_dir / f"equity_{tag}.png")
    plot_drawdown(res, reports_dir / f"drawdown_{tag}.png")
    plot_regimes(res, prices, reports_dir / f"regime_{tag}.png")
