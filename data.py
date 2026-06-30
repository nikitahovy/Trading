"""Price data loader with a tiny parquet cache.

We use auto_adjust=False and explicitly pull `Adj Close` so adjustment
semantics don't shift under us when yfinance changes its default.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf


def _cache_path(ticker: str, cache_dir: str) -> Path:
    return Path(cache_dir) / f"{ticker.upper()}.parquet"


def _cache_is_fresh(path: Path, max_age_days: int) -> bool:
    if not path.exists():
        return False
    try:
        df = pd.read_parquet(path)
    except Exception:
        return False
    if df.empty:
        return False
    last = pd.Timestamp(df.index.max()).normalize()
    today = pd.Timestamp(datetime.utcnow().date())
    # Account for weekends/holidays — anything within max_age_days is "fresh enough".
    return (today - last) <= timedelta(days=max_age_days)


def load_prices(
    ticker: str,
    start: str,
    end: str | None,
    cache_dir: str,
    cache_max_age_days: int,
    refresh: bool = False,
) -> pd.DataFrame:
    """Return a DataFrame indexed by date with columns ['open','high','low','close','adj_close','volume']."""
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    path = _cache_path(ticker, cache_dir)

    if not refresh and _cache_is_fresh(path, cache_max_age_days):
        df = pd.read_parquet(path)
    else:
        raw = yf.download(
            ticker,
            start=start,
            end=end,
            auto_adjust=False,
            progress=False,
            actions=False,
        )
        if raw is None or raw.empty:
            raise RuntimeError(f"yfinance returned no data for {ticker}")
        # Newer yfinance returns a column MultiIndex even for a single ticker.
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        rename = {
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
        }
        df = raw.rename(columns=rename)
        missing = [c for c in rename.values() if c not in df.columns]
        if missing:
            raise RuntimeError(f"yfinance payload missing columns: {missing}")
        df = df[list(rename.values())]
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "date"
        df.to_parquet(path)

    # Restrict to requested window and validate.
    df = df.loc[df.index >= pd.Timestamp(start)]
    if end is not None:
        df = df.loc[df.index <= pd.Timestamp(end)]
    df = df.sort_index()
    if df.index.has_duplicates:
        df = df[~df.index.duplicated(keep="last")]
    if df["adj_close"].isna().any():
        df = df.dropna(subset=["adj_close"])
    if not df.index.is_monotonic_increasing:
        raise RuntimeError("price index is not monotonic after cleaning")
    if df.empty:
        raise RuntimeError(f"no usable rows for {ticker} after filtering")
    return df
