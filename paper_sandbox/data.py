"""Bar-data loader with on-disk parquet cache, intraday-aware.

yfinance intraday windows are capped (1m: 7d, 5m/15m/30m: ~60d, 1h: ~730d).
We honor those caps and cache each (ticker, interval, start, end) window so
re-runs are instant.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

from config import MAX_DAYS_PER_INTERVAL


def _cache_path(ticker: str, interval: str, start: pd.Timestamp, end: pd.Timestamp, cache_dir: str) -> Path:
    key = f"{ticker.upper()}_{interval}_{start.strftime('%Y%m%d')}_{end.strftime('%Y%m%d')}.parquet"
    return Path(cache_dir) / key


def _normalize_columns(raw: pd.DataFrame) -> pd.DataFrame:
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
    keep = [c for c in ["open", "high", "low", "close", "adj_close", "volume"] if c in df.columns]
    return df[keep]


def load_bars(
    ticker: str,
    interval: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    cache_dir: str,
    refresh: bool = False,
) -> pd.DataFrame:
    """Return OHLCV bars indexed by tz-naive timestamps. Trims to regular session for intraday."""
    if interval not in MAX_DAYS_PER_INTERVAL:
        raise ValueError(f"unsupported interval {interval}")
    span_days = (end - start).days + 1
    cap = MAX_DAYS_PER_INTERVAL[interval]
    if span_days > cap:
        raise ValueError(
            f"requested {span_days}d of {interval} data exceeds yfinance cap of {cap}d"
        )

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    path = _cache_path(ticker, interval, start, end, cache_dir)

    if not refresh and path.exists():
        df = pd.read_parquet(path)
    else:
        raw = yf.download(
            ticker,
            start=start.strftime("%Y-%m-%d"),
            end=(end + timedelta(days=1)).strftime("%Y-%m-%d"),
            interval=interval,
            auto_adjust=False,
            progress=False,
            prepost=False,
            actions=False,
        )
        if raw is None or raw.empty:
            raise RuntimeError(
                f"yfinance returned no data for {ticker} {interval} "
                f"{start.date()}->{end.date()}"
            )
        df = _normalize_columns(raw)
        df.index = pd.to_datetime(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_convert("America/New_York").tz_localize(None)
        df.index.name = "timestamp"
        df = df.sort_index()
        df = df[~df.index.duplicated(keep="last")]
        df = df.dropna(subset=["open", "high", "low", "close"])
        df.to_parquet(path)

    # Regular session for intraday (09:30-16:00 ET); daily is unaffected.
    if interval != "1d":
        ts = df.index.time
        from datetime import time
        mask = (ts >= time(9, 30)) & (ts < time(16, 0))
        df = df.loc[mask]
    df = df.loc[(df.index >= start) & (df.index <= end + timedelta(days=1))]
    if df.empty:
        raise RuntimeError(f"no bars after cleaning for {ticker} {interval}")
    return df


def make_windows(interval: str, n_windows: int, window_trading_days: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Build N non-overlapping recent windows that fit inside yfinance limits.

    Windows are anchored at "yesterday" and walk backward.
    """
    cap = MAX_DAYS_PER_INTERVAL[interval]
    # Approximate calendar days per window: trading_days * 7/5, capped by interval limit.
    cal_days = max(1, int(round(window_trading_days * 7 / 5)))
    if cal_days * n_windows > cap:
        # Shrink to fit.
        cal_days = max(1, cap // n_windows)

    now = pd.Timestamp(datetime.now()).normalize()
    end = now - timedelta(days=1)
    windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for _ in range(n_windows):
        start = end - timedelta(days=cal_days - 1)
        windows.append((start, end))
        end = start - timedelta(days=1)
    return list(reversed(windows))  # chronological order
