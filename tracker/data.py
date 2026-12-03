"""Price data: download from yfinance with a local parquet cache."""
from __future__ import annotations

import json
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def load_config(path: Path | str = ROOT / "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def last_us_close(now: datetime | None = None) -> pd.Timestamp:
    """Most recent completed US trading session date (weekends skipped, holidays not)."""
    now = now or datetime.now(timezone.utc)
    ny = pd.Timestamp(now).tz_convert("America/New_York")
    day = ny.normalize()
    if ny.hour < 16 or (ny.hour == 16 and ny.minute < 15):
        day -= timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day.tz_localize(None)


def _cache_path(ticker: str) -> Path:
    return CACHE_DIR / f"{ticker.replace('^', '_')}.parquet"


def _is_fresh(df: pd.DataFrame | None, path: Path) -> bool:
    """Fresh if it already holds the last session, or was downloaded after that session
    closed (covers market holidays, when no new bar will ever appear)."""
    if df is None or df.empty:
        return False
    close = last_us_close()
    if df.index[-1] >= close:
        return True
    close_time = (close + timedelta(hours=16, minutes=15)).tz_localize("America/New_York")
    return pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC") > close_time


def _download(tickers: list[str]) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = yf.download(tickers, period="max", auto_adjust=True, progress=False,
                          group_by="ticker", threads=True)
    out = {}
    for t in tickers:
        try:
            df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
        except KeyError:
            continue
        df = df[COLUMNS].dropna(subset=["Close"])
        if df.empty:
            continue
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "Date"
        out[t] = df.astype(float)
    return out


def get_prices(tickers: list[str], fetch: bool = True, log=print) -> dict[str, pd.DataFrame]:
    """Daily OHLCV for each ticker, full history. Re-downloads stale tickers when fetch=True.

    Full history is re-downloaded rather than appended because adjusted prices
    change retroactively after every dividend or split.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tickers = list(dict.fromkeys(tickers))
    frames: dict[str, pd.DataFrame] = {}
    stale = []
    for t in tickers:
        p = _cache_path(t)
        df = pd.read_parquet(p) if p.exists() else None
        if df is not None:
            frames[t] = df
        if not _is_fresh(df, p):
            stale.append(t)
    if fetch and stale:
        log(f"Downloading {len(stale)} tickers from Yahoo Finance...")
        for i in range(0, len(stale), 25):
            batch = stale[i:i + 25]
            got = _download(batch)
            for t, df in got.items():
                df.to_parquet(_cache_path(t))
                frames[t] = df
            missing = set(batch) - set(got)
            if missing:
                log(f"WARNING no data for: {', '.join(sorted(missing))}")
            log(f"PROGRESS download {min(i + 25, len(stale))}/{len(stale)}")
    return {t: frames[t] for t in tickers if t in frames}


def get_earnings_dates(tickers: list[str], fetch: bool = True, log=print) -> dict[str, str | None]:
    """Next earnings date per ticker (cached for a day). ETFs return None."""
    path = CACHE_DIR / "earnings.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    today = datetime.now().date().isoformat()
    if cache.get("_fetched") == today or not fetch:
        return {t: cache.get(t) for t in tickers}
    import logging

    import yfinance as yf

    logging.getLogger("yfinance").setLevel(logging.CRITICAL)  # ETFs have no earnings: silence 404s
    out = {"_fetched": today}
    for t in tickers:
        nxt = None
        try:
            cal = yf.Ticker(t).calendar or {}
            dates = cal.get("Earnings Date") or []
            future = sorted(d for d in dates if d.isoformat() >= today)
            nxt = future[0].isoformat() if future else None
        except Exception:
            pass
        out[t] = nxt
    path.write_text(json.dumps(out))
    log("PROGRESS earnings done")
    return {t: out.get(t) for t in tickers}


def get_fundamentals(tickers: list[str], prices: dict[str, pd.DataFrame], fetch: bool = True,
                     max_age_days: int = 7, log=print) -> dict[str, dict]:
    """P/E (trailing, forward), dividend yield and where today's P/E sits in its own range
    over the last ~4 fiscal years. Cached for `max_age_days`. Yahoo's data has gaps: every
    field may be None, and ETFs only get a dividend yield."""
    path = CACHE_DIR / "fundamentals.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    fetched = cache.get("_fetched")
    fresh = fetched and (datetime.now().date() - datetime.fromisoformat(fetched).date()).days < max_age_days
    missing = [t for t in tickers if t not in cache]
    if not fetch or (fresh and not missing):
        return {t: cache.get(t) or {} for t in tickers}
    import logging

    import yfinance as yf

    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    todo = tickers if not fresh else missing
    for t in todo:
        out: dict = {}
        try:
            tk = yf.Ticker(t)
            info = tk.info or {}
            out["type"] = info.get("quoteType")
            dy = info.get("dividendYield")
            out["div_yield"] = round(float(dy), 2) if dy is not None else None   # already in %
            if out["type"] == "EQUITY":
                pe, fpe = info.get("trailingPE"), info.get("forwardPE")
                out["pe"] = round(float(pe), 1) if pe else None
                out["pe_fwd"] = round(float(fpe), 1) if fpe else None
                out.update(_pe_history(tk, prices.get(t), out["pe"]))
        except Exception as e:
            log(f"WARNING fundamentals for {t}: {e}")
        cache[t] = out
    if not fresh:
        cache["_fetched"] = datetime.now().date().isoformat()
    path.write_text(json.dumps(cache))
    return {t: cache.get(t) or {} for t in tickers}


def _pe_history(tk, px: pd.DataFrame | None, pe_now: float | None) -> dict:
    """P/E at each fiscal year end = price / (net income / shares). Rough: uses
    dividend-adjusted prices and year-end share counts."""
    if px is None or pe_now is None:
        return {}
    inc, bs = tk.income_stmt, tk.balance_sheet
    if inc is None or bs is None or "Net Income" not in inc.index or "Ordinary Shares Number" not in bs.index:
        return {}
    pes = []
    for d in inc.columns:
        ni, sh = inc.at["Net Income", d], bs.at["Ordinary Shares Number", d] if d in bs.columns else None
        if not (pd.notna(ni) and sh and pd.notna(sh) and ni > 0):
            continue
        close = px["Close"][:d]
        if close.empty:
            continue
        pes.append(float(close.iloc[-1]) / (float(ni) / float(sh)))
    if len(pes) < 2:
        return {}
    lo, hi = min(pes + [pe_now]), max(pes + [pe_now])
    return {"pe_hist_min": round(lo, 1), "pe_hist_max": round(hi, 1), "pe_hist_years": len(pes),
            "pe_pos": round((pe_now - lo) / (hi - lo) * 100) if hi > lo else None}
