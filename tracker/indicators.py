"""Long-term indicators. One implementation, used by the backtest, the journal and the app.

Weekly and monthly values are attached to daily rows only from the first trading
day *after* the week or month closed, so a backtest never sees a value before it
was knowable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder's RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = gain / loss
    out = 100 - 100 / (1 + rs)
    return out.where(loss != 0, 100.0)


def _period_to_daily(values: pd.Series, daily_index: pd.DatetimeIndex) -> pd.Series:
    """Map period-end labelled values onto daily rows strictly after the period end."""
    values = values.dropna()
    pos = daily_index.searchsorted(values.index, side="right")
    out = pd.Series(np.nan, index=daily_index)
    ok = pos < len(daily_index)
    out.iloc[pos[ok]] = values.values[ok]
    return out.ffill()


def period_close(close: pd.Series, rule: str) -> pd.Series:
    """Last close of each *completed* period, labelled with the period's last trading day."""
    grouped = close.groupby(close.index.to_period(rule))
    last = grouped.tail(1)
    # drop the current period if it is still open (its label is not the true period end)
    if len(last) and close.index[-1].to_period(rule).end_time.normalize() > close.index[-1]:
        last = last.iloc[:-1]
    return last


def compute(df: pd.DataFrame, cfg: dict, bench_close: pd.Series | None = None,
            sector_close: pd.Series | None = None) -> pd.DataFrame:
    """Return a daily frame of indicators for one ticker. `sector_close` (its sector ETF)
    adds relative strength vs the sector."""
    p = cfg["indicators"]
    c = df["Close"]
    out = pd.DataFrame(index=df.index)
    out["open"] = df["Open"]
    out["close"] = c

    out["sma50"] = c.rolling(p["sma_fast"]).mean()
    out["sma200"] = c.rolling(p["sma_slow"]).mean()
    out["ema200"] = c.ewm(span=p["ema_slow"], adjust=False, min_periods=p["ema_slow"]).mean()
    out["pct_sma200"] = (c / out["sma200"] - 1) * 100
    out["pct_ema200"] = (c / out["ema200"] - 1) * 100
    out["sma200_slope"] = (out["sma200"] / out["sma200"].shift(p["slope_lookback"]) - 1) * 100

    # Monthly: 10-month SMA of month-end closes, and the month-end close itself
    m_close = period_close(c, "M")
    m_sma = m_close.rolling(p["sma_months"]).mean()
    out["m_close"] = _period_to_daily(m_close, df.index)
    out["sma10m"] = _period_to_daily(m_sma, df.index)
    out["m_above_sma10m"] = _period_to_daily((m_close > m_sma).where(m_sma.notna()).astype(float), df.index)

    # Weekly RSI on completed weeks
    w_close = period_close(c, "W-FRI")
    out["rsi_w"] = _period_to_daily(rsi(w_close, p["weekly_rsi"]), df.index)

    # Momentum: 12-1 month (skip the latest month), and raw 6/12 month returns
    out["mom_12_1"] = (c.shift(21) / c.shift(TRADING_DAYS) - 1) * 100
    out["ret_6m"] = (c / c.shift(126) - 1) * 100
    out["ret_12m"] = (c / c.shift(TRADING_DAYS) - 1) * 100
    if bench_close is not None:
        b = bench_close.reindex(df.index).ffill()
        out["rs_6m"] = out["ret_6m"] - (b / b.shift(126) - 1) * 100
        out["rs_12m"] = out["ret_12m"] - (b / b.shift(TRADING_DAYS) - 1) * 100

    if sector_close is not None:
        sc = sector_close.reindex(df.index).ffill()
        out["rs_sector_6m"] = out["ret_6m"] - (sc / sc.shift(126) - 1) * 100
        out["rs_sector_12m"] = out["ret_12m"] - (sc / sc.shift(TRADING_DAYS) - 1) * 100

    # Risk
    out["dd_52w"] = (c / c.rolling(TRADING_DAYS, min_periods=1).max() - 1) * 100
    out["dd_ath"] = (c / c.cummax() - 1) * 100
    out["vol_1y"] = np.log(c).diff().rolling(p["vol_window"]).std() * np.sqrt(TRADING_DAYS) * 100
    # Stretch: distance from the 200-day in units of the stock's own yearly volatility,
    # so +15% means a lot for a calm ETF and little for a volatile stock.
    out["stretch"] = np.log(c / out["sma200"]) * 100 / out["vol_1y"]
    # worst drop from a running peak within the last ~3 years
    roll_peak = c.rolling(p["max_dd_window"], min_periods=1).max()
    out["max_dd_3y"] = ((c / roll_peak - 1) * 100).rolling(p["max_dd_window"], min_periods=1).min()
    return out
