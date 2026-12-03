"""Trend states, entry signals and exit warnings, as pure functions over indicator frames.

Every signal is a boolean daily Series that is True only on the day the event
becomes known (after the close of that day, or the first day after a week/month
closed). Trades based on it are filled at the next day's open.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

UPTREND, DOWNTREND, TRANSITION = "Uptrend", "Downtrend", "Transition"

ENTRY_SIGNALS = {
    "E1": "Trend start: month closed above its 10-month average",
    "E2": "Golden cross: 50-day average crossed above the 200-day",
    "E3": "Pullback in an uptrend: weekly RSI low or price near a rising 200-day",
    "E4": "Relative strength: top third by 12-1 month momentum, in an uptrend",
    "E5": "Near the 52-week high: within reach of its yearly high, in an uptrend",
}
EXIT_SIGNALS = {
    "X1": "Month closed below its 10-month average",
    "X2": "Death cross: 50-day average crossed below the 200-day",
    "X3": "Drawdown from the high beyond the limit",
}
EXIT_FOR_ENTRY = {"E1": "X1", "E2": "X2", "E3": "X1", "E4": "X1", "E5": "X1"}


def trend_state(ind: pd.DataFrame) -> pd.Series:
    rising = ind["sma200_slope"] > 0
    up = (ind["close"] > ind["sma200"]) & rising & (ind["sma50"] > ind["sma200"])
    down = (ind["close"] < ind["sma200"]) & ~rising
    state = pd.Series(TRANSITION, index=ind.index)
    state[up] = UPTREND
    state[down] = DOWNTREND
    return state.where(ind["sma200"].notna() & ind["sma200_slope"].notna())


def _cross_up(a: pd.Series, b: pd.Series) -> pd.Series:
    valid = a.notna() & b.notna() & a.shift().notna() & b.shift().notna()
    return (a > b) & (a.shift() <= b.shift()) & valid


def _rising_edge(cond: pd.Series, cooldown: int = 0) -> pd.Series:
    """True on days where cond turns on, and at most once per `cooldown` days."""
    cond = cond.fillna(False).astype(bool)
    edge = cond & ~cond.shift(fill_value=False)
    if cooldown <= 0:
        return edge
    out = pd.Series(False, index=cond.index)
    last = None
    for i in [i for i, v in enumerate(edge.to_numpy()) if v]:
        if last is None or i - last >= cooldown:
            out.iloc[i] = True
            last = i
    return out


def _monthly_flip(ind: pd.DataFrame, to_above: bool) -> pd.Series:
    """First trading day after a month closed on the other side of its 10-month SMA."""
    above = ind["m_above_sma10m"]
    changed = above.ne(above.shift()) & above.notna() & above.shift().notna()
    return changed & (above == (1.0 if to_above else 0.0))


def entry_signals(ind: pd.DataFrame, cfg: dict, rs_top: pd.Series | None = None) -> pd.DataFrame:
    """Boolean frame with columns E1..E4. `rs_top` marks days the ticker is in the top
    momentum group of its universe (needed for E4; computed by `rs_top_flags`)."""
    s = cfg["signals"]
    state = trend_state(ind)
    up = state == UPTREND
    out = pd.DataFrame(index=ind.index)
    out["E1"] = _monthly_flip(ind, to_above=True)
    out["E2"] = _cross_up(ind["sma50"], ind["sma200"])
    near = (ind["pct_sma200"] >= 0) & (ind["pct_sma200"] <= s["pullback_near_sma_pct"])
    pull = up & ((ind["rsi_w"] < s["pullback_rsi"]) | near)
    out["E3"] = _rising_edge(pull, cooldown=s["pullback_cooldown"])
    near_high = up & (ind["dd_52w"] >= -abs(s["near_high_pct"]))
    out["E5"] = _rising_edge(near_high, cooldown=s["near_high_cooldown"])
    if rs_top is not None:
        out["E4"] = _rising_edge(up & rs_top.reindex(ind.index).fillna(False).astype(bool))
    else:
        out["E4"] = False
    return out


def exit_signals(ind: pd.DataFrame, cfg: dict, entry_date: pd.Timestamp | None = None,
                 entry_price: float | None = None) -> pd.DataFrame:
    """Boolean frame with X1..X3. With `entry_date`, X3 measures the drawdown from the
    highest point since entry (the entry price counts as a high); otherwise from the
    52-week high."""
    limit = -abs(cfg["signals"]["drawdown_limit_pct"])
    out = pd.DataFrame(index=ind.index)
    out["X1"] = _monthly_flip(ind, to_above=False)
    out["X2"] = _cross_up(ind["sma200"], ind["sma50"])
    if entry_date is not None:
        c = ind["close"].where(ind.index >= entry_date)
        peak = c.cummax()
        if entry_price is not None and not np.isnan(entry_price):
            peak = peak.clip(lower=entry_price)
        dd = (c / peak - 1) * 100
    else:
        dd = ind["dd_52w"]
    out["X3"] = _hysteresis_edge(dd, limit, rearm=limit / 2)
    return out


def _hysteresis_edge(dd: pd.Series, limit: float, rearm: float) -> pd.Series:
    """True when dd falls to `limit` or below; fires again only after dd recovered above
    `rearm`. Stops a price hovering around the limit from warning every few days."""
    vals = dd.to_numpy()
    out = np.zeros(len(vals), dtype=bool)
    armed = True
    for i, v in enumerate(vals):
        if np.isnan(v):
            continue
        if armed and v <= limit:
            out[i], armed = True, False
        elif not armed and v > rearm:
            armed = True
    return pd.Series(out, index=dd.index)


def rs_top_flags(inds: dict[str, pd.DataFrame], cfg: dict) -> dict[str, pd.Series]:
    """Per ticker: True on days it ranks in the top fraction of the group by 12-1 momentum,
    re-ranked once a month (on the first trading day after month end)."""
    mom = pd.DataFrame({t: i["mom_12_1"] for t, i in inds.items()})
    months = mom.index.to_period("M")
    month_first = np.r_[True, months[1:] != months[:-1]]
    monthly = mom[month_first]
    ranks = monthly.rank(axis=1, ascending=False, method="first")
    n_top = (monthly.notna().sum(axis=1) * cfg["signals"]["rs_top_fraction"]).round().clip(lower=1)
    top = ranks.le(n_top, axis=0).astype(float).where(ranks.notna())
    top = top.reindex(mom.index).ffill()
    return {t: top[t] for t in inds}


def confirmed_state(ind: pd.DataFrame, confirm: int = 5) -> pd.Series:
    """Trend state that only switches after the new state held for `confirm` days in a row,
    so a price hovering around a line does not flip the state back and forth."""
    raw = trend_state(ind)
    vals = raw.to_numpy(dtype=object)
    out = [None] * len(vals)
    cur, run_val, run = None, None, 0
    for i, v in enumerate(vals):
        if not isinstance(v, str):
            out[i] = cur
            continue
        run = run + 1 if v == run_val else 1
        run_val = v
        if cur is None or (v != cur and run >= confirm):
            cur = v
        out[i] = cur
    return pd.Series(out, index=ind.index, dtype=object)


def state_changes(ind: pd.DataFrame, confirm: int = 5) -> pd.Series:
    """New (confirmed) state on days it changes, None elsewhere."""
    state = confirmed_state(ind, confirm)
    prev = state.shift()
    return state.where(state.ne(prev) & state.notna() & prev.notna())
