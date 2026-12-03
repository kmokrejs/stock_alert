"""Signal journal (data/signals.csv) and holdings (data/holdings.csv).

Signals are computed from price history, so every refresh rebuilds all events since
journal.start and only *adds* rows that are not in the file yet. Missing a few days of
refreshes therefore loses nothing. Outcomes (+1/3/6/12 months, vs SPY) are recomputed on
every refresh as time passes.
"""
from __future__ import annotations

from datetime import date

import pandas as pd

from tracker import signals
from tracker.data import DATA_DIR

SIGNALS_CSV = DATA_DIR / "signals.csv"
HOLDINGS_CSV = DATA_DIR / "holdings.csv"
HOLDING_COLS = ["ticker", "entry_date", "entry_price", "notes"]
KEY = ["date", "ticker", "code"]


def _keys(df: pd.DataFrame) -> list[str]:
    return [f"{pd.Timestamp(d):%Y-%m-%d}|{t}|{c}" for d, t, c in df[KEY].itertuples(index=False)]


def load_holdings() -> pd.DataFrame:
    if not HOLDINGS_CSV.exists():
        return pd.DataFrame(columns=HOLDING_COLS)
    h = pd.read_csv(HOLDINGS_CSV, dtype={"ticker": str, "notes": str})
    for c in HOLDING_COLS:
        if c not in h:
            h[c] = None
    h["ticker"] = h["ticker"].str.strip().str.upper()
    h["entry_date"] = pd.to_datetime(h["entry_date"], errors="coerce")
    h["entry_price"] = pd.to_numeric(h["entry_price"], errors="coerce")
    return h.dropna(subset=["ticker", "entry_date"])[HOLDING_COLS]


def collect_events(inds, entries, holdings: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    start = pd.Timestamp(cfg["journal"]["start"])
    rows = []
    for t, ind in inds.items():
        close = ind["close"]
        for code in cfg["signals"]["featured_entries"]:
            label = signals.ENTRY_SIGNALS[code]
            for d in entries[t].index[entries[t][code] & (entries[t].index >= start)]:
                rows.append((d, t, "entry", code, label, close[d]))
        changes = signals.state_changes(ind, cfg["signals"]["state_confirm_days"]).dropna()
        for d, st in changes[changes.index >= start].items():
            rows.append((d, t, "state", st, f"Trend state changed to {st}", close[d]))
    for _, h in holdings.iterrows():
        t = h["ticker"]
        if t not in inds:
            continue
        ind = inds[t]
        ex = signals.exit_signals(ind, cfg, entry_date=h["entry_date"], entry_price=h["entry_price"])
        after = ex.index > h["entry_date"]
        for code, label in signals.EXIT_SIGNALS.items():
            for d in ex.index[ex[code] & after & (ex.index >= start)]:
                rows.append((d, t, "exit", code, label, ind["close"][d]))
    ev = pd.DataFrame(rows, columns=["date", "ticker", "kind", "code", "label", "price"])
    return ev.sort_values(["date", "ticker", "code"]).reset_index(drop=True)


def update(events: pd.DataFrame, inds, bench_close: pd.Series, cfg: dict) -> pd.DataFrame:
    """Merge new events into signals.csv, recompute outcomes, save, and return the journal.
    Rows added in this run get first_seen = today and is_new = True (not saved)."""
    today = date.today().isoformat()
    if SIGNALS_CSV.exists():
        old = pd.read_csv(SIGNALS_CSV, parse_dates=["date"])
        # drop entry signals that are no longer featured in config
        featured = set(cfg["signals"]["featured_entries"])
        old = old[(old["kind"] != "entry") | old["code"].isin(featured)]
    else:
        old = pd.DataFrame(columns=[*events.columns, "first_seen"])
    old_keys = set(_keys(old)) if len(old) else set()
    ev = events.copy()
    new_mask = [k not in old_keys for k in _keys(ev)]
    new = ev[new_mask].assign(first_seen=today)
    if not SIGNALS_CSV.exists():
        # first run: back-filled history is not "new", stamp it with its own date
        new["first_seen"] = pd.to_datetime(new["date"]).dt.strftime("%Y-%m-%d")
    base_cols = [*events.columns, "first_seen"]
    j = pd.concat([old[base_cols] if len(old) else None, new[base_cols]], ignore_index=True)
    j["date"] = pd.to_datetime(j["date"])
    j = j.drop_duplicates(subset=KEY, keep="first").sort_values(["date", "ticker", "code"])

    horizons = {int(k): v for k, v in cfg["journal"]["outcome_horizons"].items()}
    for h, name in horizons.items():
        j[f"ret_{name}"] = None
        j[f"spy_{name}"] = None
    j["ret_now"] = None
    j["spy_now"] = None
    b = bench_close
    for i, row in j.iterrows():
        ind = inds.get(row["ticker"])
        if ind is None or row["date"] not in ind.index:
            continue
        c = ind["close"]
        pos = c.index.get_loc(row["date"])
        bpos = b.index.searchsorted(row["date"])
        if bpos >= len(b):
            continue
        for h, name in horizons.items():
            if pos + h < len(c):
                j.at[i, f"ret_{name}"] = round((c.iloc[pos + h] / c.iloc[pos] - 1) * 100, 2)
            if bpos + h < len(b):
                j.at[i, f"spy_{name}"] = round((b.iloc[bpos + h] / b.iloc[bpos] - 1) * 100, 2)
        j.at[i, "ret_now"] = round((c.iloc[-1] / c.iloc[pos] - 1) * 100, 2)
        j.at[i, "spy_now"] = round((b.iloc[-1] / b.iloc[bpos] - 1) * 100, 2)

    # an entry signal type seen for the first time (newly enabled in config) is back-filled history,
    # not news: stamp it with its own date and don't flag it as new
    known_codes = set(old["code"]) if len(old) else set()
    backfill = (new["kind"] == "entry") & ~new["code"].isin(known_codes)
    if len(old) and backfill.any():
        j.loc[j.set_index(KEY).index.isin(new[backfill].set_index(KEY).index), "first_seen"] = \
            pd.to_datetime(j["date"]).dt.strftime("%Y-%m-%d")
        new = new[~backfill]
    new_keys = set(_keys(new))
    j["is_new"] = [k in new_keys for k in _keys(j)]
    if not old_keys:
        j["is_new"] = False  # first run back-fills history; nothing is "new"

    SIGNALS_CSV.parent.mkdir(parents=True, exist_ok=True)
    out = j.drop(columns="is_new")
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out["price"] = pd.to_numeric(out["price"]).round(2)
    out.to_csv(SIGNALS_CSV, index=False)
    return j.reset_index(drop=True)
