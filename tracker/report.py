"""`run.py refresh`: compute everything for the watchlist and write the app's data.

Outputs
- data/overview.json           everything the desktop app shows, except charts
- data/series/<ticker>.json    weekly price and moving averages for the chart
- data/reports/daily/<date>.json
- data/reports/weekly/<year>-W<week>.json
- data/signals.csv             (via journal.update)
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from tracker import indicators, journal, signals
from tracker.data import DATA_DIR, ROOT, get_earnings_dates, get_fundamentals, get_prices, last_us_close

REPORTS_DIR = DATA_DIR / "reports"
OVERVIEW = DATA_DIR / "overview.json"
SERIES_DIR = DATA_DIR / "series"
BACKTEST_SUMMARY = ROOT / "results" / "backtest_summary.json"

ROW_FIELDS = ["close", "pct_sma200", "pct_ema200", "sma200_slope", "mom_12_1", "rs_6m", "rs_12m",
              "rs_sector_6m", "rs_sector_12m", "ret_6m", "ret_12m", "dd_52w", "dd_ath", "vol_1y",
              "max_dd_3y", "rsi_w", "stretch", "sma50", "sma200", "ema200", "sma10m"]


def _risk(prices: dict, cfg: dict) -> dict:
    """VIX level and the high-yield vs Treasury ratio, as market risk gauges."""
    r = cfg.get("risk", {})
    out = {}
    vix = prices.get(r.get("vix"))
    if vix is not None and len(vix) > 252:
        v = vix["Close"]
        last = float(v.iloc[-1])
        out["vix"] = _num(last)
        out["vix_pct_1y"] = _num((v.iloc[-252:] < last).mean() * 100, 0)
        out["vix_level"] = ("Calm" if last < 15 else "Normal" if last < 20 else "Elevated" if last < 30 else "Stressed")
    hy, tr = (prices.get(t) for t in r.get("credit", [None, None]))
    if hy is not None and tr is not None:
        ratio = (hy["Close"] / tr["Close"].reindex(hy.index)).dropna()
        sma = ratio.rolling(200).mean()
        out["credit_vs_200d"] = _num((ratio.iloc[-1] / sma.iloc[-1] - 1) * 100)
        out["credit_3m"] = _num((ratio.iloc[-1] / ratio.iloc[-64] - 1) * 100)
        out["credit_ok"] = bool(ratio.iloc[-1] > sma.iloc[-1])
    return out


def _num(x, nd=2):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, nd)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), default=str))
    os.replace(tmp, path)


def _events_json(df: pd.DataFrame) -> list[dict]:
    if df is None or df.empty:
        return []
    out = df.drop(columns=["is_new"], errors="ignore")
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    return [{k: (_num(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}
            for r in out.replace({np.nan: None}).to_dict("records")]


def _series(ind: pd.DataFrame, years: int) -> dict:
    w = ind[ind.index >= ind.index[-1] - pd.DateOffset(years=years)]
    w = w.groupby(w.index.to_period("W-FRI")).tail(1)
    if w.index[-1] != ind.index[-1]:
        w = pd.concat([w, ind.iloc[[-1]]])
    return {"d": [d.strftime("%Y-%m-%d") for d in w.index],
            **{k: [_num(v) for v in w[k]] for k in ["close", "sma50", "sma200", "ema200", "sma10m"]}}


def _holding_status(h, ind, bench_close, journal_df, cfg) -> dict:
    c = ind["close"]
    since = c[c.index >= h["entry_date"]]
    entry_price = h["entry_price"] if pd.notna(h["entry_price"]) else (since.iloc[0] if len(since) else None)
    b = bench_close[bench_close.index >= h["entry_date"]]
    warns = journal_df[(journal_df.ticker == h["ticker"]) & (journal_df.kind == "exit")
                       & (journal_df.date > h["entry_date"])]
    state = signals.confirmed_state(ind, cfg["signals"]["state_confirm_days"]).iloc[-1]
    return {
        "ticker": h["ticker"],
        "entry_date": h["entry_date"].strftime("%Y-%m-%d"),
        "entry_price": _num(entry_price),
        "notes": h["notes"] if isinstance(h["notes"], str) else "",
        "close": _num(c.iloc[-1]),
        "return_pct": _num((c.iloc[-1] / entry_price - 1) * 100) if entry_price else None,
        "spy_return_pct": _num((b.iloc[-1] / b.iloc[0] - 1) * 100) if len(b) else None,
        "dd_from_high_pct": _num((c.iloc[-1] / max(since.max(), entry_price or 0) - 1) * 100)
        if len(since) else None,
        "state": state,
        "above_sma10m": bool(ind["m_above_sma10m"].iloc[-1] == 1),
        "exit_warnings": _events_json(warns[["date", "code", "label", "price"]]),
    }


def refresh(cfg: dict, fetch: bool = True, log=print) -> dict:
    started = datetime.now()
    bench = cfg["benchmark"]
    holdings = journal.load_holdings()
    watch = list(dict.fromkeys(cfg["watchlist"]))
    sectors = cfg.get("sectors", {})
    risk_t = [t for t in [cfg.get("risk", {}).get("vix"), *cfg.get("risk", {}).get("credit", [])] if t]
    tickers = list(dict.fromkeys([bench, *watch, *holdings["ticker"].tolist(), *sectors.values(), *risk_t]))
    log(f"PROGRESS start {len(tickers)} tickers")
    prices = get_prices(tickers, fetch=fetch, log=log)
    missing = [t for t in tickers if t not in prices]
    bench_close = prices[bench]["Close"]

    log("PROGRESS indicators")
    shown = [t for t in dict.fromkeys([bench, *watch, *holdings["ticker"].tolist()]) if t in prices]
    inds = {t: indicators.compute(prices[t], cfg, bench_close,
                                  prices[sectors[t]]["Close"] if sectors.get(t) in prices else None)
            for t in shown}
    rs = signals.rs_top_flags({t: inds[t] for t in watch if t in inds}, cfg)
    entries = {t: signals.entry_signals(inds[t], cfg, rs.get(t)) for t in inds}

    log("PROGRESS journal")
    events = journal.collect_events(inds, entries, holdings, cfg)
    events = events[events.ticker.isin(set(watch) | set(holdings.ticker))]
    j = journal.update(events, inds, bench_close, cfg)

    earnings = {}
    if cfg.get("app", {}).get("fetch_earnings"):
        log("PROGRESS earnings dates")
        try:
            earnings = get_earnings_dates([t for t in watch if t in inds], fetch=fetch, log=log)
        except Exception as e:  # never fail a refresh because of earnings dates
            log(f"WARNING earnings dates failed: {e}")

    fundamentals = {}
    if cfg.get("app", {}).get("fetch_fundamentals"):
        log("PROGRESS fundamentals")
        try:
            fundamentals = get_fundamentals([t for t in watch if t in inds], prices, fetch=fetch,
                                            max_age_days=cfg["app"].get("fundamentals_max_age_days", 7), log=log)
        except Exception as e:  # never fail a refresh because of fundamentals
            log(f"WARNING fundamentals failed: {e}")

    as_of = bench_close.index[-1]
    held = set(holdings.ticker)
    mom_now = pd.Series({t: inds[t]["mom_12_1"].iloc[-1] for t in watch if t in inds}).dropna()
    mom_rank = mom_now.rank(ascending=False, method="min").astype(int).to_dict()
    rows = []
    for t in [*watch, *[h for h in holdings.ticker if h not in watch]]:
        if t not in inds:
            continue
        ind = inds[t]
        last = ind.iloc[-1]
        prev = ind["close"].iloc[-2] if len(ind) > 1 else np.nan
        tj = j[(j.ticker == t) & (j.kind == "entry")]
        row = {"ticker": t, "watch": t in watch, "held": t in held,
               "state": signals.confirmed_state(ind, cfg["signals"]["state_confirm_days"]).iloc[-1],
               "state_raw": signals.trend_state(ind).iloc[-1],
               "golden": bool(last["sma50"] > last["sma200"]) if pd.notna(last["sma200"]) else None,
               "above_sma10m": bool(last["m_above_sma10m"] == 1) if pd.notna(last["m_above_sma10m"]) else None,
               "chg_1d": _num((last["close"] / prev - 1) * 100),
               "last_date": ind.index[-1].strftime("%Y-%m-%d"),
               "last_signal": ({"code": tj.iloc[-1]["code"], "date": tj.iloc[-1]["date"].strftime("%Y-%m-%d")}
                               if len(tj) else None),
               "earnings": earnings.get(t),
               "mom_rank": mom_rank.get(t), "mom_rank_of": len(mom_now),
               "sector": sectors.get(t),
               **{k: (fundamentals.get(t) or {}).get(k) for k in
                  ["div_yield", "pe", "pe_fwd", "pe_pos", "pe_hist_min", "pe_hist_max", "pe_hist_years"]}}
        row.update({k: _num(last.get(k)) for k in ROW_FIELDS})
        rows.append(row)

    # --- reports
    week_start = as_of - pd.Timedelta(days=as_of.weekday())
    j_daily = j[j.date == as_of]
    j_week = j[(j.date >= week_start) & (j.date <= as_of)]
    since_last = j[j.is_new]
    hold_status = [_holding_status(h, inds[h["ticker"]], bench_close, j, cfg)
                   for _, h in holdings.iterrows() if h["ticker"] in inds]
    spy = inds[bench]
    spy_state = signals.confirmed_state(spy, cfg["signals"]["state_confirm_days"]).iloc[-1]
    states = pd.Series([r["state"] for r in rows if r["watch"]]).value_counts().to_dict()
    market = {"ticker": bench, "state": spy_state, "close": _num(spy["close"].iloc[-1]),
              "pct_sma200": _num(spy["pct_sma200"].iloc[-1]),
              "above_sma10m": bool(spy["m_above_sma10m"].iloc[-1] == 1),
              "breadth": states, **_risk(prices, cfg)}
    recent = j[(j.kind == "entry") & (j.date >= as_of - pd.DateOffset(months=12))]
    daily = {"date": as_of.strftime("%Y-%m-%d"), "market": market,
             "events": _events_json(j_daily), "holdings": hold_status}
    weekly = {"week": f"{as_of.isocalendar().year}-W{as_of.isocalendar().week:02d}",
              "from": week_start.strftime("%Y-%m-%d"), "to": as_of.strftime("%Y-%m-%d"),
              "market": market, "events": _events_json(j_week), "holdings": hold_status,
              "states": [{k: r[k] for k in ["ticker", "state", "pct_sma200", "mom_12_1", "rs_12m", "dd_52w"]}
                         for r in rows if r["watch"]],
              "open_signals": _events_json(recent)}
    _write_json(REPORTS_DIR / "daily" / f"{daily['date']}.json", daily)
    _write_json(REPORTS_DIR / "weekly" / f"{weekly['week']}.json", weekly)

    backtest = None
    if BACKTEST_SUMMARY.exists():
        bt = json.loads(BACKTEST_SUMMARY.read_text())
        backtest = {k: bt.get(k) for k in ["generated", "universe", "in_sample_end", "data_start", "signals",
                                           "exits", "exit_for_entry", "event_study", "portfolio",
                                           "per_ticker", "notes"]}

    overview = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "as_of": as_of.strftime("%Y-%m-%d"),
        "last_us_close": last_us_close().strftime("%Y-%m-%d"),
        "benchmark": bench,
        "missing": missing,
        "signal_defs": {"entry": {c: signals.ENTRY_SIGNALS[c] for c in cfg["signals"]["featured_entries"]},
                        "exit": signals.EXIT_SIGNALS},
        "market": market,
        "tickers": rows,
        "journal": _events_json(j.sort_values("date", ascending=False)),
        "new_since_last_refresh": _events_json(since_last),
        "holdings": hold_status,
        "reports": {
            "daily": sorted((p.stem for p in (REPORTS_DIR / "daily").glob("*.json")), reverse=True),
            "weekly": sorted((p.stem for p in (REPORTS_DIR / "weekly").glob("*.json")), reverse=True),
        },
        "latest_daily": daily,
        "latest_weekly": weekly,
        "backtest": backtest,
    }
    for r in rows:  # per-ticker weekly chart data, loaded by the app on demand
        _write_json(SERIES_DIR / f"{r['ticker']}.json", _series(inds[r["ticker"]], cfg["app"]["chart_years"]))
    _write_json(OVERVIEW, overview)
    secs = (datetime.now() - started).total_seconds()
    log(f"DONE as_of={overview['as_of']} tickers={len(rows)} new_events={len(since_last)} "
        f"missing={','.join(missing) or '-'} in {secs:.1f}s")
    return overview
