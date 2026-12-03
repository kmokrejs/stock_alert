"""Long-horizon backtest of the entry signals (E1-E4) and their exit rules.

Two views:
- Event study: what happened 3/6/12/24 months after each signal, vs any random day
  and vs SPY over the same window.
- Strategy simulation: per ticker, buy at the next open after an entry signal, sell at
  the next open after its exit rule, cost per side; compared with buy-and-hold.

Parameters are fixed in config.yaml and NOT tuned on this data; results are split into
an in-sample period (up to backtest.in_sample_end) and an out-of-sample period after it,
so you can see whether the behaviour holds up on data that came later.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from tracker import indicators, signals
from tracker.data import ROOT, get_prices

RESULTS_DIR = ROOT / "results"


# ---------------------------------------------------------------- preparation
def prepare(tickers: list[str], cfg: dict, fetch: bool = True, log=print):
    bench = cfg["benchmark"]
    prices = get_prices(list(dict.fromkeys([bench, *tickers])), fetch=fetch, log=log)
    bench_close = prices[bench]["Close"]
    inds = {t: indicators.compute(prices[t], cfg, bench_close) for t in tickers if t in prices}
    rs = signals.rs_top_flags(inds, cfg)
    entries = {t: signals.entry_signals(inds[t], cfg, rs[t]) for t in inds}
    exits = {t: signals.exit_signals(inds[t], cfg) for t in inds}
    bench_ind = inds[bench] if bench in inds else indicators.compute(prices[bench], cfg, bench_close)
    return prices, inds, entries, exits, bench_ind


# ---------------------------------------------------------------- event study
def _forward(ind: pd.DataFrame, h: int) -> pd.Series:
    """Return from the next day's open to the close h trading days later."""
    return ind["close"].shift(-h) / ind["open"].shift(-1) - 1


def event_study(inds, entries, bench_ind, cfg) -> pd.DataFrame:
    horizons = {int(k): v for k, v in cfg["backtest"]["horizons"].items()}
    start = pd.Timestamp(cfg["backtest"]["start"])
    split = pd.Timestamp(cfg["backtest"]["in_sample_end"])
    bfwd = {h: _forward(bench_ind, h) for h in horizons}
    rows, base = [], []
    for t, ind in inds.items():
        fwd = {h: _forward(ind, h) for h in horizons}
        valid = ind["sma200"].notna() & (ind.index >= start)
        b = pd.DataFrame({f"r{h}": fwd[h] for h in horizons})[valid]
        b["period"] = np.where(b.index <= split, "in-sample", "out-of-sample")
        base.append(b)
        for code in signals.ENTRY_SIGNALS:
            for d in entries[t].index[entries[t][code] & valid]:
                r = {"ticker": t, "date": d, "signal": code,
                     "period": "in-sample" if d <= split else "out-of-sample"}
                for h in horizons:
                    r[f"r{h}"] = fwd[h].get(d)
                    r[f"x{h}"] = fwd[h].get(d) - bfwd[h].get(d, np.nan)
                rows.append(r)
    ev, bl = pd.DataFrame(rows), pd.concat(base)

    def summarize(df: pd.DataFrame, label: str, period: str, base_df: pd.DataFrame) -> dict:
        out = {"signal": label, "period": period, "n": len(df)}
        for h, name in horizons.items():
            v = df[f"r{h}"].dropna()
            out[f"avg_{name}"] = v.mean() * 100 if len(v) else np.nan
            out[f"win_{name}"] = (v > 0).mean() * 100 if len(v) else np.nan
            out[f"base_{name}"] = base_df[f"r{h}"].mean() * 100
            if f"x{h}" in df:
                x = df[f"x{h}"].dropna()
                out[f"vs_spy_{name}"] = x.mean() * 100 if len(x) else np.nan
                out[f"beat_spy_{name}"] = (x > 0).mean() * 100 if len(x) else np.nan
        return out

    table = []
    for period in ["all", "in-sample", "out-of-sample"]:
        e = ev if period == "all" else ev[ev.period == period]
        b = bl if period == "all" else bl[bl.period == period]
        any_day = {"signal": "Any day", "period": period, "n": len(b)}
        for h, name in horizons.items():
            v = b[f"r{h}"].dropna()
            any_day[f"avg_{name}"] = v.mean() * 100
            any_day[f"win_{name}"] = (v > 0).mean() * 100
            any_day[f"base_{name}"] = any_day[f"avg_{name}"]
        table.append(any_day)
        for code in signals.ENTRY_SIGNALS:
            table.append(summarize(e[e.signal == code], code, period, b))
    return pd.DataFrame(table), ev


# ---------------------------------------------------------------- simulation
def simulate(ind: pd.DataFrame, entry: pd.Series, exit_: pd.Series, cost: float):
    """Daily strategy returns (0 when flat) and the list of trades."""
    o, c = ind["open"].to_numpy(), ind["close"].to_numpy()
    ent, ext = entry.to_numpy(), exit_.to_numpy()
    n = len(c)
    ret = np.zeros(n)
    inpos = np.zeros(n, dtype=bool)
    trades = []
    holding, entry_i = False, None
    i = 0
    while i < n - 1:
        if not holding and ent[i]:
            j = i + 1                       # fill at next open
            holding, entry_i = True, j
            ret[j] = c[j] / o[j] - 1 - cost
            inpos[j] = True
            i = j
            continue
        if holding:
            if ext[i]:
                j = i + 1
                ret[j] = o[j] / c[i] - 1 - cost
                inpos[j] = True
                trades.append({"entry": ind.index[entry_i], "exit": ind.index[j],
                               "ret": o[j] / o[entry_i] - 1 - 2 * cost})
                holding = False
                i = j
                continue
            ret[i + 1] = c[i + 1] / c[i] - 1
            inpos[i + 1] = True
        i += 1
    if holding:
        trades.append({"entry": ind.index[entry_i], "exit": None, "ret": c[-1] / o[entry_i] - 1 - cost})
    return pd.Series(ret, index=ind.index), pd.Series(inpos, index=ind.index), trades


def metrics(ret: pd.Series, inpos: pd.Series | None = None) -> dict:
    ret = ret.dropna()
    if len(ret) < 2:
        return {}
    eq = (1 + ret).cumprod()
    years = len(ret) / 252
    sd = ret.std()
    return {
        "cagr": (eq.iloc[-1] ** (1 / years) - 1) * 100,
        "max_dd": ((eq / eq.cummax()) - 1).min() * 100,
        "sharpe": ret.mean() / sd * np.sqrt(252) if sd > 0 else np.nan,
        "time_in_market": (inpos.mean() * 100) if inpos is not None else 100.0,
        "years": years,
    }


def strategies(inds, entries, exits, cfg):
    cost = cfg["backtest"]["cost_per_side_pct"] / 100
    start = pd.Timestamp(cfg["backtest"]["start"])
    split = pd.Timestamp(cfg["backtest"]["in_sample_end"])
    periods = {"all": (start, None), "in-sample": (start, split),
               "out-of-sample": (split + pd.Timedelta(days=1), None)}
    per_ticker, daily = [], {code: {} for code in ["BH", *signals.ENTRY_SIGNALS]}
    pos = {code: {} for code in daily}
    for t, ind in inds.items():
        ready = ind.index[(ind["sma200"].notna() & ind["sma10m"].notna() & (ind.index >= start))]
        if len(ready) < 252:
            continue
        sl = ind.loc[ready[0]:]
        bh = sl["close"].pct_change().fillna(sl["close"].iloc[0] / sl["open"].iloc[0] - 1)
        daily["BH"][t], pos["BH"][t] = bh, pd.Series(True, index=sl.index)
        trades_by = {}
        for code, ex in signals.EXIT_FOR_ENTRY.items():
            r, p, tr = simulate(sl, entries[t][code].loc[sl.index], exits[t][ex].loc[sl.index], cost)
            daily[code][t], pos[code][t], trades_by[code] = r, p, tr
        for pname, (a, b) in periods.items():
            for code in daily:
                r = daily[code][t].loc[a:b]
                if len(r) < 126:
                    continue
                m = metrics(r, pos[code][t].loc[a:b])
                tr = [x for x in trades_by.get(code, []) if a <= x["entry"] <= (b or x["entry"])]
                m.update({"ticker": t, "strategy": code, "period": pname, "trades": len(tr),
                          "win_rate": np.mean([x["ret"] > 0 for x in tr]) * 100 if tr else np.nan})
                per_ticker.append(m)

    portfolio = []
    for pname, (a, b) in periods.items():
        for code in daily:
            df = pd.DataFrame(daily[code]).loc[a:b]
            avail = pd.DataFrame(daily["BH"]).loc[a:b].notna()
            r = df.where(avail).mean(axis=1)      # equal weight across tickers that exist that day
            p = pd.DataFrame(pos[code]).loc[a:b].where(avail).mean(axis=1)
            m = metrics(r)
            m["time_in_market"] = p.mean() * 100
            m.update({"strategy": code, "period": pname})
            portfolio.append(m)
    return pd.DataFrame(per_ticker), pd.DataFrame(portfolio)


# ---------------------------------------------------------------- entry point
def run(cfg: dict, fetch: bool = True, log=print) -> dict:
    tickers = cfg["test_universe"]
    _, inds, entries, exits, bench_ind = prepare(tickers, cfg, fetch=fetch, log=log)
    log("PROGRESS backtest event study")
    study, events = event_study(inds, entries, bench_ind, cfg)
    log("PROGRESS backtest strategies")
    per_ticker, portfolio = strategies(inds, entries, exits, cfg)

    RESULTS_DIR.mkdir(exist_ok=True)
    study.round(2).to_csv(RESULTS_DIR / "backtest_event_study.csv", index=False)
    events.round({c: 4 for c in events.columns if c[0] in "rx"}).to_csv(RESULTS_DIR / "backtest_events.csv", index=False)
    per_ticker.round(2).to_csv(RESULTS_DIR / "backtest_strategies_per_ticker.csv", index=False)
    portfolio.round(2).to_csv(RESULTS_DIR / "backtest_portfolio.csv", index=False)

    summary = {
        "generated": pd.Timestamp.now().isoformat(timespec="seconds"),
        "universe": tickers,
        "in_sample_end": cfg["backtest"]["in_sample_end"],
        "data_start": cfg["backtest"]["start"],
        "signals": signals.ENTRY_SIGNALS,
        "exits": signals.EXIT_SIGNALS,
        "exit_for_entry": signals.EXIT_FOR_ENTRY,
        "event_study": json.loads(study.round(2).to_json(orient="records")),
        "portfolio": json.loads(portfolio.round(2).to_json(orient="records")),
        "per_ticker": json.loads(per_ticker[per_ticker.period == "all"].round(2).to_json(orient="records")),
        "notes": [
            "Parameters were fixed in advance, not tuned on this data.",
            "The universe is today's ETF list; funds that closed are missing (survivorship bias).",
            "Costs: %.2f%% per side. Dividends are included through adjusted prices; taxes are not."
            % cfg["backtest"]["cost_per_side_pct"],
            "Portfolio rows are equal-weight across the universe; flat time earns 0% (no interest on cash).",
        ],
    }
    (RESULTS_DIR / "backtest_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary
