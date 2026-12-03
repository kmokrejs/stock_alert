import numpy as np
import pandas as pd

from tests.conftest import make_prices
from tracker import indicators, signals


def test_golden_and_death_cross_fire_once(cfg, v_shape):
    # rise, fall, rise again: one death cross, one golden cross after it
    closes = np.r_[np.linspace(100, 200, 300), np.linspace(200, 100, 300), np.linspace(100, 220, 300)]
    ind = indicators.compute(make_prices(closes), cfg)
    entries = signals.entry_signals(ind, cfg)
    exits = signals.exit_signals(ind, cfg)
    gc = entries.index[entries["E2"]]
    dc = exits.index[exits["X2"]]
    assert len(dc) == 1 and len(gc) == 1
    assert dc[0] < gc[0]
    assert ind.at[gc[0], "sma50"] > ind.at[gc[0], "sma200"]


def test_trend_state(cfg, v_shape):
    ind = indicators.compute(v_shape, cfg)
    state = signals.trend_state(ind)
    assert state.iloc[380] == signals.DOWNTREND
    assert state.iloc[-1] == signals.UPTREND
    assert state.iloc[:199].isna().all()


def test_monthly_trend_flip_signals(cfg):
    closes = np.r_[np.linspace(100, 200, 300), np.linspace(200, 100, 300), np.linspace(100, 220, 300)]
    ind = indicators.compute(make_prices(closes), cfg)
    e = signals.entry_signals(ind, cfg)["E1"]
    x = signals.exit_signals(ind, cfg)["X1"]
    assert e.sum() == 1 and x.sum() == 1
    assert x.idxmax() < e.idxmax()
    # E1 fires on the first trading day of a month (after the month closed)
    d = e.idxmax()
    prev = ind.index[ind.index.get_loc(d) - 1]
    assert d.month != prev.month


def test_rising_edge_cooldown():
    cond = pd.Series([0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0], dtype=bool)
    assert list(signals._rising_edge(cond).to_numpy().nonzero()[0]) == [1, 4, 9]
    assert list(signals._rising_edge(cond, cooldown=5).to_numpy().nonzero()[0]) == [1, 9]


def test_drawdown_exit_since_entry(cfg):
    closes = np.r_[np.linspace(100, 150, 300), np.linspace(150, 100, 100)]
    ind = indicators.compute(make_prices(closes), cfg)
    x3 = signals.exit_signals(ind, cfg, entry_date=ind.index[250])["X3"]
    assert x3.sum() == 1
    d = x3.idxmax()
    assert ind.at[d, "close"] <= 150 * 0.75 + 1e-9


def test_confirmed_state_ignores_short_flips(cfg, v_shape):
    ind = indicators.compute(v_shape, cfg)
    raw = signals.trend_state(ind)
    conf = signals.confirmed_state(ind, confirm=5)
    changes = signals.state_changes(ind, confirm=5).dropna()
    assert conf.iloc[-1] == raw.iloc[-1]
    assert changes.ne(changes.shift()).all()


def test_rs_top_flags(cfg):
    idx = pd.bdate_range("2015-01-01", periods=400)
    inds = {
        t: pd.DataFrame({"mom_12_1": np.full(400, m)}, index=idx)
        for t, m in {"A": 30.0, "B": 10.0, "C": -5.0}.items()
    }
    flags = signals.rs_top_flags(inds, cfg)
    assert flags["A"].iloc[-1] == 1 and flags["B"].iloc[-1] == 0 and flags["C"].iloc[-1] == 0


def test_drawdown_exit_does_not_repeat_while_hovering(cfg):
    # fall to -25%, hover around it, then drop further: only one warning
    closes = np.r_[np.full(260, 100.0), np.tile([74.0, 76.0], 30), np.full(20, 70.0)]
    ind = indicators.compute(make_prices(closes), cfg)
    x3 = signals.exit_signals(ind, cfg, entry_date=ind.index[0])["X3"]
    assert x3.sum() == 1


def test_drawdown_exit_counts_entry_price_as_high(cfg):
    closes = np.r_[np.full(260, 100.0), np.full(40, 70.0)]
    ind = indicators.compute(make_prices(closes), cfg)
    # bought at 100 on a day when the close had already dropped to 70 (no higher close since)
    x3 = signals.exit_signals(ind, cfg, entry_date=ind.index[270], entry_price=100.0)["X3"]
    assert x3.sum() == 1


def test_near_high_signal_fires_once_per_cooldown(cfg):
    # steady climb: always near the high once in an uptrend -> fires once, then waits the cooldown
    closes = np.linspace(100, 300, 500)
    ind = indicators.compute(make_prices(closes), cfg)
    e5 = signals.entry_signals(ind, cfg)["E5"]
    assert e5.sum() >= 1
    hits = np.flatnonzero(e5.to_numpy())
    assert (np.diff(hits) >= cfg["signals"]["near_high_cooldown"]).all()
    first = ind.index[hits[0]]
    assert signals.trend_state(ind)[first] == signals.UPTREND and ind.at[first, "dd_52w"] >= -5
