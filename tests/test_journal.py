import numpy as np
import pandas as pd

from tests.conftest import make_prices
from tracker import indicators, journal, signals


def _setup(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(journal, "SIGNALS_CSV", tmp_path / "signals.csv")
    cfg["journal"]["start"] = "2015-01-01"
    closes = np.r_[np.linspace(100, 200, 300), np.linspace(200, 100, 300), np.linspace(100, 220, 300)]
    ind = indicators.compute(make_prices(closes), cfg, make_prices(closes)["Close"])
    inds = {"AAA": ind}
    entries = {"AAA": signals.entry_signals(ind, cfg)}
    return inds, entries


def test_refresh_is_idempotent_and_marks_new_rows(cfg, tmp_path, monkeypatch):
    inds, entries = _setup(cfg, tmp_path, monkeypatch)
    bench = inds["AAA"]["close"]
    empty = pd.DataFrame(columns=journal.HOLDING_COLS)
    ev = journal.collect_events(inds, entries, empty, cfg)
    assert len(ev) > 0

    # first run back-fills: nothing is "new"
    j1 = journal.update(ev.iloc[:-2], inds, bench, cfg)
    assert not j1["is_new"].any()
    # later run adds exactly the two missing events
    j2 = journal.update(ev, inds, bench, cfg)
    assert j2["is_new"].sum() == 2 and len(j2) == len(ev)
    # running again adds nothing and creates no duplicates
    j3 = journal.update(ev, inds, bench, cfg)
    assert not j3["is_new"].any() and len(j3) == len(ev)
    saved = pd.read_csv(journal.SIGNALS_CSV)
    assert not saved.duplicated(["date", "ticker", "code"]).any()


def test_exit_warnings_only_after_entry(cfg, tmp_path, monkeypatch):
    inds, entries = _setup(cfg, tmp_path, monkeypatch)
    entry_date = inds["AAA"].index[350]
    holdings = pd.DataFrame({"ticker": ["AAA"], "entry_date": [entry_date],
                             "entry_price": [np.nan], "notes": [""]})
    ev = journal.collect_events(inds, entries, holdings, cfg)
    exits = ev[ev.kind == "exit"]
    assert len(exits) > 0 and (exits.date > entry_date).all()


def test_newly_enabled_entry_signal_is_backfilled_not_new(cfg, tmp_path, monkeypatch):
    inds, entries = _setup(cfg, tmp_path, monkeypatch)
    bench = inds["AAA"]["close"]
    empty = pd.DataFrame(columns=journal.HOLDING_COLS)
    ev = journal.collect_events(inds, entries, empty, cfg)
    first_code = ev[ev.kind == "entry"].code.iloc[0]
    journal.update(ev[ev.code != first_code], inds, bench, cfg)
    j = journal.update(ev, inds, bench, cfg)
    added = j[j.code == first_code]
    assert len(added) > 0 and not added["is_new"].any()
    assert (added["first_seen"] == pd.to_datetime(added["date"]).dt.strftime("%Y-%m-%d")).all()
