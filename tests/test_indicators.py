import numpy as np
import pandas as pd

from tests.conftest import make_prices
from tracker import indicators


def test_rsi_bounds_and_extremes():
    up = pd.Series(np.arange(1, 60, dtype=float))
    down = up[::-1].reset_index(drop=True)
    assert indicators.rsi(up).dropna().eq(100).all()
    assert indicators.rsi(down).dropna().iloc[-1] < 1
    mixed = pd.Series(100 + np.sin(np.arange(200) / 3) * 5)
    r = indicators.rsi(mixed).dropna()
    assert r.between(0, 100).all()


def test_moving_averages_and_distance(cfg, v_shape):
    ind = indicators.compute(v_shape, cfg)
    last = ind.iloc[-1]
    assert np.isclose(last["sma200"], v_shape["Close"].iloc[-200:].mean())
    assert last["pct_sma200"] > 0 and last["sma200_slope"] > 0
    assert ind["sma200"].iloc[:199].isna().all()


def test_monthly_values_only_after_month_closes(cfg, v_shape):
    ind = indicators.compute(v_shape, cfg)
    close = v_shape["Close"]
    month_ends = close.groupby(close.index.to_period("M")).tail(1).index
    for d in month_ends[3:6]:
        nxt = close.index[close.index.get_loc(d) + 1]
        # on the last day of a month, m_close still shows the previous month
        assert ind.at[d, "m_close"] != close[d]
        # on the next trading day the just-closed month is visible
        assert ind.at[nxt, "m_close"] == close[d]


def test_weekly_rsi_has_no_lookahead(cfg):
    closes = np.r_[np.full(200, 100.0), np.linspace(100, 50, 30)]
    df = make_prices(closes)
    ind = indicators.compute(df, cfg)
    # changing the last day must not change any earlier weekly RSI value
    df2 = df.copy()
    df2.iloc[-1, df2.columns.get_loc("Close")] = 500
    ind2 = indicators.compute(df2, cfg)
    pd.testing.assert_series_equal(ind["rsi_w"].iloc[:-1], ind2["rsi_w"].iloc[:-1])


def test_drawdowns_and_relative_strength(cfg, v_shape):
    bench = v_shape["Close"] * 0 + 100  # flat benchmark
    ind = indicators.compute(v_shape, cfg, bench_close=bench)
    assert np.isclose(ind["dd_ath"].min(), -50, atol=0.1)
    assert np.isclose(ind["rs_12m"].iloc[-1], ind["ret_12m"].iloc[-1])
    assert (ind["max_dd_3y"] <= 0).all()


def test_stretch_scales_with_volatility(cfg):
    rng = np.random.default_rng(0)
    calm = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.005, 600)))
    wild = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.03, 600)))
    a = indicators.compute(make_prices(calm), cfg)
    b = indicators.compute(make_prices(wild), cfg)
    # same % distance means a bigger stretch for the calm series
    ra = a["stretch"].iloc[-1] / a["pct_sma200"].iloc[-1]
    rb = b["stretch"].iloc[-1] / b["pct_sma200"].iloc[-1]
    assert ra > rb > 0


def test_sector_relative_strength(cfg, v_shape):
    sector = v_shape["Close"] * 0 + 50
    ind = indicators.compute(v_shape, cfg, sector_close=sector)
    assert np.isclose(ind["rs_sector_12m"].iloc[-1], ind["ret_12m"].iloc[-1])
