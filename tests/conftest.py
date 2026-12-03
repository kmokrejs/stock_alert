import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tracker.data import load_config  # noqa: E402


@pytest.fixture
def cfg():
    return load_config()


def make_prices(closes) -> pd.DataFrame:
    closes = np.asarray(closes, dtype=float)
    idx = pd.bdate_range("2015-01-01", periods=len(closes))
    return pd.DataFrame({"Open": closes, "High": closes * 1.01, "Low": closes * 0.99,
                         "Close": closes, "Volume": 1e6}, index=idx)


@pytest.fixture
def v_shape():
    """400 days of decline from 200 to 100, then 400 days of recovery to 260."""
    return make_prices(np.r_[np.linspace(200, 100, 400), np.linspace(100, 260, 400)])
