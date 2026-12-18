"""
Test utility functions in :mod:`tams.util`.
"""

import numpy as np
import pandas as pd
import pytest

import tams


def test_the_unique():
    assert tams.util.the_unique(pd.Series([42])) == 42
    assert tams.util.the_unique(pd.Series(["a", "a", "a"])) == "a"
    assert tams.util.the_unique(pd.Index([3, 3])) == 3
    assert tams.util.the_unique(pd.Series(["MCC", "MCC"], dtype="category")) == "MCC"
    assert np.isnan(tams.util.the_unique(pd.Series([np.nan, np.nan])))

    # dropna
    s_with_null = pd.Series([1.0, np.nan, 1.0])
    with pytest.raises(ValueError, match="expected 1 unique value, got 2"):
        tams.util.the_unique(s_with_null)
    assert tams.util.the_unique(s_with_null, dropna=True) == 1.0

    # empty / all-null with dropna
    with pytest.raises(ValueError, match=r"expected 1 unique value, got 0 \(empty\)"):
        tams.util.the_unique(pd.Series([], dtype=float))
    with pytest.raises(
        ValueError,
        match=r"expected 1 unique value, got 0 \(empty after dropping nulls\)",
    ):
        tams.util.the_unique(pd.Series([np.nan, np.nan]), dropna=True)

    # truncation for many unique values
    with pytest.raises(ValueError, match=r"expected 1 unique value, got 10: \[0, 1, 2\]\.\.\."):
        tams.util.the_unique(pd.Series(range(10)))

    # works in groupby.agg with dropna kwarg
    df = pd.DataFrame({"g": [0, 0, 1, 1], "v": [10.0, np.nan, 20.0, 20.0]})
    res = df.groupby("g")["v"].agg(tams.util.the_unique, dropna=True)
    assert res.tolist() == [10.0, 20.0]


def test_top_level_plot_tracked_deprecated(mocker):
    spy = mocker.patch("tams.util.plot_tracked", return_value="sentinel")
    with pytest.warns(
        FutureWarning,
        match=r"`tams\.plot_tracked` is deprecated.*Use `tams\.util\.plot_tracked` instead",
    ):
        out = tams.plot_tracked("dummy", label="none")
    assert out == "sentinel"
    spy.assert_called_once_with("dummy", label="none")
