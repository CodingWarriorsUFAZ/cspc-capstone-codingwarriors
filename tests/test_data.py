"""Tests for loading and selecting the data (src/data.py)."""

import numpy as np
import pandas as pd
import pytest

from src.data import (REQUIRED_COLUMNS, battery_arrays, load_raw,
                      quality_table, select_batteries)

RAW = "data/raw/battery_cycle_level_dataset_CLEAN_FINAL.csv"
MAIN = ["B0005", "B0006", "B0007", "B0018"]


@pytest.fixture(scope="module")
def raw():
    return load_raw(RAW)


def test_raw_file_structure(raw):
    assert list(raw.columns) == REQUIRED_COLUMNS
    assert len(raw) == 1415
    assert raw["battery_id"].nunique() == 34


def test_soh_column_is_capacity_over_first_capacity(raw):
    # The README claims this; the test proves it on the real file.
    first = raw.groupby("battery_id")["capacity"].transform("first")
    assert np.allclose(raw["soh"], raw["capacity"] / first)


def test_rul_column_counts_to_end_of_test(raw):
    # 'rul' = last cycle - cycle, NOT cycles to an EOL threshold.
    last = raw.groupby("battery_id")["cycle"].transform("max")
    assert (raw["rul"] == last - raw["cycle"]).all()


def test_main_batteries_have_no_gaps(raw):
    q = quality_table(raw).set_index("battery_id")
    assert (q.loc[MAIN, "n_gaps"] == 0).all()


def test_select_adds_x_starting_at_zero(raw):
    df = select_batteries(raw, MAIN)
    assert set(df["battery_id"]) == set(MAIN)
    for battery in MAIN:
        cycle, x, soh, cap, c0 = battery_arrays(df, battery)
        assert x[0] == 0 and np.all(np.diff(x) == 1)
        assert soh[0] == pytest.approx(1.0)
        assert c0 == pytest.approx(cap[0])


def test_unknown_battery_raises(raw):
    with pytest.raises(ValueError):
        select_batteries(raw, ["B9999"])


def test_missing_column_raises(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"battery_id": ["B1"], "cycle": [1]}).to_csv(bad, index=False)
    with pytest.raises(ValueError):
        load_raw(bad)


def test_duplicate_cycles_raise(tmp_path, raw):
    dup = pd.concat([raw.head(3), raw.head(1)])
    path = tmp_path / "dup.csv"
    dup.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_raw(path)
