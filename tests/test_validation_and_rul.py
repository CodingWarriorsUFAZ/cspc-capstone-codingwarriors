"""Tests for the validation splits (no data leakage) and the EOL/RUL helpers."""

import pytest

from src.data import load_raw, select_batteries
from src.rul import observed_eol, predicted_eol, threshold_ah
from src.validation import task_a_known_battery, task_b_unseen_battery

MAIN = ["B0005", "B0006", "B0007", "B0018"]


@pytest.fixture(scope="module")
def df():
    raw = load_raw("data/raw/battery_cycle_level_dataset_CLEAN_FINAL.csv")
    return select_batteries(raw, MAIN)


def test_task_a_trains_only_on_the_past(df):
    _, predictions, _ = task_a_known_battery(df, MAIN, [0.5],
                                             model_names=["linear"])
    for battery, p in predictions.groupby("battery_id"):
        train_cycles = p.loc[p.is_train, "cycle"]
        test_cycles = p.loc[~p.is_train, "cycle"]
        assert train_cycles.max() < test_cycles.min()
        assert len(train_cycles) == round(0.5 * len(p))


def test_task_b_never_trains_on_the_test_battery(df):
    metrics, _, fits = task_b_unseen_battery(df, MAIN,
                                             model_names=["linear"])
    for _, row in metrics.iterrows():
        assert row.test_battery not in row.train_batteries.split("+")
        assert len(row.train_batteries.split("+")) == len(MAIN) - 1
    assert len(fits) == len(MAIN)


def test_models_beat_the_no_fade_baseline(df):
    # Sanity check of the whole Task B pipeline on the real data.
    metrics, _, _ = task_b_unseen_battery(df, MAIN,
                                          model_names=["exponential"])
    for battery, m in metrics.groupby("test_battery"):
        m = m.set_index("model")
        assert m.loc["exponential", "rmse_Ah"] < \
            m.loc["baseline_no_fade", "rmse_Ah"]


def test_threshold_definitions():
    assert threshold_ah("absolute", 1.4, c0=2.0) == 1.4
    assert threshold_ah("relative", 0.8, c0=2.0) == pytest.approx(1.6)
    with pytest.raises(ValueError):
        threshold_ah("weird", 1.0, c0=2.0)


def test_observed_eol_first_crossing_and_censoring():
    cycles = [1, 2, 3, 4, 5]
    capacity = [1.6, 1.5, 1.39, 1.45, 1.3]   # dips, recovers, dips again
    assert observed_eol(cycles, capacity, 1.4) == 3   # first crossing
    assert observed_eol(cycles, capacity, 1.0) is None  # never: censored


def test_predicted_eol_linear_by_hand():
    # s = 1 - 0.2 * x/100, C0 = 2 Ah.  C < 1.41 Ah  <=>  s < 0.705
    # <=> x > 147.5  ->  first integer x = 148  ->  cycle = 1 + 148 = 149
    assert predicted_eol("linear", [0.2], c0=2.0, first_cycle=1,
                         threshold=1.41) == 149


def test_predicted_eol_not_reached():
    assert predicted_eol("linear", [0.0], c0=2.0, first_cycle=1,
                         threshold=1.4) is None
