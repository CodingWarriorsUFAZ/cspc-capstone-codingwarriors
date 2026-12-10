"""Tests for RMSE, MAE and R^2 (src/metrics.py), checked by hand."""

import numpy as np
import pytest

from src.metrics import mae, r2, rmse


def test_perfect_prediction():
    y = [1.0, 2.0, 3.0]
    assert rmse(y, y) == 0.0
    assert mae(y, y) == 0.0
    assert r2(y, y) == 1.0


def test_hand_computed_example():
    y_true = [1.0, 2.0, 3.0]
    y_pred = [1.0, 2.0, 4.0]       # one error of size 1
    assert rmse(y_true, y_pred) == pytest.approx(np.sqrt(1 / 3))
    assert mae(y_true, y_pred) == pytest.approx(1 / 3)
    # SS_res = 1, SS_tot = 2  ->  R^2 = 1 - 1/2
    assert r2(y_true, y_pred) == pytest.approx(0.5)


def test_r2_can_be_negative():
    # Predicting worse than the mean gives R^2 < 0.
    assert r2([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) < 0


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        rmse([1.0, 2.0], [1.0])
