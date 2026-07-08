"""Parity tests for common.metrics against hand-computed values.

Every expected value below is derived by hand (or closed form) so a passing
suite means the implementations match the metric definitions used by the
official SEVIR/ChaosBench evaluation code.
"""

import numpy as np
import pytest

from common.metrics import (
    acc,
    bias,
    contingency_table,
    crps_ensemble,
    csi,
    csi_m,
    hss,
    latitude_weights,
    pooled_max,
    rmse,
    spec_div,
)


# --- contingency / CSI / HSS ------------------------------------------------

def test_contingency_table_hand_computed():
    #        pred: 1 1 0 0      target: 1 0 1 0
    pred = np.array([5.0, 5.0, 0.0, 0.0])
    target = np.array([5.0, 0.0, 5.0, 0.0])
    h, m, f, cn = contingency_table(pred, target, threshold=1.0)
    assert (h, m, f, cn) == (1, 1, 1, 1)


def test_csi_hand_computed():
    # hits=2, misses=1, false_alarms=1 -> CSI = 2/4 = 0.5
    pred = np.array([9.0, 9.0, 9.0, 0.0, 0.0])
    target = np.array([9.0, 9.0, 0.0, 9.0, 0.0])
    assert csi(pred, target, threshold=1.0) == pytest.approx(0.5)


def test_csi_perfect_and_vacuous():
    x = np.array([3.0, 0.0, 3.0])
    assert csi(x, x, threshold=1.0) == pytest.approx(1.0)
    zeros = np.zeros(4)
    assert csi(zeros, zeros, threshold=1.0) == pytest.approx(1.0)


def test_csi_m_is_mean_over_thresholds():
    pred = np.full((4,), 100.0)
    target = np.full((4,), 100.0)
    # Perfect at thresholds <= 100 (all events, all hit -> 1.0) and vacuous
    # at thresholds > 100 (no events, none predicted -> 1.0).
    assert csi_m(pred, target) == pytest.approx(1.0)


def test_hss_hand_computed():
    # Table: a=hits=2, b=false=1, c=misses=1, d=correct neg=4
    # HSS = 2(ad-bc)/[(a+c)(c+d)+(a+b)(b+d)]
    #     = 2(8-1)/[(3)(5)+(3)(5)] = 14/30
    pred = np.array([9, 9, 9, 0, 0, 0, 0, 0], dtype=float)
    target = np.array([9, 9, 0, 9, 0, 0, 0, 0], dtype=float)
    assert hss(pred, target, threshold=1.0) == pytest.approx(14.0 / 30.0)


def test_hss_perfect_is_one_random_is_zero():
    pred = np.array([9, 9, 0, 0], dtype=float)
    assert hss(pred, pred, threshold=1.0) == pytest.approx(1.0)
    # Independence: a=1,b=1,c=1,d=1 -> ad-bc=0 -> HSS=0
    target = np.array([9, 0, 9, 0], dtype=float)
    assert hss(pred, target, threshold=1.0) == pytest.approx(0.0)


def test_pooled_max():
    x = np.arange(16, dtype=float).reshape(4, 4)
    out = pooled_max(x, 2)
    assert out.shape == (2, 2)
    np.testing.assert_array_equal(out, [[5.0, 7.0], [13.0, 15.0]])
    with pytest.raises(ValueError):
        pooled_max(np.zeros((5, 4)), 2)


# --- CRPS --------------------------------------------------------------------

def test_crps_single_member_is_mae():
    fc = np.array([[1.0, 2.0]])  # m=1
    y = np.array([0.0, 4.0])
    assert crps_ensemble(fc, y) == pytest.approx(1.5)


def test_crps_two_members_hand_computed():
    # Two members {0, 2}. Closed form for the fair estimator with m=2:
    # CRPS = (|x1-y| + |x2-y|)/2 - |x1-x2|/2, which is 0 for any y inside
    # [x1, x2] and (dist outside the range) beyond it.
    fc = np.array([[0.0], [2.0]])
    assert crps_ensemble(fc, np.array([0.0])) == pytest.approx(0.0)
    assert crps_ensemble(fc, np.array([2.0])) == pytest.approx(0.0)
    # y=4: E|X-y| = (4+2)/2 = 3, spread term |0-2|/2 = 1 -> CRPS = 2
    assert crps_ensemble(fc, np.array([4.0])) == pytest.approx(2.0)


def test_crps_deterministic_perfect_is_zero():
    y = np.random.default_rng(0).normal(size=(8, 8))
    fc = np.stack([y, y, y])
    assert crps_ensemble(fc, y) == pytest.approx(0.0)


def test_crps_matches_closed_form_gaussian_sampling():
    # For a big iid sample from N(0,1) and y=0, fair-CRPS -> analytic CRPS of
    # N(0,1) at 0: sigma*(z(2*Phi(z)-1)+2*phi(z)-1/sqrt(pi)) with z=0
    # = 2*phi(0) - 1/sqrt(pi) = sqrt(2/pi) - 1/sqrt(pi) ~= 0.23370
    rng = np.random.default_rng(42)
    fc = rng.normal(size=(4000, 1))
    y = np.array([0.0])
    expected = np.sqrt(2.0 / np.pi) - 1.0 / np.sqrt(np.pi)
    assert crps_ensemble(fc, y) == pytest.approx(expected, abs=5e-3)


# --- RMSE / bias / ACC --------------------------------------------------------

def test_rmse_hand_computed():
    pred = np.array([[1.0, 2.0], [3.0, 4.0]])
    target = np.zeros((2, 2))
    assert rmse(pred, target) == pytest.approx(np.sqrt(30.0 / 4.0))


def test_latitude_weights_normalized():
    lat = np.array([-60.0, 0.0, 60.0])
    w = latitude_weights(lat)
    assert w.mean() == pytest.approx(1.0)
    assert w[1] > w[0] == pytest.approx(w[2])


def test_rmse_lat_weighted_hand_computed():
    # 2 rows: lat 0 (weight w0) and lat 60 (weight w1), errors 1 and 2.
    lat = np.array([0.0, 60.0])
    w = latitude_weights(lat)
    pred = np.array([[1.0, 1.0], [2.0, 2.0]])
    target = np.zeros((2, 2))
    expected = np.sqrt((w[0] * 1.0 + w[1] * 4.0) / 2.0)
    assert rmse(pred, target, lat_deg=lat) == pytest.approx(expected)


def test_bias():
    assert bias(np.array([2.0, 4.0]), np.array([1.0, 1.0])) == pytest.approx(2.0)


def test_acc_perfect_and_anticorrelated():
    clim = np.zeros((3, 3))
    target = np.random.default_rng(1).normal(size=(3, 3))
    assert acc(target, target, clim) == pytest.approx(1.0)
    assert acc(-target, target, clim) == pytest.approx(-1.0)


# --- SpecDiv -------------------------------------------------------------------

def test_spec_div_identical_fields_is_zero():
    x = np.random.default_rng(2).normal(size=(32, 32))
    assert spec_div(x, x) == pytest.approx(0.0, abs=1e-9)


def test_spec_div_penalizes_blurring():
    rng = np.random.default_rng(3)
    target = rng.normal(size=(64, 64))
    # Blur by heavy local averaging -> removes high-wavenumber power.
    k = np.ones((5, 5)) / 25.0
    from numpy.lib.stride_tricks import sliding_window_view
    padded = np.pad(target, 2, mode="wrap")
    blurred = (sliding_window_view(padded, (5, 5)) * k).sum(axis=(-2, -1))
    sharp_score = spec_div(target + 0.01 * rng.normal(size=(64, 64)), target)
    blurred_score = spec_div(blurred, target)
    assert blurred_score > sharp_score
    assert blurred_score > 0.1
