"""Numpy reference implementations of the metrics used across our three
target benchmarks (SEVIR, ChaosBench, Weather4cast).

These are the *internal* implementations used during training/validation.
Ground rule: all headline numbers are produced by each benchmark's official
scoring code; these implementations exist to iterate fast and are
parity-tested against hand-computed values in common/tests/test_metrics.py.

Conventions
-----------
- Fields are numpy arrays. Spatial dims are the trailing dims.
- Ensemble metrics take the ensemble as the leading dim of ``forecasts``.
"""

from __future__ import annotations

import numpy as np

# SEVIR VIL thresholds (pixel values 0-255) used for CSI/HSS in the standard
# EarthFormer/DiffCast/FlowCast evaluation protocol.
SEVIR_THRESHOLDS = (16, 74, 133, 160, 181, 219)


# ---------------------------------------------------------------------------
# Categorical scores (SEVIR / Weather4cast)
# ---------------------------------------------------------------------------

def contingency_table(pred: np.ndarray, target: np.ndarray, threshold: float):
    """Hits, misses, false alarms, correct negatives at ``threshold``."""
    p = pred >= threshold
    t = target >= threshold
    hits = np.sum(p & t)
    misses = np.sum(~p & t)
    false_alarms = np.sum(p & ~t)
    correct_negatives = np.sum(~p & ~t)
    return hits, misses, false_alarms, correct_negatives


def csi(pred: np.ndarray, target: np.ndarray, threshold: float) -> float:
    """Critical Success Index: hits / (hits + misses + false_alarms).

    Returns 1.0 when the event never occurs and is never predicted
    (the vacuous-perfection convention used by the SEVIR eval code).
    """
    h, m, f, _ = contingency_table(pred, target, threshold)
    denom = h + m + f
    if denom == 0:
        return 1.0
    return float(h / denom)


def csi_m(pred: np.ndarray, target: np.ndarray,
          thresholds=SEVIR_THRESHOLDS) -> float:
    """Mean CSI over thresholds (SEVIR headline metric)."""
    return float(np.mean([csi(pred, target, t) for t in thresholds]))


def hss(pred: np.ndarray, target: np.ndarray, threshold: float) -> float:
    """Heidke Skill Score from the 2x2 contingency table.

    HSS = 2(ad - bc) / [(a+c)(c+d) + (a+b)(b+d)]
    with a=hits, b=false alarms, c=misses, d=correct negatives.
    Returns 0.0 for a degenerate table (no skill measurable).
    """
    a, c, b, d = contingency_table(pred, target, threshold)
    denom = (a + c) * (c + d) + (a + b) * (b + d)
    if denom == 0:
        return 0.0
    return float(2.0 * (a * d - b * c) / denom)


def hss_m(pred: np.ndarray, target: np.ndarray,
          thresholds=SEVIR_THRESHOLDS) -> float:
    return float(np.mean([hss(pred, target, t) for t in thresholds]))


def pooled_max(field: np.ndarray, pool: int) -> np.ndarray:
    """Non-overlapping max-pool over the trailing two dims (for pooled CSI,
    e.g. CSI-M-P16 protocols). Trailing dims must be divisible by ``pool``."""
    if pool == 1:
        return field
    *lead, h, w = field.shape
    if h % pool or w % pool:
        raise ValueError(f"spatial dims {(h, w)} not divisible by pool={pool}")
    x = field.reshape(*lead, h // pool, pool, w // pool, pool)
    return x.max(axis=(-3, -1))


# ---------------------------------------------------------------------------
# Probabilistic scores
# ---------------------------------------------------------------------------

def crps_ensemble(forecasts: np.ndarray, target: np.ndarray) -> float:
    """CRPS from an m-member ensemble, averaged over all target points.

    Fair (unbiased) estimator:
        CRPS = E|X - y| - (1 / (2 m (m-1))) * sum_{i,j} |X_i - X_j|
    matching properscoring/xskillscore with the fair correction. Falls back
    to the biased 1/(2 m^2) form when m == 1 (second term = 0).
    """
    forecasts = np.asarray(forecasts, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    m = forecasts.shape[0]
    e_xy = np.mean(np.abs(forecasts - target[None, ...]), axis=0)
    if m > 1:
        diffs = np.abs(forecasts[:, None, ...] - forecasts[None, :, ...])
        e_xx = np.sum(diffs, axis=(0, 1)) / (2.0 * m * (m - 1))
    else:
        e_xx = 0.0
    return float(np.mean(e_xy - e_xx))


# ---------------------------------------------------------------------------
# Continuous scores (ChaosBench / WeatherBench-style)
# ---------------------------------------------------------------------------

def latitude_weights(lat_deg: np.ndarray) -> np.ndarray:
    """cos(lat) weights normalized to mean 1 (WeatherBench convention)."""
    w = np.cos(np.deg2rad(lat_deg))
    return w / w.mean()


def rmse(pred: np.ndarray, target: np.ndarray,
         lat_deg: np.ndarray | None = None) -> float:
    """RMSE, optionally latitude-weighted. ``lat_deg`` corresponds to the
    second-to-last axis (rows) of the fields."""
    se = (pred - target) ** 2
    if lat_deg is not None:
        w = latitude_weights(np.asarray(lat_deg, dtype=np.float64))
        se = se * w[..., :, None]
    return float(np.sqrt(np.mean(se)))


def bias(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(pred - target))


def acc(pred: np.ndarray, target: np.ndarray,
        climatology: np.ndarray) -> float:
    """Anomaly Correlation Coefficient w.r.t. a climatology field."""
    pa = (pred - climatology).ravel()
    ta = (target - climatology).ravel()
    denom = np.sqrt(np.sum(pa ** 2) * np.sum(ta ** 2))
    if denom == 0:
        return 0.0
    return float(np.sum(pa * ta) / denom)


# ---------------------------------------------------------------------------
# Spectral divergence (ChaosBench SpecDiv)
# ---------------------------------------------------------------------------

def _binned_power_spectrum(field: np.ndarray, percentile: float):
    """Isotropic power spectrum binned exactly like ChaosBench's
    ``SpectralDiv`` in validation mode: radial wavenumber k from fftfreq
    grids, unit-width bins on [0.5, k_max], then the top-(1-percentile)
    fraction of bins. Empty bins yield NaN (ignored downstream), matching
    the reference torch implementation."""
    nx, ny = field.shape
    kx = np.fft.fftfreq(nx) * nx
    ky = np.fft.fftfreq(ny) * ny
    kxg, kyg = np.meshgrid(kx, ky, indexing="ij")
    k = np.sqrt(kxg ** 2 + kyg ** 2).ravel()
    k_low, k_upp = 0.5, k.max()
    n_bin = np.arange(k_low, k.max(), 1).size

    power = np.abs(np.fft.fft2(field)) ** 2
    weighted, _ = np.histogram(k, bins=n_bin, range=(k_low, k_upp),
                               weights=power.ravel())
    counts, _ = np.histogram(k, bins=n_bin, range=(k_low, k_upp))
    with np.errstate(invalid="ignore", divide="ignore"):
        s_k = weighted / counts
    return s_k[int(n_bin * percentile):]


def spec_div(pred: np.ndarray, target: np.ndarray,
             percentile: float = 0.9) -> float:
    """Spectral divergence, numpy port of ChaosBench's official
    ``SpectralDiv`` (validation mode, default top-10% wavenumbers):
    KL(target || pred) between the normalized high-wavenumber power
    spectra. 0 iff the spectra match; large when the prediction is blurred
    (missing high-wavenumber power). Parity-tested against the reference
    torch implementation in common/tests/test_chaosbench_parity.py."""
    s_pred = _binned_power_spectrum(np.asarray(pred, dtype=np.float64),
                                    percentile)
    s_true = _binned_power_spectrum(np.asarray(target, dtype=np.float64),
                                    percentile)
    p = s_pred / np.nansum(s_pred)
    q = s_true / np.nansum(s_true)
    with np.errstate(invalid="ignore", divide="ignore"):
        terms = q * np.log(np.maximum(q / p, 1e-9))
    return float(np.nansum(terms))
