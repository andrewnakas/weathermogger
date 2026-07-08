"""Numerical parity between common.metrics and the OFFICIAL ChaosBench
metric implementations (third_party/ChaosBench/chaosbench/criterion.py) on
identical random inputs.

This is the ground-rule check: our fast numpy metrics may drive training,
but they must agree with the official eval code. Skipped automatically when
torch or the third_party clone is absent (CI without heavy deps).

Setup: git clone https://github.com/leap-stc/ChaosBench third_party/ChaosBench
       pip install torch torchist xskillscore
"""

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parents[2]
CHAOSBENCH = REPO_ROOT / "third_party" / "ChaosBench"
if not CHAOSBENCH.exists():
    pytest.skip("third_party/ChaosBench not cloned", allow_module_level=True)
sys.path.insert(0, str(CHAOSBENCH))

criterion = pytest.importorskip("chaosbench.criterion")

from common.metrics import rmse, bias, spec_div  # noqa: E402

# ChaosBench grid: 1.5-degree, 121 x 240
LATS = np.arange(90, -91.5, -1.5)
SHAPE = (121, 240)
RNG = np.random.default_rng(7)


def _torch(x: np.ndarray) -> "torch.Tensor":
    # Official criteria expect a leading batch dim.
    return torch.from_numpy(x[None, ...].astype(np.float64))


def test_rmse_matches_official_lat_weighted():
    pred = RNG.normal(size=SHAPE)
    target = RNG.normal(size=SHAPE)
    official = criterion.RMSE(lat_adjusted=True)(
        _torch(pred), _torch(target)).item()
    ours = rmse(pred, target, lat_deg=LATS)
    # official code builds latitude weights in float32 -> ~1e-7 rel noise
    assert ours == pytest.approx(official, rel=1e-6)


def test_bias_matches_official_unweighted():
    pred = RNG.normal(size=SHAPE)
    target = RNG.normal(size=SHAPE)
    official = criterion.Bias(lat_adjusted=False)(
        _torch(pred), _torch(target)).item()
    assert bias(pred, target) == pytest.approx(official, rel=1e-10)


@pytest.mark.parametrize("case", ["random", "blurred", "smooth_vs_rough"])
def test_spec_div_matches_official(case):
    target = RNG.normal(size=SHAPE)
    if case == "random":
        pred = RNG.normal(size=SHAPE)
    elif case == "blurred":
        # crude blur: average of rolled copies -> kills high wavenumbers
        pred = np.mean([np.roll(np.roll(target, i, 0), j, 1)
                        for i in (-1, 0, 1) for j in (-1, 0, 1)], axis=0)
    else:
        x = np.linspace(0, 4 * np.pi, SHAPE[1])
        y = np.linspace(0, 2 * np.pi, SHAPE[0])
        pred = np.sin(y)[:, None] * np.cos(x)[None, :]

    official_metric = criterion.SpectralDiv(percentile=0.9,
                                            input_shape=SHAPE,
                                            is_train=False)
    official = official_metric(_torch(pred), _torch(target)).item()
    ours = spec_div(pred, target, percentile=0.9)
    assert ours == pytest.approx(official, rel=1e-6, abs=1e-9)
    if case == "blurred":
        assert ours > 0.01  # blur must be punished
