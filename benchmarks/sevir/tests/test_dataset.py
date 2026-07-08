"""SEVIR loader tests on synthetic h5 + catalog fixtures (no real data)."""

import h5py
import numpy as np
import pandas as pd
import pytest

from benchmarks.sevir import baselines
from benchmarks.sevir.dataset import (
    EVENT_FRAMES,
    INPUT_FRAMES,
    OUTPUT_FRAMES,
    SevirVilNowcast,
)
from benchmarks.sevir.eval import ThresholdScores, evaluate

SIZE = 16  # tiny spatial dims for fixtures


@pytest.fixture
def sevir_root(tmp_path):
    """Two events in a present file (one train-side, one test-side date)
    plus one test event in a missing file."""
    root = tmp_path / "sevir"
    (root / "data" / "vil" / "2019").mkdir(parents=True)

    present = "vil/2019/present.h5"
    with h5py.File(root / "data" / present, "w") as f:
        data = np.zeros((2, SIZE, SIZE, EVENT_FRAMES), dtype=np.uint8)
        # event 0: frame index encoded in pixel values for windowing checks
        data[0] = np.arange(EVENT_FRAMES, dtype=np.uint8)[None, None, :]
        f.create_dataset("vil", data=data)

    catalog = pd.DataFrame(
        {
            "id": ["S1", "S2", "S3", "R1"],
            "file_name": [present, present, "vil/2019/missing.h5", present],
            "file_index": [0, 1, 0, 0],
            "img_type": ["vil", "vil", "vil", "ir069"],
            "time_utc": [
                "2019-07-01 12:00:00",  # test
                "2019-01-15 00:00:00",  # train
                "2019-08-01 00:00:00",  # test but file missing
                "2019-07-01 12:00:00",  # wrong img_type, must be ignored
            ],
        }
    )
    catalog.to_csv(root / "CATALOG.csv", index=False)
    return root


def test_windowing_and_split(sevir_root):
    test_ds = SevirVilNowcast(sevir_root, split="test")
    train_ds = SevirVilNowcast(sevir_root, split="train")
    # 49 frames -> starts 0, 12, 24 -> 3 windows per available event
    assert len(test_ds) == 3
    assert len(train_ds) == 3
    # test split has 2 catalog events (S1, S3), only S1 on disk
    assert test_ds.coverage == pytest.approx(0.5)


def test_getitem_shapes_and_frame_alignment(sevir_root):
    ds = SevirVilNowcast(sevir_root, split="test")
    x, y = ds[0]
    assert x.shape == (INPUT_FRAMES, SIZE, SIZE)
    assert y.shape == (OUTPUT_FRAMES, SIZE, SIZE)
    # event 0 pixels encode the frame index: window 0 = frames 0..24
    assert x[0, 0, 0] == 0 and x[-1, 0, 0] == INPUT_FRAMES - 1
    assert y[0, 0, 0] == INPUT_FRAMES and y[-1, 0, 0] == 24
    # second window starts at frame 12
    x2, _ = ds[1]
    assert x2[0, 0, 0] == 12


def test_persistence_shapes(sevir_root):
    ds = SevirVilNowcast(sevir_root, split="test")
    x, y = ds[0]
    pred = baselines.persistence(x)
    assert pred.shape == y.shape
    assert np.all(pred == x[-1])


def test_evaluate_perfect_forecaster_scores_one(sevir_root):
    ds = SevirVilNowcast(sevir_root, split="test")
    # oracle: window frames are known from the pixel encoding
    windows = {0: 0, 1: 12, 2: 24}
    calls = iter(range(3))

    def oracle(x):
        start = windows[next(calls)]
        frames = np.arange(start + INPUT_FRAMES, start + INPUT_FRAMES
                           + OUTPUT_FRAMES, dtype=np.float32)
        return np.broadcast_to(frames[:, None, None],
                               (OUTPUT_FRAMES, SIZE, SIZE)).copy()

    result = evaluate(oracle, ds, log_every=0)
    assert result["csi_m"] == pytest.approx(1.0)


def test_threshold_scores_match_reference_formulas():
    rng = np.random.default_rng(5)
    pred = rng.integers(0, 255, size=(12, SIZE, SIZE)).astype(float)
    target = rng.integers(0, 255, size=(12, SIZE, SIZE)).astype(float)
    scores = ThresholdScores()
    scores.update(pred, target)
    out = scores.summary()
    from common.metrics import csi, hss
    for t in scores.thresholds:
        assert out["csi"][t] == pytest.approx(csi(pred, target, t))
        assert out["hss"][t] == pytest.approx(hss(pred, target, t))
