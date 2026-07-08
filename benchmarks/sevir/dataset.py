"""SEVIR VIL nowcasting dataset (standard EarthFormer protocol).

Task: 13 input frames (65 min) -> 12 output frames (60 min), 384x384 VIL,
uint8 0-255. Splits follow the EarthFormer convention: events up to
2019-05-31 for training, 2019-06-01 onward for test (rain + randomly
sampled events per the official catalog).

Phase 1 fills in the h5 reading + catalog split logic verified against the
earthformer reference loader; kept as a documented skeleton in Phase 0 so
the interface is fixed for the training harness.
"""

from __future__ import annotations

from pathlib import Path

INPUT_FRAMES = 13
OUTPUT_FRAMES = 12
FRAME_MINUTES = 5
IMG_SIZE = 384

TRAIN_TEST_SPLIT_DATE = "2019-06-01"


class SevirVilNowcast:
    """Iterates (x, y) pairs: x [13, 384, 384], y [12, 384, 384], uint8.

    Parameters
    ----------
    root: directory produced by download_sevir.py (contains CATALOG.csv
        and data/vil/<year>/*.h5).
    split: "train" or "test" per TRAIN_TEST_SPLIT_DATE.
    """

    def __init__(self, root: Path | str, split: str = "train") -> None:
        self.root = Path(root)
        if split not in ("train", "test"):
            raise ValueError(f"unknown split: {split}")
        self.split = split
        catalog = self.root / "CATALOG.csv"
        if not catalog.exists():
            raise FileNotFoundError(
                f"{catalog} not found - run benchmarks/sevir/download_sevir.py"
            )
        raise NotImplementedError(
            "Phase 1: catalog parsing + h5 windowing, parity-checked against "
            "the earthformer reference loader"
        )
