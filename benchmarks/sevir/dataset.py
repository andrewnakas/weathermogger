"""SEVIR VIL nowcasting dataset (standard EarthFormer protocol).

Task: 13 input frames (65 min) -> 12 output frames (60 min), 384x384 VIL,
uint8 0-255. Events are 49 frames (4 h at 5 min); following the EarthFormer
"sequent" sampling, each event yields windows of 25 frames at stride 12
(start indices 0, 12, 24). Split: events before 2019-06-01 are train,
2019-06-01 onward are test.

The loader indexes whatever subset of the official h5 files is present under
``root`` (a slice is enough for harness validation); ``coverage`` reports how
much of the catalog split is available locally.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

INPUT_FRAMES = 13
OUTPUT_FRAMES = 12
WINDOW = INPUT_FRAMES + OUTPUT_FRAMES  # 25
STRIDE = 12
EVENT_FRAMES = 49
FRAME_MINUTES = 5
IMG_SIZE = 384

TRAIN_TEST_SPLIT_DATE = "2019-06-01"


@dataclass(frozen=True)
class _Window:
    h5_path: Path
    file_index: int
    start: int
    event_id: str


class SevirVilNowcast:
    """Yields (x, y) pairs: x [13, H, W], y [12, H, W], uint8 numpy arrays."""

    def __init__(self, root: Path | str, split: str = "train") -> None:
        if split not in ("train", "test"):
            raise ValueError(f"unknown split: {split}")
        self.root = Path(root)
        self.split = split

        catalog_path = self.root / "CATALOG.csv"
        if not catalog_path.exists():
            raise FileNotFoundError(
                f"{catalog_path} not found - run benchmarks/sevir/download_sevir.py"
            )
        cat = pd.read_csv(catalog_path, low_memory=False)
        cat = cat[cat.img_type == "vil"].copy()
        cat["time_utc"] = pd.to_datetime(cat.time_utc)

        is_test = cat.time_utc >= pd.Timestamp(TRAIN_TEST_SPLIT_DATE)
        cat = cat[is_test] if split == "test" else cat[~is_test]
        self._catalog_events = len(cat)

        self.windows: list[_Window] = []
        self._files_present: set[str] = set()
        self._handles: dict[Path, h5py.File] = {}
        for file_name, group in cat.groupby("file_name"):
            h5_path = self.root / "data" / file_name
            if not h5_path.exists():
                continue
            self._files_present.add(str(file_name))
            n_frames = self._n_frames(h5_path)
            starts = range(0, n_frames - WINDOW + 1, STRIDE)
            for row in group.itertuples():
                for start in starts:
                    self.windows.append(
                        _Window(h5_path, int(row.file_index), start, str(row.id))
                    )
        self.windows.sort(key=lambda w: (str(w.h5_path), w.file_index, w.start))

    def _n_frames(self, h5_path: Path) -> int:
        with h5py.File(h5_path, "r") as f:
            return f["vil"].shape[-1]

    @property
    def coverage(self) -> float:
        """Fraction of this split's catalog events available locally."""
        if self._catalog_events == 0:
            return 0.0
        local_events = len({(w.h5_path, w.file_index) for w in self.windows})
        return local_events / self._catalog_events

    def __len__(self) -> int:
        return len(self.windows)

    def _handle(self, path: Path) -> h5py.File:
        if path not in self._handles:
            self._handles[path] = h5py.File(path, "r")
        return self._handles[path]

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        w = self.windows[idx]
        vil = self._handle(w.h5_path)["vil"]
        seq = vil[w.file_index, :, :, w.start:w.start + WINDOW]  # [H, W, 25]
        seq = np.moveaxis(seq, -1, 0)  # [25, H, W]
        return seq[:INPUT_FRAMES], seq[INPUT_FRAMES:]

    def close(self) -> None:
        for f in self._handles.values():
            f.close()
        self._handles.clear()
