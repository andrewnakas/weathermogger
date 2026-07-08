"""SEVIR evaluation runner: standard CSI/HSS table for any forecaster.

Scores follow the EarthFormer/DiffCast protocol: contingency-table counts
are accumulated over every pixel of every output frame of every test
window, then CSI/HSS are computed from the pooled counts per threshold.

Usage:
    python -m benchmarks.sevir.eval --root data/sevir --forecaster persistence
    python -m benchmarks.sevir.eval --root data/sevir --forecaster persistence --max-windows 50
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np

from common.metrics import SEVIR_THRESHOLDS
from benchmarks.sevir import baselines
from benchmarks.sevir.dataset import SevirVilNowcast

Forecaster = Callable[[np.ndarray], np.ndarray]

FORECASTERS: dict[str, Forecaster] = {
    "persistence": baselines.persistence,
    "zeros": baselines.zeros,
}


class ThresholdScores:
    """Accumulates pooled contingency counts per threshold."""

    def __init__(self, thresholds=SEVIR_THRESHOLDS) -> None:
        self.thresholds = tuple(thresholds)
        self.counts = {t: np.zeros(4, dtype=np.int64) for t in self.thresholds}

    def update(self, pred: np.ndarray, target: np.ndarray) -> None:
        for t in self.thresholds:
            p = pred >= t
            g = target >= t
            self.counts[t] += (
                int(np.sum(p & g)),
                int(np.sum(~p & g)),
                int(np.sum(p & ~g)),
                int(np.sum(~p & ~g)),
            )

    def summary(self) -> dict:
        out: dict = {"csi": {}, "hss": {}}
        for t in self.thresholds:
            h, m, f, cn = (int(v) for v in self.counts[t])
            denom = h + m + f
            out["csi"][t] = h / denom if denom else 1.0
            hss_denom = (h + m) * (m + cn) + (h + f) * (f + cn)
            out["hss"][t] = (
                2.0 * (h * cn - f * m) / hss_denom if hss_denom else 0.0
            )
        out["csi_m"] = float(np.mean(list(out["csi"].values())))
        out["hss_m"] = float(np.mean(list(out["hss"].values())))
        return out


def evaluate(forecaster: Forecaster, dataset: SevirVilNowcast,
             max_windows: int | None = None, log_every: int = 100) -> dict:
    scores = ThresholdScores()
    n = len(dataset) if max_windows is None else min(max_windows, len(dataset))
    t0 = time.time()
    for i in range(n):
        x, y = dataset[i]
        pred = forecaster(x.astype(np.float32))
        scores.update(pred, y.astype(np.float32))
        if log_every and (i + 1) % log_every == 0:
            print(f"  {i + 1}/{n} windows ({time.time() - t0:.0f}s)")
    result = scores.summary()
    result["n_windows"] = n
    result["split_coverage"] = dataset.coverage
    return result


def format_table(result: dict) -> str:
    lines = ["thr    CSI     HSS"]
    for t in sorted(result["csi"], key=int):
        lines.append(f"{int(t):3d}  {result['csi'][t]:.4f}  {result['hss'][t]:.4f}")
    lines.append(f"CSI-M {result['csi_m']:.4f}   HSS-M {result['hss_m']:.4f}")
    lines.append(f"windows={result['n_windows']}  "
                 f"split coverage={result['split_coverage']:.1%}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("data/sevir"))
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--forecaster", default="persistence",
                    choices=sorted(FORECASTERS))
    ap.add_argument("--max-windows", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None,
                    help="write JSON results here")
    args = ap.parse_args()

    ds = SevirVilNowcast(args.root, split=args.split)
    print(f"{args.split} split: {len(ds)} windows locally, "
          f"{ds.coverage:.1%} of catalog events present")
    result = evaluate(FORECASTERS[args.forecaster], ds, args.max_windows)
    print(format_table(result))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"forecaster": args.forecaster, "split": args.split,
                   **{k: (v if not isinstance(v, dict)
                          else {str(t): s for t, s in v.items()})
                      for k, v in result.items()}}
        args.out.write_text(json.dumps(payload, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
