# ChaosBench workspace

Battle plan: [`plans/chaosbench.md`](../../plans/chaosbench.md).

## Setup (Phase 1)

We evaluate exclusively with the official ChaosBench code so numbers are
directly comparable to the paper (arXiv:2402.00712):

```
git clone https://github.com/leap-stc/ChaosBench third_party/ChaosBench
# follow its data download scripts (ERA5/LRA5/ORAS5 at 1.4°, ~few hundred GB)
```

Phase 1 deliverable: run the official eval on **climatology** and
**persistence** and match the paper's baseline tables exactly — that
validates our data plumbing before any model work.

Phase 2 deliverable: climatology-anchored anomaly model (see battle plan),
scored with `ChaosBench`'s eval on RMSE/ACC/SpecDiv, targeting: beat
climatology RMSE at 15–30 day leads while keeping SpecDiv at
climatology level.

Our internal iteration metrics (`common/metrics.py`: rmse, acc, spec_div)
are parity-tested but never the source of headline claims.
