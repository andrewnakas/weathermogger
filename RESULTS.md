# Results ledger

Every number here states its provenance. Headline claims require the
benchmark's official scoring code; "internal" means our parity-tested
harness (`common/metrics.py` + `benchmarks/*/eval.py`).

## SEVIR — Phase 1 harness validation (2026-07-08)

Setup: internal eval, test split slice = `SEVIR_VIL_STORMEVENTS_2019_0701_1231.h5`
(541 events / 1623 windows, 11.5% of test-split catalog events; storm events
only — no RANDOMEVENTS files). 13-in/12-out VIL, EarthFormer windowing
(stride 12), pooled contingency counts.

| forecaster | CSI@16 | CSI@74 | CSI@133 | CSI@160 | CSI@181 | CSI@219 | CSI-M | HSS-M |
|---|---|---|---|---|---|---|---|---|
| persistence | 0.599 | 0.481 | 0.307 | 0.304 | 0.355 | 0.566 | **0.435** | 0.565 |
| zeros (floor) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Interpretation:
- Pipeline runs end to end on real SEVIR data; oracle forecaster scores
  CSI-M = 1.0 in unit tests; zeros floor is 0 as expected.
- CSI-M 0.435 ≫ published full-test persistence ≈ 0.26 (EarthFormer paper)
  because this slice is storm events only — the full test set is dominated
  by low-precip RANDOMEVENTS. Low-threshold CSI (0.48–0.60) is consistent
  with the storm-event persistence numbers in the original SEVIR paper.
- Exact full-test reproduction needs the two 2019 RANDOMEVENTS files
  (+33 GB): `make sevir-download-full && make sevir-eval-persistence-full`
  on a box with ≥60 GB free.

## SEVIR — Phase 2 model pipeline smoke (2026-07-08)

`MoggerNowcaster` (SimVP-style backbone + flow-matching residual head,
`benchmarks/sevir/model.py`) trained end to end on CPU as a plumbing check:
tiny config (base=8, 4x downsample, 150 backbone + 100 flow steps) on the
local slice. Backbone weighted-MSE EMA 0.26 → 0.09; checkpoint
save/resume across stages works; 4-member flow ensembles feed the
Phase-1-validated eval harness. **Smoke only — not a result** (test-split
data, guarded by an explicit `--smoke` flag; training refuses test-split
data without it).

Real training is a two-command run on the GPU box (see
`benchmarks/sevir/train.py` docstring / `make sevir-train-*`).

## ChaosBench — Phase 2 model + metric intel (2026-07-08)

`AnomalyNet` (climatology-anchored: zero-initialized head ⇒ starts exactly
at climatology skill) and `SpectralNoiseEnsembler` implemented and tested.
Measured on a synthetic red-spectrum bank with the parity-tested SpecDiv:
blurred mean 0.63 vs same-process floor 0.055; noise-injected members
0.059 — **the ensembler repairs the blur penalty to the sampling floor**,
which is the core mechanism of our "win RMSE and SpecDiv simultaneously"
strategy. Details: `plans/chaosbench.md` → "Metric intel".

## ChaosBench — Phase 1 metric parity (2026-07-08)

`common/tests/test_chaosbench_parity.py`, our numpy metrics vs. official
`chaosbench/criterion.py` on identical random 121×240 fields:

| metric | official (torch) | ours (numpy) | agreement |
|---|---|---|---|
| lat-weighted RMSE | `criterion.RMSE(lat_adjusted=True)` | `metrics.rmse(lat_deg=…)` | rel ≤ 1e-6 (their float32 weights) |
| Bias | `criterion.Bias(lat_adjusted=False)` | `metrics.bias` | rel ≤ 1e-10 |
| SpecDiv (top-10% k) | `criterion.SpectralDiv(is_train=False)` | `metrics.spec_div` | rel ≤ 1e-6 across random/blurred/smooth cases |

Real-data climatology/persistence baseline reproduction: blocked on disk
(dataset ships as one ~54 GB tarball set); exact commands in
`benchmarks/chaosbench/README.md`.

## Weather4cast — blocked on registration

Data license requires an account at https://weather4cast.net/ (user
action). No numbers yet.
