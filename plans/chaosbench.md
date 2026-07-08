# Battle plan: ChaosBench S2S

**Task**: forecast 60 channels (ERA5 atmosphere + LRA5 land + ORAS5 ocean +
sea ice) at 1.4°, lead times 1–44 days; headline variables t850, z500, q700
at S2S leads (15–44 days). Official eval: github.com/leap-stc/ChaosBench.

## The bar (from the ChaosBench paper, arXiv:2402.00712)

- All published data-driven models (PanguWeather, GraphCast, FourCastNetV2,
  ViT/ClimaX variants) **converge to or below climatology skill** by S2S
  leads on RMSE/ACC, and score *worse* than climatology on SpecDiv because
  autoregressive rollout blurs fine scales.
- Physics ensembles (ECMWF S2S especially) beat climatology modestly on
  RMSE at 15–30 days but also blur (poor SpecDiv).
- **Nobody wins RMSE and SpecDiv simultaneously.** That's the opening.

## Our angle

Anchor on climatology and only predict what is predictable:

1. **Decompose**: prediction = daily climatology (45-yr, day-of-year,
   harmonically smoothed) + learned anomaly.
2. **Anomaly model driven by slow components**: ChaosBench uniquely ships
   ocean (ORAS5), sea-ice, and land (LRA5) channels — encode them (plus
   ENSO/MJO-band indices derived from them) as conditioning; the atmosphere
   head predicts *time-mean anomalies over lead windows* (weeks 3–4, 5–6)
   rather than daily states, which is where S2S skill actually lives.
3. **Spectral fidelity**: generate members whose power spectra match
   climatology's by construction (spectral-noise injection consistent with
   the anomaly variance), so SpecDiv ≈ climatology's (near-optimal) while
   the conditioned mean beats climatology RMSE at 15–30 days.
4. Ensemble output → RMSE on ensemble mean, SpecDiv on members.

Even a few % RMSE improvement over climatology at weeks 3–4 with
climatology-level SpecDiv beats every published entry on the benchmark's
own joint criteria.

## Execution

- Phase 0 (done here): eval wrapper plan (`benchmarks/chaosbench/`), SpecDiv
  implemented in `common/metrics.py` and parity-tested; data via the
  official `ChaosBench` download scripts (~few hundred GB at 1.4°).
- Phase 1: run official eval on climatology + persistence to reproduce the
  paper's baseline numbers exactly.
- Phase 2: anomaly model (compact — this is a low-dimensional signal
  problem, not a big-model problem; single GPU likely sufficient).

## Risks

- S2S signal is genuinely weak; guard against overfitting the 2022–2023 test
  years — use strict walk-forward validation on 1979–2021.
- Must use the official eval code for all claims (metrics defined there).
