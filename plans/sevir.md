# Battle plan: SEVIR nowcasting

**Task**: VIL nowcasting — 13 input frames (65 min) → 12 output frames
(60 min), 384×384 at 1 km, 5-min cadence. Standard EarthFormer split.

## Numbers to beat

The bar is the FlowCast paper's reported table (arXiv:2511.09731) — highest
CSI-M / HSS-M / FSS-M-P16, lowest CRPS on SEVIR — and exPreCast
(arXiv:2602.05204) on the extreme-intensity thresholds (CSI@181, CSI@219).
Phase 1 fills in the exact table values from the papers' evaluation protocol
(pooled CSI variants included) so we compare like-for-like.

Reference points from the prior generation (test-set CSI-M, standard
protocol): EarthFormer ≈ 0.44 deterministic; DiffCast+PhydNet lifted
CSI on high thresholds substantially while keeping realistic texture
(low LPIPS / good FSS). FlowCast tops the DiffCast line.

## Our angle

Combine the two currently-winning paradigms, which no published model does:

1. **Deterministic physics-informed backbone** (PhydNet/EarthFormer-class)
   predicts the smooth advective evolution.
2. **Flow-matching residual head** models only the residual distribution
   (convective initiation, small-scale growth/decay) — flow matching gives
   fewer sampling steps than DiffCast's diffusion at equal quality.
3. **Train for the metrics**: ensemble-CRPS-aware fine-tuning (sample k
   residuals, backprop the CRPS estimator) + threshold-weighted losses for
   the extreme CSI thresholds where exPreCast wins.
4. Small inference ensembles (k=8–16) → CSI on the ensemble mean or
   probability-matched mean, CRPS from members.

## Execution

- Phase 0 (done here): download script (`benchmarks/sevir/download_sevir.py`,
  VIL subset only, ~few hundred GB), dataset module skeleton, metrics
  (`common/metrics.py`: CSI/HSS/CRPS) parity-tested.
- Phase 1: reproduce EarthFormer's published SEVIR numbers with our eval to
  validate the harness; then reproduce DiffCast's eval protocol.
- Phase 2: build backbone + residual flow head; ablate CRPS fine-tuning.
- Compute: fits 4×A100 (DiffCast/FlowCast-class training budgets).

## Risks

- SOTA turnover here is fast; re-check arXiv before each claim.
- Pooled-metric protocol differences between papers — normalize protocols in
  Phase 1 before comparing.
