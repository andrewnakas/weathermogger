# ChaosBench workspace

Battle plan: [`plans/chaosbench.md`](../../plans/chaosbench.md).

## Phase 1 status

**Done here (no data needed):**
- Official repo cloned to `third_party/ChaosBench` (gitignored):
  `git clone https://github.com/leap-stc/ChaosBench third_party/ChaosBench`
- **Metric parity proven**: our numpy `rmse`, `bias`, and `spec_div`
  (`common/metrics.py`) match the official torch implementations in
  `chaosbench/criterion.py` (`RMSE`, `Bias`, `SpectralDiv` validation mode,
  top-10% wavenumbers) to float precision on identical inputs —
  `common/tests/test_chaosbench_parity.py` (requires
  `pip install torch torchist xskillscore` + the clone above).

**Deferred to a machine with ≥120 GB free disk** (the hosted data is
monolithic: `era5_chunks.tar.gz` ≈ 45 GB split + `climatology_chunks.tar.gz`
≈ 9 GB on https://huggingface.co/datasets/LEAP/ChaosBench — no per-year
files, so it cannot fit this 30 GB container):

```bash
# 1. data (once)
huggingface-cli download LEAP/ChaosBench --repo-type dataset \
    --include 'era5/*' 'climatology/*' --local-dir third_party/ChaosBench/data
cat third_party/ChaosBench/data/era5/era5_chunks.tar.gz.* | tar xz -C third_party/ChaosBench/data
cat third_party/ChaosBench/data/climatology/climatology_chunks.tar.gz.* | tar xz -C third_party/ChaosBench/data

# 2. official climatology + persistence baselines (validates plumbing
#    against the paper's Tables before any model work)
cd third_party/ChaosBench
python eval_iter.py --model_name climatology --eval_years 2022
python eval_iter.py --model_name persistence --eval_years 2022
```

The official eval writes per-variable RMSE/Bias/ACC/SSIM/SpecDiv/SpecRes
CSVs under `logs/` — those numbers must match the ChaosBench paper's
climatology baselines before Phase 2 model claims.

## Phase 2 status

Model implemented and unit-tested (`model.py`):
- `AnomalyNet` — compact circular-padded residual CNN predicting
  window-mean anomalies per lead window; **initializes exactly at
  climatology** (zero head) so skill must be earned, never lost.
- `SpectralNoiseEnsembler` — colors ensemble noise with the historical
  anomaly spectrum; measured to repair a blurred mean's SpecDiv back to
  the sampling floor (see "Metric intel" in `plans/chaosbench.md`).

Deferred until the dataset is on disk (needs the ≥120 GB box, commands
above): the training loop and zarr data adapter — they depend on the exact
store schema, and we don't ship untested data plumbing. Our parity-tested
numpy metrics drive training iteration; headline numbers always come from
the official `eval_iter.py`.
