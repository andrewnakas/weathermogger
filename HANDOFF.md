# Handoff: setting up the GTX 1080 Linux box

Audience: a fresh Claude Code session (or human) on the newly-installed
Ubuntu machine with the GTX 1080. Goal: make this box the **ChaosBench
campaign home + SEVIR prototyping rig**, per the machine-role split below.

## Project state (as of 2026-07-08)

Branch: `claude/weather-benchmarks-research-j8usoj` (all work lives here).

- **Phase 0 done** — benchmark research ([RESEARCH.md](RESEARCH.md)), battle
  plans ([plans/](plans/)), parity-tested metrics (`common/metrics.py`).
- **Phase 1 done** — eval harness validated: SEVIR persistence CSI-M 0.435
  on a real test-period slice; metric parity vs official ChaosBench
  `criterion.py` proven ([RESULTS.md](RESULTS.md)).
- **Phase 2 done** — models built + smoke-trained: SEVIR `MoggerNowcaster`
  (backbone + flow-matching residual head, `benchmarks/sevir/model.py`,
  `train.py`) and ChaosBench `AnomalyNet` + `SpectralNoiseEnsembler`
  (`benchmarks/chaosbench/model.py`).
- **Next** — Phase 3: real training runs and official-eval numbers.

## Machine roles

| Machine | Role |
|---|---|
| **This box (1080, 8 GB VRAM)** | Entire ChaosBench campaign (small model, I/O-bound); SEVIR hyperparameter prototyping at `--downsample 2`; full SEVIR persistence reproduction (disk permitting) |
| Rented 4090 (RunPod/Vast, ~$20-40) | Final SEVIR two-stage training + test eval |
| M1 Air | Dev/tests/analysis only — never training |

Deadlines context: nothing is due before ~August 2026 (Weather4cast 2026
announcement + ECMWF AI Weather Quest next round both expected then);
SEVIR/ChaosBench SOTA claims are deadline-free. July = get this box ready.

## Setup checklist (in order)

### 1. System

```bash
nvidia-smi   # must show the GTX 1080; if missing:
# sudo ubuntu-drivers install && sudo reboot
sudo apt install -y git make python3-venv python3-pip
df -h        # note free disk; data budgets below depend on it
```

### 2. Repo + environment

```bash
git clone https://github.com/andrewnakas/weathermogger
cd weathermogger
git checkout claude/weather-benchmarks-research-j8usoj
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,data]"
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install torchist xskillscore   # for ChaosBench parity tests
git clone https://github.com/leap-stc/ChaosBench third_party/ChaosBench
```

**Pascal gotcha**: the GTX 1080 is compute capability 6.1. If the newest
torch wheel warns "no kernel image is available" or
`torch.cuda.is_available()` is False, pin an older wheel that still ships
sm_61 kernels, e.g.
`pip install "torch==2.7.*" --index-url https://download.pytorch.org/whl/cu126`.
Verify before proceeding:

```bash
python -c "import torch; x=torch.randn(512,512,device='cuda'); print((x@x).sum().item(), torch.cuda.get_device_name(0))"
```

### 3. Test suite (gate: all green before anything else)

```bash
python -m pytest common/tests benchmarks -q   # expect 37 passed
```

The ChaosBench parity tests auto-skip if torch or `third_party/ChaosBench`
is missing — if you see skips, fix the environment; do not proceed with
skipped parity tests.

### 4. SEVIR smoke on GPU (~5 min, needs ~4 GB download)

```bash
make sevir-download-slice   # catalog + 1 test-period h5 (3.9 GB)
make sevir-smoke            # train.py auto-selects cuda
```

Success = both stages run, loss decreases, eval table prints. This is a
plumbing check, not a result (it says so in the output).

### 5. ChaosBench data (~54 GB download, ~150 GB extracted — check `df -h`)

Follow `benchmarks/chaosbench/README.md` exactly (HuggingFace tarballs +
extraction), then run the **official** baseline evals:

```bash
make chaosbench-eval-official
```

Gate: climatology + persistence numbers from `eval_iter.py` must match the
ChaosBench paper's baseline tables. Record them in RESULTS.md with
provenance. This closes the last deferred Phase 1 item.

## Then: the real work queue (Phase 3 on this box)

1. **ChaosBench training pipeline** (was deferred until data existed —
   see `benchmarks/chaosbench/README.md`): write the zarr data adapter +
   training loop for `AnomalyNet` against the real store layout in
   `third_party/ChaosBench/data/`, following the official
   `chaosbench/dataset.py` conventions. Strict walk-forward validation on
   1979–2021; test years stay untouched until final eval.
2. **Train AnomalyNet** (weeks 3–4 and 5–6 windows, headline vars t850,
   z500, q700 first). Fit `SpectralNoiseEnsembler` coloring on historical
   same-season anomalies. Score with `eval_iter.py` only.
   Target (battle plan): beat climatology RMSE at 15–30 day leads while
   holding SpecDiv at climatology level — nothing published does both.
3. **SEVIR prototyping**: `--downsample 2 --base 32` sweeps (lr, residual
   scale, flow steps, CRPS fine-tune) to lock hyperparameters before
   renting the 4090. Train split only.
4. (Disk permitting, ~60 GB) `make sevir-download-full` +
   `make sevir-eval-persistence` to reproduce the published full-test
   persistence CSI-M ≈ 0.26 exactly.

## Ground rules (non-negotiable, from README)

1. Headline numbers come from official scoring code only.
2. Never train on test splits (`train.py` enforces this; don't bypass
   without the `--smoke` label).
3. Every number in RESULTS.md states its provenance.
4. Commit + push to `claude/weather-benchmarks-research-j8usoj`.

## Known environment quirks

- `pip install xskillscore` on Debian-managed Pythons may hit a
  `Cannot uninstall packaging` error — harmless to work around with
  `--ignore-installed packaging` (or just use the venv above, which
  avoids it entirely).
- `third_party/` and `data/` are gitignored; checkpoints too. Only code,
  docs, and small JSON results get committed.
- The SEVIR h5 reads are the training bottleneck on spinning disks; if
  this box has both SSD and HDD, put `data/sevir` on the SSD.
