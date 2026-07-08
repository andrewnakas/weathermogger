.PHONY: test sevir-download-slice sevir-download-full sevir-eval-persistence \
        sevir-eval-persistence-full chaosbench-clone chaosbench-eval-official

test:
	python -m pytest common/tests benchmarks/sevir/tests -q

# --- SEVIR ------------------------------------------------------------------
# Slice used for harness validation (~4 GB): test-period storm events only.
sevir-download-slice:
	python benchmarks/sevir/download_sevir.py --dest data/sevir --years 2019 \
	    --include STORMEVENTS_2019_0701_1231

# Full 2019 test-period VIL (~60 GB) for exact reproduction of published numbers.
sevir-download-full:
	python benchmarks/sevir/download_sevir.py --dest data/sevir

sevir-eval-persistence:
	python -m benchmarks.sevir.eval --root data/sevir --forecaster persistence \
	    --out results/sevir_persistence_slice.json

sevir-eval-persistence-full: sevir-eval-persistence

# Real training (GPU box, full train split). Stage 1 then stage 2.
sevir-train-backbone:
	python -m benchmarks.sevir.train --root data/sevir --split train \
	    --stage backbone --steps 100000 --batch 8 --base 64 --device cuda
sevir-train-flow:
	python -m benchmarks.sevir.train --root data/sevir --split train \
	    --stage flow --steps 200000 --batch 8 --base 64 --device cuda \
	    --resume checkpoints/sevir_mogger.pt
sevir-eval-model:
	python -m benchmarks.sevir.train --root data/sevir --split test \
	    --eval-only --resume checkpoints/sevir_mogger.pt --members 8

# CPU plumbing check (tiny model, downsampled; NOT a result)
sevir-smoke:
	python -m benchmarks.sevir.train --root data/sevir --split test --smoke \
	    --stage backbone --steps 150 --batch 4 --base 8 --downsample 4 --val-windows 12
	python -m benchmarks.sevir.train --root data/sevir --split test --smoke \
	    --stage flow --steps 100 --batch 4 --base 8 --downsample 4 \
	    --val-windows 12 --resume checkpoints/sevir_mogger.pt --members 4

# --- ChaosBench ---------------------------------------------------------------
chaosbench-clone:
	test -d third_party/ChaosBench || \
	    git clone https://github.com/leap-stc/ChaosBench third_party/ChaosBench

# Requires >=120 GB free disk; see benchmarks/chaosbench/README.md
chaosbench-eval-official: chaosbench-clone
	cd third_party/ChaosBench && \
	    python eval_iter.py --model_name climatology --eval_years 2022 && \
	    python eval_iter.py --model_name persistence --eval_years 2022
