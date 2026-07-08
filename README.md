# weathermogger

Mission: post state-of-the-art results on the most winnable of the popular ML
weather-forecasting benchmarks, with numbers produced by each benchmark's own
official scoring code.

## Targets

| Benchmark | Task | Current SOTA to beat | Status |
|---|---|---|---|
| [SEVIR](https://sevir.mit.edu/) | Radar precipitation nowcasting | FlowCast (arXiv:2511.09731) — CSI-M / HSS-M / CRPS | Phase 2 ✅ model + training pipeline built, smoke-trained; ready for GPU runs |
| [ChaosBench](https://leap-stc.github.io/ChaosBench/) | Subseasonal-to-seasonal (15–44 day) prediction | Climatology + ECMWF S2S (data-driven baselines collapse to climatology) | Phase 2 ✅ model built + SpecDiv mechanism proven; training needs ≥120 GB box |
| [Weather4cast](https://weather4cast.net/) | Satellite→rainfall transfer + downstream tasks | 2025 winners (space-time transformer, ConvGRU transfer) | Blocked: needs account registration at weather4cast.net |

Not targeted (compute out of reach at 1–8 GPUs): WeatherBench 2 headline
scores (GenCast/GraphCast territory). See [RESEARCH.md](RESEARCH.md) for the
full benchmark landscape and why these three were chosen.

## Layout

```
RESEARCH.md            benchmark landscape: the 5 most popular benchmarks, SOTA numbers, citations
plans/                 per-benchmark battle plans with the exact numbers to beat
common/                shared numpy metrics library (parity-tested) + training utilities
benchmarks/
  sevir/               data download + dataset module + (Phase 2) our nowcasting model
  chaosbench/          official-eval wrapper + (Phase 2) our S2S model
  weather4cast/        2025-task pipeline + (Phase 3) competition entry
```

## Ground rules

1. **Metric parity first.** Our metric implementations are unit-tested against
   hand-computed values and must match the official eval packages before any
   model claims (`pytest common/tests`).
2. **Reproduce a published baseline per benchmark** within reported error bars
   before claiming SOTA (Phase 1).
3. **Headline numbers come from official scoring code only** (ChaosBench eval,
   SEVIR/earthformer eval, Weather4cast leaderboard), never solely from ours.

## Setup

```
pip install -e ".[dev]"
pytest common/tests
```

Training deps (torch, lightning) are in the `train` extra:
`pip install -e ".[train]"`.
