# Weather benchmark landscape (July 2026)

Findings from a survey of the ML weather-forecasting benchmark ecosystem.
Goal: identify the 5 most popular benchmarks, then select the 3 most
achievable for a 1–8 GPU compute budget.

## The 5 most popular benchmarks

### 1. WeatherBench 2 — global medium-range (NOT targeted)

- **What**: The dominant benchmark for global 1–14 day forecasting on 0.25°
  ERA5. Continuously updated leaderboard at
  https://sites.research.google/gr/weatherbench/ with official evaluation
  code at https://github.com/google-research/weatherbench2.
- **Paper**: Rasp et al. 2024, *JAMES*, https://doi.org/10.1029/2023MS004019
  (arXiv:2308.15560).
- **State of the art**: GenCast (DeepMind diffusion ensemble — first ML model
  to beat ECMWF ENS at high resolution), GraphCast (beat HRES on 90% of 1,380
  verification targets), ECMWF AIFS (operational since 2024). Newer entries:
  U-Cast, LaDCast, joint-probabilistic follow-ups to GenCast.
- **Why not targeted**: topping headline scores requires training
  GenCast-class models on 0.25° ERA5 — TPU-pod / datacenter-scale compute.
  A 5.625°/1.4° low-res entry is feasible but does not move the headline
  leaderboard.

### 2. SEVIR — radar precipitation nowcasting (TARGET)

- **What**: Storm EVent ImagRy dataset (MIT Lincoln Lab, NeurIPS 2020).
  20,393 4-hour storm events over the continental US, 384×384 km patches,
  5-minute frames; standard task is VIL nowcasting (predict 12 frames / 60
  min from 13 input frames). Free on AWS Open Data
  (`s3://sevir/`, ~1 TB full, VIL subset smaller).
- **Metrics**: CSI at VIL thresholds {16, 74, 133, 160, 181, 219} and their
  mean CSI-M; HSS; FSS; CRPS for probabilistic models.
- **State of the art (late 2025 – early 2026)**:
  - **FlowCast** (arXiv:2511.09731, Dec 2025): conditional flow matching;
    best reported CSI-M, FSS-M-P16, HSS-M and lowest CRPS on SEVIR.
  - **exPreCast** (arXiv:2602.05204, Feb 2026): SOTA on SEVIR + MeteoNet with
    emphasis on extreme rainfall regimes.
  - Prior paradigm: **DiffCast(+PhydNet)** residual diffusion (CVPR 2024);
    deterministic backbone was **EarthFormer** (NeurIPS 2022).
- **Why targeted**: models train on 1–8 GPUs; SOTA turnover is fast and the
  winning ideas (residual generative heads, flow matching) are combinable.

### 3. ChaosBench — subseasonal-to-seasonal (TARGET)

- **What**: Physics-based S2S benchmark (LEAP / Columbia, NeurIPS 2024
  Datasets & Benchmarks). 45+ years, 60 channels including ocean, sea ice,
  and land variables in addition to ERA5 atmosphere; forecasts out to 44
  days. Code + eval: https://github.com/leap-stc/ChaosBench, docs:
  https://leap-stc.github.io/ChaosBench/.
- **Paper**: Nathaniel et al. 2024, arXiv:2402.00712.
- **Metrics**: deterministic (RMSE, Bias, ACC, multiscale SSIM) plus
  physics-based **SpecDiv** (spectral divergence) and SpecRes that punish the
  blurring which RMSE rewards.
- **State of the art**: this is the striking part — the paper shows
  weather-scale data-driven models (PanguWeather, GraphCast, FourCastNetV2,
  ViT/ClimaX) **collapse to unskilled climatology** at S2S lead times, while
  physics ensembles (ECMWF/UKMO/NCEP/CMA S2S) survive on RMSE only by
  blurring, which SpecDiv exposes. Follow-ups (TianQuan-S2S arXiv:2504.09940,
  SOON arXiv:2602.15040) confirm the bar remains low.
- **Why targeted**: lowest bar of any prominent benchmark — a well-calibrated
  climatology-anchored probabilistic model that exploits the slow ocean/ice
  drivers can plausibly win RMSE *and* the physics metrics simultaneously,
  which nothing currently does.

### 4. Weather4cast — NeurIPS competition series (TARGET)

- **What**: Annual NeurIPS competition (https://weather4cast.net/): predict
  high-res rainfall from multi-band geostationary satellite imagery, with
  2025 adding downstream tasks (cumulative rainfall, unusual-event
  prediction) to test generalization of probabilistic models.
- **State of the art**: 2025 CUMSUM task won by a space-time transformer
  (team Tarheels); 2nd place was a **ConvGRU transfer-learning** pipeline
  (arXiv:2511.11197) — i.e., the frontier is lightweight architectures, not
  foundation models.
- **Why targeted**: public leaderboard, modest winning compute, and direct
  transfer from our SEVIR nowcasting stack. Build against 2025 tasks now,
  enter the 2026 edition when it opens.

### 5. ClimateLearn / low-res WeatherBench 5.625° — academic suite (fallback)

- **What**: The standard academic benchmark suite (arXiv:2307.01909) wrapping
  low-resolution ERA5 forecasting, downscaling, and climate projection; used
  by ClimaX and many follow-ups.
- **Why not targeted**: achievable at our compute, but lower visibility than
  the three chosen targets. Kept as fallback if a target stalls.

**Honorable mentions**: ChaosBench-adjacent DAMBench (data assimilation),
ClimSim (hybrid climate simulation, NeurIPS 2023 outstanding paper),
ClimateBench (climate emulation), IndiaWeatherBench (regional,
arXiv:2509.00653), WxC-Bench (downstream tasks, Nature Sci Data 2026),
MeteoNet / RainBench (precipitation).

## Selection rationale (3 targets)

| Criterion | SEVIR | ChaosBench | Weather4cast | WB2 headline | ClimateLearn |
|---|---|---|---|---|---|
| Trainable on 1–8 GPUs | ✅ | ✅ | ✅ | ❌ | ✅ |
| SOTA realistically beatable | ✅ fast turnover | ✅ lowest bar | ✅ modest winners | ❌ | ✅ |
| Visibility of a win | High | High (NeurIPS D&B) | High (public leaderboard) | Highest | Medium |

Chosen: **SEVIR, ChaosBench, Weather4cast**. Per-benchmark battle plans with
exact numbers to beat live in [`plans/`](plans/).

## Key references

- WeatherBench 2: https://arxiv.org/abs/2308.15560 · https://sites.research.google/gr/weatherbench/
- SEVIR: https://proceedings.neurips.cc/paper/2020/hash/fa78a16157fed00d7a80515818432169-Abstract.html
- FlowCast: https://arxiv.org/abs/2511.09731 · exPreCast: https://arxiv.org/abs/2602.05204
- DiffCast: https://arxiv.org/abs/2312.06734 · EarthFormer: https://arxiv.org/abs/2207.05833
- ChaosBench: https://arxiv.org/abs/2402.00712 · https://github.com/leap-stc/ChaosBench
- Weather4cast 2025: https://weather4cast.net/neurips2025/ · 2nd-place solution: https://arxiv.org/abs/2511.11197
- ClimateLearn: https://arxiv.org/abs/2307.01909
- GenCast: https://arxiv.org/abs/2312.15796 · GraphCast: https://www.science.org/doi/10.1126/science.adi2336
