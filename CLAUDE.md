# weathermogger — project instructions

Mission: beat published SOTA on three weather benchmarks (SEVIR nowcasting,
ChaosBench S2S, Weather4cast). Read in this order when starting fresh:

1. `HANDOFF.md` — machine setup + current work queue
2. `RESULTS.md` — what has been measured, with provenance
3. `plans/<benchmark>.md` — the battle plan for whichever benchmark you touch

## Ground rules

- **Headline numbers come from each benchmark's official scoring code**
  (ChaosBench `third_party/ChaosBench/eval_iter.py`, SEVIR/earthformer
  protocol, Weather4cast leaderboard). Our numpy metrics in
  `common/metrics.py` are parity-tested mirrors for fast iteration — never
  the source of a claim.
- **Never train on test splits.** `benchmarks/sevir/train.py` refuses
  without `--smoke`; keep that property in anything new. ChaosBench test
  years (2022+) stay untouched until final eval.
- **Every number added to `RESULTS.md` states its provenance** (which code,
  which data subset, smoke or real).
- Work on branch `claude/weather-benchmarks-research-j8usoj`; commit and
  push there.

## Commands

- Tests: `python -m pytest common/tests benchmarks -q` (37 tests; ChaosBench
  parity tests must not be skipped in a working env)
- All data downloads / evals / training entry points: see `Makefile`
- Machine roles (which box trains what): `HANDOFF.md`
