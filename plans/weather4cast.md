# Battle plan: Weather4cast

**Task (2025 edition, basis for 2026)**: predict rainfall from multi-band
geostationary satellite imagery (SEVIRI), including downstream tasks:
cumulative rainfall (CUMSUM) and unusual-event prediction, evaluated for
generalization across regions/years. Site: weather4cast.net.

## The bar

- 2025 CUMSUM winner: space-time transformer (team Tarheels).
- 2nd place: ConvGRU transfer-learning pipeline (arXiv:2511.11197),
  cumulative-rainfall score 3.37.
- Takeaway: the frontier is lightweight, well-engineered models — no
  foundation-model moat.

## Our angle

1. **Transfer from SEVIR**: our SEVIR backbone (plans/sevir.md) is a
   pretrained precipitation-dynamics prior; fine-tune the encoder on SEVIRI
   satellite bands with a learned input adapter (satellite→radar-like latent).
2. **Probabilistic heads per downstream task**: the 2025 tasks reward
   calibrated distributions — CRPS-trained quantile/ensemble heads for
   CUMSUM, exceedance-probability head for unusual events — reusing the
   CRPS machinery from the SEVIR work.
3. **Generalization discipline**: held-out-region validation mirroring the
   competition's transfer split; heavy test-time augmentation ensembling
   (cheap wins in past editions).

## Execution

- Phase 0 (done here): directory + this plan. Data requires competition
  registration (2025 data via weather4cast.net); pipeline skeleton lands in
  Phase 1 once data access is set up.
- Phase 1: reproduce the published 2nd-place ConvGRU pipeline
  (arXiv:2511.11197 describes it fully) on 2025 data as the harness check.
- Phase 2: SEVIR-transfer model + probabilistic heads; beat 3.37 on CUMSUM.
- Phase 3: enter the 2026 edition when it opens (watch weather4cast.net and
  the NeurIPS 2026 competition track announcements).

## Risks

- 2026 task definitions may shift — keep the stack task-agnostic
  (encoder + swappable heads).
- Data licensing requires registration; do that early in Phase 1.
