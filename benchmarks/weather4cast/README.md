# Weather4cast workspace

Battle plan: [`plans/weather4cast.md`](../../plans/weather4cast.md).

## Setup (Phase 1)

1. Register at https://weather4cast.net/ for 2025-edition data access
   (SEVIRI satellite inputs + OPERA rainfall targets).
2. Reproduce the published 2nd-place ConvGRU transfer pipeline
   (arXiv:2511.11197) as the harness check; its CUMSUM score of 3.37 is the
   first bar.
3. Watch for the 2026 edition announcement (NeurIPS competition track).

Phase 2: transfer our SEVIR backbone (satellite→radar-latent input adapter,
CRPS-trained probabilistic heads for cumulative-rainfall and unusual-event
tasks).
