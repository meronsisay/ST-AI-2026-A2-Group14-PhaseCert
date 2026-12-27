# PhaseCert P6 follow-up

Run status **complete**. P6 **pending**.

## Frozen development protocol

Source runs/manifests/m3.json, fields frozen_targets and request_protocol. The commit cap uses the signed-off block study's post-exit observation rule.

Packed file cap 1,403,208,736 B. Peak commit cap 1,722,191,872 B. TRAIN KL limit 0.014023. Historical numeric limits are unchanged.

| Workload | TTFT limit, ms | TPOT limit, ms/token |
| --- | --- | --- |
| short (128 tokens) | 447.058225 | 57.77338611111111 |
| long (1024 tokens) | 2862.893225 | 61.07972103174603 |

The Windows AMD Ryzen 7 8840HS and llama.cpp b12900 ran eight threads, CPU-only, no mmap, batch/microbatch 2048/512, one slot, context 1280, and 64 greedy tokens per request. Each fresh server had two warm-ups and four measured requests per workload. TTFT is client POST to first streamed token. TPOT is first-to-last arrival time divided by 63 token intervals. Each criterion uses a per-visit mean. Same-prompt spread above 20% fails repeatability. Invalid instrumentation, power, or sleep receipts get one retry. Valid slow samples are retained. Uniform-control drift over 10% is flagged.

## Start and reference

| Role | Map | Visit | Signed-off command | Short TTFT | Short TPOT | Long TTFT | Long TPOT | Peak commit B | TRAIN KL | TRAIN PPL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| start | df72bbc3baa4 | candidate-1-1 | 179 | 437.96265 | 54.68356 | 3093.15060 | 57.64892 | 1620172800 | 0.014996 | 13.27459 |
| start | df72bbc3baa4 | candidate-1-2 | 180 | 437.86838 | 54.67704 | 3040.35932 | 58.71045 | 1619939328 | 0.014996 | 13.27459 |
| uniform | 8eb7203912b4 | uniform-1 | 175 | 421.32470 | 58.23572 | 2841.24890 | 59.55902 | 1655128064 | 0.011023 | 13.237423 |
| uniform | 8eb7203912b4 | uniform-2 | 176 | 405.58042 | 53.97288 | 2773.24560 | 58.03139 | 1655205888 | 0.011023 | 13.237423 |

## Development repair comparison

Repeatable driver **long ttft_ms** (+8.04%, +6.20%).

Frozen pool 48 maps. Legal counts before the per-stratum cap {'matched': 594, 'smaller': 253, 'larger_under_cap': 440}. The heuristic sums the M2 prefill proxy over the seven matrices in each changed block. The old depth groups share matrix-type estimates. The score provides an ordering and cannot resolve block placement within the same format changes.

| Arm | Evaluations | Probes | Maps in order | Feasible | Closest latency map | Margins S TTFT, S TPOT, L TTFT, L TPOT | Closest TRAIN KL / PPL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| quality | 6 | 0 | 9d348c9c01fa, 55f0f9297fa0, 32959d963c2a, 964f766c2fc0, b622168d0367, 722427c0074f | 0 | 964f766c2fc0 | +31.190, +3.158, -88.892, +2.504 | 0.013952 / 13.306060 |
| guided | 6 | 0 | 9d348c9c01fa, 55f0f9297fa0, 9589ef898824, 07c7a63b7f38, 32959d963c2a, 964f766c2fc0 | 0 | 07c7a63b7f38 | +15.626, +3.649, -84.513, +2.807 | 0.014356 / 13.260318 |

Physical candidate visits 8. Shared uniform visits 12. Timing overlap 4. Guidance changed which maps were tried: True. Positive latency margins are below the cap.
Shared packing and timing windows 1753.54 s. TRAIN scoring windows 88.93 s.

## Held-out gate

No frozen held-out timing workloads or acceptance protocol were found in the checkout. No reserved timing or quality inputs were accessed. P6 remains pending.
