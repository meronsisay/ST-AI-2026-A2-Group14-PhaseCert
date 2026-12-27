# PhaseCert strictly smaller P6 follow-up

Status **complete**. P6 **pending**.

## Frozen protocol

Numeric gates and retry rules come from runs/manifests/p6-followup.json, field frozen_targets, originally set in runs/manifests/m3.json. Post-exit peak process commit comes from runs/manifests/p1-p5-blocks.json, field frozen_targets.commit_observation.

Packed file cap 1,403,208,736 B. Peak commit cap 1,722,191,872 B. TRAIN KL cap 0.014023. A candidate must also be strictly below 1,368,114,208 B.

| Workload | TTFT limit, ms | TPOT limit, ms/token |
| --- | --- | --- |
| short, 128 tokens | 447.058225 | 57.77338611111111 |
| long, 1024 tokens | 2862.893225 | 61.07972103174603 |

Pinned Windows CPU llama.cpp b12900, eight threads, no mmap, one slot, context 1280, batch/microbatch 2048/512, 64 greedy output tokens per request. Fresh processes use two full warm-ups and four measured requests per workload. TTFT is client POST to first streamed token. TPOT is first-to-last token arrival divided by 63 intervals. Decisions use the per-visit arithmetic means and reject same-prompt spread above 20%. Invalid instrumentation, AC or sleep receipts allow one retry in the same slot. Valid slow observations remain in the reported means.

## Start and uniform gate check

Start df72bbc3baa4, 1,368,114,208 B, archived commands [179, 180]. Long TTFT means 3093.150600 ms and 3040.359325 ms. Both exceed the frozen limit.

| Source | Uniform visit | Command | Short TTFT | Short TPOT | Long TTFT | Long TPOT | GGUF B | Peak commit B | TRAIN KL | TRAIN PPL | Development gates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1–P5 | uniform-1 | 175 | 421.324700 | 58.235723 | 2841.248900 | 59.559018 | 1403208736 | 1655128064 | 0.011023 | 13.237423 | short tpot_ms above limit |
| P1–P5 | uniform-2 | 176 | 405.580425 | 53.972883 | 2773.245600 | 58.031391 | 1403208736 | 1655205888 | 0.011023 | 13.237423 | pass |
| p6-smaller-maps | r1-uniform-before | 4 | 426.753425 | 55.448478 | 2803.693775 | 59.622557 | 1403208736 | 1654919168 | 0.011023 | 13.237423 | pass |
| p6-smaller-maps | r1-uniform-after | 6 | 415.013800 | 54.484251 | 2767.704425 | 59.101967 | 1403208736 | 1655042048 | 0.011023 | 13.237423 | pass |
| p6-smaller-maps | r2-uniform-before | 8 | 414.956325 | 55.373973 | 2826.749850 | 59.172948 | 1403208736 | 1655119872 | 0.011023 | 13.237423 | pass |
| p6-smaller-maps | r2-uniform-after | 10 | 397.171175 | 55.029994 | 2749.721875 | 59.340271 | 1403208736 | 1655033856 | 0.011023 | 13.237423 | pass |
| p6-smaller-maps | r3-uniform-before | 13 | 426.857025 | 55.561640 | 2780.790950 | 59.247370 | 1403208736 | 1654960128 | 0.011023 | 13.237423 | same-prompt repeatability limit exceeded |
| p6-smaller-maps | r3-uniform-after | 16 | 392.037400 | 54.978313 | 2746.327650 | 59.033610 | 1403208736 | 1655144448 | 0.011023 | 13.237423 | pass |
| p6-smaller-maps | r4-uniform-before | 17 | 415.875050 | 55.835792 | 2749.208850 | 60.259003 | 1403208736 | 1655181312 | 0.011023 | 13.237423 | pass |
| p6-smaller-maps | r4-uniform-after | 18 | 384.162425 | 55.163512 | 2754.316925 | 58.908226 | 1403208736 | 1655152640 | 0.011023 | 13.237423 | pass |
| p6-smaller-maps | r5-uniform-before | 20 | 408.422200 | 55.675351 | 2764.037125 | 59.426555 | 1403208736 | 1654943744 | 0.011023 | 13.237423 | pass |
| p6-smaller-maps | r5-uniform-after | 22 | 425.998550 | 55.617690 | 2740.599725 | 59.740935 | 1403208736 | 1655025664 | 0.011023 | 13.237423 | pass |

## Smaller-map comparison

Frozen pool 48 eligible encoded maps from 7799 legal maps. The guided score sums the old seven M2 matrix-type prefill deltas over changed blocks at their former depth groups. The grouped estimates give equal scores to placements of the same format transition. Each arm covers one map per transition pattern before a repeat. Each arm uses five initial slots and reserves one for a fresh confirmation of its lowest measured-TRAIN-KL provisional pass.

| Arm | Slots charged | Map order | Closest map | Bytes saved | S TTFT, S TPOT, L TTFT, L TPOT margins | File / commit margins B | TRAIN KL / PPL | Confirmation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| quality | 5 | 90faedace231, 156261edacb4, 27163ed2a19a, b1762e822851, e4b36fd80163 | 156261edacb4 | 5849088 | +20.912100, +3.720061, -225.143900, +2.953737 | 40,943,616 / 107,937,792 | 0.015743 / 13.299189 | none nominated |
| guided | 5 | 90faedace231, 156261edacb4, b1762e822851, 27163ed2a19a, e4b36fd80163 | 156261edacb4 | 5849088 | +20.912100, +3.720061, -225.143900, +2.953737 | 40,943,616 / 107,937,792 | 0.015743 / 13.299189 | none nominated |

Order changed **True**. Map set changed **False**. Overlap 5. Positive margins pass. Uniform controls are outside both budgets.

Uniform drift above 10% none.

Neither arm found a confirmed feasible smaller map.

## Held-out gate

The checkout lacks authorized reserved short/long prompt specifications, held-out repetitions and aggregation, and a mapping from those workloads to the frozen limits. No reserved prompts or TEST quality inputs were accessed.
