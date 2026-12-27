# Supplementary PhaseCert-DE versus uniform Q5_K feasibility

One cached-profile PhaseCert-DE run per draw used the original first-slot optimizer seed, population, generations, and four formats. The new encoded budget is the smaller of the serialized Q5_K file and the prior resident-to-encoded upper bound. The rule and endpoint families were frozen before replay. Measured eligibility requires two fresh visits per method under 1,600 MB and mean peak separation at most 5 MB. The deployment schedule is interleaved and balanced in the frozen plan.

All seven allocations returned the identical uniform Q5_K map. The one pinned file passed readback and both archived reference visits passed the cap. The allocation result adds seven structural quality ties with the fixed control. Running identical artifacts against themselves would leave the mixed-precision comparison untested. No new GGUFs, visits, or quality evaluations were necessary.

## A. Per-draw allocation and memory matching

| Seed | Q4_K / Q5_K / Q6_K / Q8_0 blocks | Effective bits | DE packed bytes | Q5_K packed bytes | Mixed peak MB | Q5_K peak MB | Absolute paired peak difference MB | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026121603 | 0 / 28 / 0 / 0 | 5.500 | 1,403,208,736 | 1,403,208,736 | n/r | 1,597.264 ± 0.041 (reference) | n/r | uniform Q5_K return |
| 2026121604 | 0 / 28 / 0 / 0 | 5.500 | 1,403,208,736 | 1,403,208,736 | n/r | 1,597.264 ± 0.041 (reference) | n/r | uniform Q5_K return |
| 2026121605 | 0 / 28 / 0 / 0 | 5.500 | 1,403,208,736 | 1,403,208,736 | n/r | 1,597.264 ± 0.041 (reference) | n/r | uniform Q5_K return |
| 2026121606 | 0 / 28 / 0 / 0 | 5.500 | 1,403,208,736 | 1,403,208,736 | n/r | 1,597.264 ± 0.041 (reference) | n/r | uniform Q5_K return |
| 2026121607 | 0 / 28 / 0 / 0 | 5.500 | 1,403,208,736 | 1,403,208,736 | n/r | 1,597.264 ± 0.041 (reference) | n/r | uniform Q5_K return |
| 2026121609 | 0 / 28 / 0 / 0 | 5.500 | 1,403,208,736 | 1,403,208,736 | n/r | 1,597.264 ± 0.041 (reference) | n/r | uniform Q5_K return |
| 2026121610 | 0 / 28 / 0 / 0 | 5.500 | 1,403,208,736 | 1,403,208,736 | n/r | 1,597.264 ± 0.041 (reference) | n/r | uniform Q5_K return |

## B. Expanded quality

| Method or seed | WikiText-2 PPL | C4 PPL | PIQA % | HellaSwag % | ARC-Easy % |
| --- | --- | --- | --- | --- | --- |
| Uniform Q5_K and all seven identical returns | 10.070 | 22.438 | 75.000 | 69.922 | 75.391 |
| Historical matched mixed 2026121604 | 10.080 | 22.416 | 74.219 | 69.922 | 77.344 |
| Historical matched mixed 2026121607 | 10.076 | 22.445 | 74.609 | 70.312 | 77.344 |

The fixed Q5_K result is one artifact scored on 32 windows per perplexity dataset and 256 items per accuracy task. The historical mixed rows reuse the same expanded panel. The added ARC-Easy receipts use five slots for the frozen five-choice item.

## C. Deployment

| Method or seed | Peak MB | Headroom MB | Commit MB | Short TTFT ms | Short TPOT ms | Short tok/s | Long TTFT ms | Long TPOT ms | Long tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Uniform Q5_K archived reference | 1,597.264 ± 0.041 | 2.736 ± 0.041 | 1,655.216 ± 0.107 | 387.378 ± 3.056 | 58.748 ± 3.695 | 17.134 ± 0.971 | 2,963.983 ± 128.524 | 61.113 ± 2.060 | 16.378 ± 0.549 |
| Historical 2026121604 mixed | 1,597.055 ± 0.295 | 2.945 ± 0.295 | 1,655.321 ± 0.087 | 414.577 ± 8.622 | 62.885 ± 10.970 | 16.148 ± 2.816 | 2,897.447 ± 96.657 | 67.467 ± 11.221 | 15.034 ± 2.495 |
| Historical 2026121604 q5_k | 1,597.194 ± 0.203 | 2.806 ± 0.203 | 1,655.165 ± 0.139 | 432.605 ± 19.081 | 60.374 ± 7.295 | 16.730 ± 1.955 | 2,929.124 ± 238.008 | 66.199 ± 9.023 | 15.270 ± 2.052 |
| Historical 2026121607 mixed | 1,598.001 ± 0.023 | 1.999 ± 0.023 | 1,655.988 ± 0.006 | 444.607 ± 18.414 | 75.800 ± 0.409 | 13.194 ± 0.072 | 3,246.800 ± 120.389 | 81.034 ± 0.335 | 12.341 ± 0.051 |
| Historical 2026121607 q5_k | 1,597.024 ± 0.038 | 2.976 ± 0.038 | 1,654.981 ± 0.087 | 428.113 ± 14.442 | 74.060 ± 6.306 | 13.574 ± 1.124 | 3,053.953 ± 106.184 | 80.649 ± 5.428 | 12.438 ± 0.845 |

Resident memory is the Windows lifetime peak working set in decimal MB. Commit is separate. The CPU workload uses eight threads with 128- and 1,024-token inputs and 64 generated tokens. Each line reports the mean and sample SD across two technical visits.

## D. Paired statistics

| Endpoint | Eligible pairs | Mean difference | Median difference | 95% CI | Win/Tie/Loss | Exact p | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wikitext2 | 0 | n/r | n/r | n/r | n/r | n/r | n/r |
| c4 | 0 | n/r | n/r | n/r | n/r | n/r | n/r |
| piqa | 0 | n/r | n/r | n/r | n/r | n/r | n/r |
| hellaswag | 0 | n/r | n/r | n/r | n/r | n/r | n/r |
| arc_easy | 0 | n/r | n/r | n/r | n/r | n/r | n/r |
| peak_working_set_bytes | 0 | n/r | n/r | n/r | n/r | n/r | n/r |
| working_set_headroom_bytes | 0 | n/r | n/r | n/r | n/r | n/r | n/r |
| peak_commit_bytes | 0 | n/r | n/r | n/r | n/r | n/r | n/r |
| short_ttft_ms | 0 | n/r | n/r | n/r | n/r | n/r | n/r |
| short_tpot_ms | 0 | n/r | n/r | n/r | n/r | n/r | n/r |
| short_decode_tokens_per_second | 0 | n/r | n/r | n/r | n/r | n/r | n/r |
| long_ttft_ms | 0 | n/r | n/r | n/r | n/r | n/r | n/r |
| long_tpot_ms | 0 | n/r | n/r | n/r | n/r | n/r | n/r |
| long_decode_tokens_per_second | 0 | n/r | n/r | n/r | n/r | n/r | n/r |

No mixed draw qualified under the new encoded rule. The seven equal-hash quality returns yield 0 wins, 7 structural ties, and 0 losses for each task. They supply zero nonzero rank differences. The two historical matched draws are descriptive. With two nonzero differences, the smallest possible two-sided exact signed-rank p-value is 0.5 before adjustment.

## E. Coverage and historical matching

| Seed | New outcome | Old first-slot formats | Old selected slot | Old mixed bytes | Old budget-only peak MB | Old absolute difference MB | Old interleaved status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026121603 | uniform Q5_K return | q5_k | 2 | 1,373,963,296 | 1,567.572 ± 0.585 | n/r | no historical Q5_K interleaving |
| 2026121604 | uniform Q5_K return | q4_k, q5_k, q6_k | 1 | 1,403,574,304 | 1,597.661 ± 0.249 | 0.139 | matched |
| 2026121605 | uniform Q5_K return | q5_k | 2 | 1,373,963,296 | 1,568.260 ± 0.261 | n/r | no historical Q5_K interleaving |
| 2026121606 | uniform Q5_K return | q5_k | 2 | 1,373,963,296 | 1,568.113 ± 0.081 | n/r | no historical Q5_K interleaving |
| 2026121607 | uniform Q5_K return | q4_k, q5_k, q6_k | 1 | 1,403,939,872 | 1,598.390 ± 0.093 | 0.977 | matched |
| 2026121609 | uniform Q5_K return | q5_k | 2 | 1,373,963,296 | 1,568.016 ± 0.582 | n/r | no historical Q5_K interleaving |
| 2026121610 | uniform Q5_K return | q5_k | 2 | 1,373,963,296 | 1,568.014 ± 0.446 | n/r | no historical Q5_K interleaving |

The prior first-slot cap was 1,409,172,512 bytes. The five uniform first-slot returns were skipped by that experiment's mixed-only eligibility rule, so their second-slot maps used 1,373,963,296 bytes. The two historical first-slot mixed packs are 365,568 and 731,136 bytes above the new serialized bound. The second-slot common-budget peaks are about 29–30 MB below the separately measured Q5_K reference. Only the two historical first-slot mixed packs have interleaved Q5_K comparisons. The accounting example with three Q4_K blocks, 24 Q5_K blocks and one Q8_0 block has the same predicted 1,403,208,736 bytes as uniform Q5_K. Its measured RAM is unavailable.

There were seven uniform returns, zero missing DE outputs, and zero new candidate measurements. The resident gate, OOM, and fallback therefore had no new mixed candidates to classify. The two historical matches offer mixed task outcomes and no consistent throughput advantage. Two matched draws cannot establish a general benefit from allocation or separate allocation effects from effective precision.

## Costs and provenance

Seven optimizer calls took 0.672 seconds in total. Artifact and evidence revalidation took 29.1 seconds. One existing GGUF and one deterministic score panel serve the fixed reference and all seven returns. Verified archived controls are reused without treating the shared receipts as new observations. The archived per-visit records retain cap decisions, launch conditions, and raw command paths.

[Frozen protocol](../manifests/cpu-de-q5-matched-v1-plan.json) · [Execution journal](../manifests/cpu-de-q5-matched-v1.json) · [Results and raw receipt indexes](../manifests/cpu-de-q5-matched-v1-results.json) · [Experiment 1](cpu-gptq-completion-v1.md)
