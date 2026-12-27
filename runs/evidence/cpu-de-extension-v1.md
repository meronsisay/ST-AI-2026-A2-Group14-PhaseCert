# PhaseCert-DE supplementary Night 1

Exploratory results on the closed study's seven calibration draws. Original results and testing families are preserved.

## Exact competitive memory-ablation artifacts

| Method | Effective bits | Packed bytes | WikiText-2 PPL | C4 PPL | PIQA % | HellaSwag % | ARC-Easy % | Peak RAM MB | Headroom MB | Short tok/s | Long tok/s | Cap compliant | Confirmed OOM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| penalty_only | 5.523 ± 0.016 | 1,406,968,864.000 ± 2,582,493.081 | 10.697 ± 0.025 | 24.670 ± 0.076 | 74.554 ± 0.615 | 66.853 ± 0.994 | 72.210 ± 2.156 | 1,601.166 ± 2.548 | -1.166 ± 2.548 | 17.881 ± 0.644 | 16.634 ± 0.756 | 4/7 | 0/7 |
| hard_verified | 5.373 ± 0.089 | 1,382,475,808.000 ± 14,538,264.910 | 10.645 ± 0.027 | 24.632 ± 0.062 | 74.107 ± 0.539 | 67.634 ± 0.886 | 73.884 ± 0.886 | 1,576.575 ± 14.656 | 23.425 ± 14.656 | 18.115 ± 0.432 | 16.898 ± 0.372 | 7/7 | 0/7 |

Memory and latency reuse the two verified independent visits per arm and draw. Peak RAM is Windows process-lifetime peak working set.

| Draw | Arm | GGUF SHA prefix | Effective bits | Packed bytes | WikiText-2 PPL | C4 PPL | PIQA % | HellaSwag % | ARC-Easy % | Peak RAM MB | Headroom MB | Short tok/s | Long tok/s | Cap compliant | Confirmed OOM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026121603 | penalty_only | ff01b1222e58 | 5.513393 | 1405402144 | 10.678 | 24.669 | 74.219 | 67.188 | 71.875 | 1,599.594 | 0.406 | 18.471 | 17.097 | True | False |
| 2026121604 | penalty_only | 716a11bccdac | 5.511161 | 1405036576 | 10.703 | 24.565 | 74.219 | 66.406 | 71.094 | 1,599.302 | 0.698 | 17.992 | 16.928 | True | False |
| 2026121605 | penalty_only | ee1d63f24b76 | 5.515625 | 1405767712 | 10.687 | 24.601 | 74.219 | 67.969 | 72.656 | 1,599.805 | 0.195 | 18.099 | 16.839 | True | False |
| 2026121606 | penalty_only | bd9d257bf3e8 | 5.544643 | 1410520096 | 10.704 | 24.737 | 74.219 | 67.969 | 75.000 | 1,605.106 | -5.106 | 17.454 | 16.487 | False | False |
| 2026121607 | penalty_only | 1f6c4bccf8c4 | 5.511161 | 1405036576 | 10.736 | 24.696 | 75.000 | 65.625 | 70.312 | 1,599.375 | 0.625 | 18.234 | 17.038 | True | False |
| 2026121609 | penalty_only | feaffc0fe3b1 | 5.517857 | 1406133280 | 10.716 | 24.784 | 75.781 | 65.625 | 75.000 | 1,600.381 | -0.381 | 18.301 | 17.061 | False | False |
| 2026121610 | penalty_only | edff7a74863b | 5.546875 | 1410885664 | 10.659 | 24.635 | 74.219 | 67.188 | 69.531 | 1,604.602 | -4.602 | 16.618 | 14.985 | False | False |
| 2026121603 | hard_verified | 6ddd1ee0b966 | 5.321429 | 1373963296 | 10.659 | 24.625 | 74.219 | 68.750 | 72.656 | 1,567.572 | 32.428 | 18.615 | 17.310 | True | False |
| 2026121604 | hard_verified | 940fb88668d2 | 5.502232 | 1403574304 | 10.610 | 24.562 | 73.438 | 68.750 | 75.000 | 1,597.661 | 2.339 | 18.047 | 16.773 | True | False |
| 2026121605 | hard_verified | c9e6ade99b41 | 5.321429 | 1373963296 | 10.662 | 24.686 | 73.438 | 67.188 | 73.438 | 1,568.260 | 31.740 | 18.126 | 16.939 | True | False |
| 2026121606 | hard_verified | 83e16234bc69 | 5.321429 | 1373963296 | 10.635 | 24.644 | 74.219 | 67.188 | 73.438 | 1,568.113 | 31.887 | 18.266 | 17.135 | True | False |
| 2026121607 | hard_verified | 9df556a1a639 | 5.504464 | 1403939872 | 10.611 | 24.541 | 74.219 | 67.969 | 74.219 | 1,598.390 | 1.610 | 18.010 | 16.639 | True | False |
| 2026121609 | hard_verified | 533379f696fc | 5.321429 | 1373963296 | 10.679 | 24.710 | 75.000 | 66.406 | 75.000 | 1,568.016 | 31.984 | 18.466 | 17.230 | True | False |
| 2026121610 | hard_verified | 3634a22b54ba | 5.321429 | 1373963296 | 10.659 | 24.658 | 74.219 | 67.188 | 73.438 | 1,568.014 | 31.986 | 17.275 | 16.258 | True | False |

### Paired hard minus penalty contrasts

Accuracy changes are percentage points. Confidence intervals use the paired t approximation. Exact signed-rank tests require seven verified pairs and omit exact zero differences.

| Endpoint | Pairs | Mean Δ | SD | 95% CI | W/T/L | Exact p | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wikitext2 | 7 | -0.052 | 0.045 | -0.094 to -0.011 | 6/0/1 | 0.031250 | 0.156250 |
| c4 | 7 | -0.037 | 0.080 | -0.111 to 0.037 | 5/0/2 | 0.296875 | 0.500000 |
| piqa | 7 | -0.446 | 0.418 | -0.833 to -0.060 | 0/3/4 | 0.125000 | 0.500000 |
| hellaswag | 7 | 0.781 | 1.353 | -0.470 to 2.033 | 4/1/2 | 0.250000 | 0.500000 |
| arc_easy | 7 | 1.674 | 2.229 | -0.388 to 3.736 | 5/1/1 | 0.156250 | 0.500000 |
| short decode tok/s | 7 | 0.234 | 0.368 | -0.106 to 0.574 | 6/0/1 | 0.156250 | 0.312500 |
| long decode tok/s | 7 | 0.264 | 0.550 | -0.245 to 0.773 | 5/0/2 | 0.296875 | 0.312500 |

The closed study reported +24.591 MB mean headroom for the hard arm. Across the same pairs, the hard-arm files were 24.493 MB smaller and used 0.149554 fewer eligible bits on average. The arms differ in allocation and file size. These paired outcomes do not identify a causal share attributable to precision, nor do they test equivalence.

## Two-map uniform Q5_K comparison

| Draw | Method | Match | Visits | Bytes | Bits | Mixed − Q5_K MB | Peak MB | Short TTFT ms | Short TPOT ms | Short tok/s | Long TTFT ms | Long TPOT ms | Long tok/s | WikiText-2 PPL | C4 PPL | PIQA % | HellaSwag % | ARC-Easy % | Cap outcomes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026121604 | mixed | matched | 2 | 1,403,574,304 | 5.502232 | -0.139 | 1,597.055 | 414.577 | 62.885 | 16.148 | 2,897.447 | 67.467 | 15.034 | 10.610 | 24.562 | 73.438 | 68.750 | 75.000 | completed within cap/completed within cap |
| 2026121604 | q5_k | matched | 2 | 1,403,208,736 | 5.500000 | -0.139 | 1,597.194 | 432.605 | 60.374 | 16.730 | 2,929.124 | 66.199 | 15.270 | 10.591 | 24.574 | 75.000 | 68.750 | 73.438 | completed within cap/completed within cap |
| 2026121607 | mixed | matched | 2 | 1,403,939,872 | 5.504464 | 0.977 | 1,598.001 | 444.607 | 75.800 | 13.194 | 3,246.800 | 81.034 | 12.341 | 10.611 | 24.541 | 74.219 | 67.969 | 74.219 | completed within cap/completed within cap |
| 2026121607 | q5_k | matched | 2 | 1,403,208,736 | 5.500000 | 0.977 | 1,597.024 | 428.113 | 74.060 | 13.574 | 3,053.953 | 80.649 | 12.438 | 10.591 | 24.574 | 75.000 | 68.750 | 73.438 | completed within cap/completed within cap |

## Optimized OpenVINO GPTQ

Timing uses the vendor in-process boundary. Phase samples are diagnostics; the OS lifetime peak controls cap classification.

| Visit | Peak RAM MB | Commit MB | Short TTFT ms | Short TPOT ms | Short tok/s | Long TTFT ms | Long TPOT ms | Long tok/s | Cap result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| original | 6,968.148 | 8,777.552 | 2,052.150 | 216.256 | 4.625 | 13,636.340 | 247.421 | 4.043 | completed over cap |

The original single visit includes loading and cannot localize the peak to a specific phase.
- arc_easy unavailable. 6,758,760,448 bytes available; 8,500,000,000 required.
- c4 unavailable. 6,758,182,912 bytes available; 8,500,000,000 required.
- deployment-1 unavailable. 7,237,971,968 bytes available; 8,500,000,000 required.
- deployment-2 unavailable. 7,237,951,488 bytes available; 8,500,000,000 required.
- hellaswag unavailable. 6,758,760,448 bytes available; 8,500,000,000 required.
- piqa unavailable. 6,758,567,936 bytes available; 8,500,000,000 required.
- wikitext2 unavailable. 6,758,178,816 bytes available; 8,500,000,000 required.

## Option A expanded native and vendor validation

Perplexity aggregates total NLL over scored tokens. Native NLL is reconstructed at the printed span precision. The manifest includes approximate span-level t intervals and Wilson item intervals by exact artifact.

| Method | Distinct artifacts | WikiText-2 PPL | C4 PPL | PIQA % | HellaSwag % | ARC-Easy % | Draw-method task coverage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| phasecert_de | 7 | 10.139 ± 0.006 | 22.537 ± 0.022 | 73.996 ± 0.671 | 68.638 ± 0.539 | 76.339 ± 0.443 | 35/35 |
| fp16 | 1 | 9.985 ± n/r | 22.209 ± n/r | 74.609 ± n/r | 69.141 ± n/r | 76.562 ± n/r | 5/5 |
| q8_0 | 1 | 9.985 ± n/r | 22.245 ± n/r | 75.391 ± n/r | 69.922 ± n/r | 76.562 ± n/r | 5/5 |
| q4_k | 1 | 10.550 ± n/r | 23.047 ± n/r | 74.609 ± n/r | 67.969 ± n/r | 72.656 ± n/r | 5/5 |
| q5_k | 1 | 10.070 ± n/r | 22.438 ± n/r | 75.000 ± n/r | 69.922 ± n/r | 75.391 ± n/r | 5/5 |
| activation | 1 | 10.130 ± 0.000 | 22.593 ± 0.000 | 75.000 ± 0.000 | 69.141 ± 0.000 | 76.562 ± 0.000 | 35/35 |
| gptq_cpu | 1 | n/r | n/r | n/r | n/r | n/r | 0/5 |

Across-draw SD applies to draw-level method rows. A fixed artifact has no calibration-level SD.

## Encoded search and measured verifier

Configuration B reconstructs the first eligible mixed proposal in the hard arm's saved ordered encoded search. Its deployment receipts are the same artifacts as C.

| Configuration | Compliant draws | Over-cap draws | Confirmed OOMs | Measured rejections | Screen seconds |
| --- | --- | --- | --- | --- | --- |
| A penalty DE | 4 | 3 | 0 | 0 | 0 |
| B encoded-only counterfactual | 7 | 0 | 0 | n/a | n/a |
| C full hard arm | 7 | 0 | 0 | 0 | 395.352 |

The measured gate changed 0 of 7 saved selections. Average screening overhead was 56.479 s per draw.

## Provenance

- Protocol and frozen identities in `runs/manifests/cpu-de-extension-v1-plan.json`.
- Individual scores, request receipts and paired results in `runs/manifests/cpu-de-extension-v1-results.json`.
- Native command, raw output and checkpoint journal in `runs/manifests/cpu-de-extension-v1.json`.
- Reserved TEST inputs are outside this supplementary protocol.

## ARC-Easy sequence-capacity recovery

The native scorer's default four sequence slots rejected frozen item `TIMSS_2003_4_pg29`, which has five options. Invalid commands 189 and 190 are retained. The added native ARC-Easy panel uses `--parallel 5` with the same per-sequence 512-token context and scoring procedure. The original 128 items were reused from their saved receipts. Exact per-item correctness parity on the original panel passed. See `runs/raw/cpu-de-extension-v1/arc-capacity-recovery.json`.
