# PhaseCert-DE consolidated experimental evidence

The closed prospective study uses seven frozen calibration draws. The initial exploratory comparison uses three other draws. Option A and the resident-budget transfer reuse the seven prospective draws. Deployment repeats measure process variability. Optimizer seeds are nested within draws. No analysis treats those repetitions as additional calibration draws.

## A. Closed prospective study

The registered primary endpoint is hard-minus-penalty resident headroom in decimal MB at the 1,600 MB cap. It is a paired seven-draw comparison with a separate one-test family. The effect is positive for each draw. The practical effect is increased measured headroom for the combined search, repair and verification policy.

| Endpoint | Pairs | Mean difference ± SD | 95% paired t interval | Win/Tie/Loss | Exact p | Holm p | Holm p < 0.05 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| working_set_headroom_bytes | 7 | 24.591 ± 16.051 | 9.747 to 39.435 | 7/0/0 | 0.015625 | 0.015625 | yes |

The source contains the prespecified binary results, individual visit receipts and common-budget descriptive rows. At this cap, hard-verified deployment succeeded on seven draws and penalty-only deployment on four. The paired McNemar p-value for deployment success is 0.250000.

Receipt replay verified 588 sensitivity profiles and 840 optimizer runs across seven draws.

[Prospective report](cpu-de-prospective.md) · [Registered analysis](../manifests/cpu-de-prospective-analysis.json) · [Per-draw receipts](../manifests/cpu-de-prospective.json) · [Earlier exploratory study](cpu-de-final.md)

## B. Competitive memory-certificate ablation

The original panel has 16 windows per perplexity corpus and 128 items per classification task. Option A adds a disjoint set of the same size. The 14 GGUF identities and all deployment measurements are the Night 1 competitive pair outputs. Original receipts are reused and only the added data are scored. Perplexity aggregates negative log-likelihood over scored tokens. Native negative log-likelihood is reconstructed at the precision of the printed span perplexities. Accuracy aggregates exact correct counts.

| Arm | Complete artifacts | WikiText-2 PPL | C4 PPL | PIQA % | HellaSwag % | ARC-Easy % | Effective bits | Peak RAM MB | Short tok/s | Long tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hard PhaseCert-DE | 7/7 | 10.108 ± 0.022 | 22.482 ± 0.039 | 74.442 ± 0.209 | 69.252 ± 0.894 | 76.507 ± 0.693 | 5.373 ± 0.089 | 1,576.575 ± 14.656 | 18.115 ± 0.432 | 16.898 ± 0.372 |
| Penalty DE | 7/7 | 10.168 ± 0.031 | 22.512 ± 0.051 | 73.549 ± 0.804 | 68.248 ± 0.922 | 75.391 ± 1.595 | 5.523 ± 0.016 | 1,601.166 ± 2.548 | 17.881 ± 0.644 | 16.634 ± 0.756 |

| Draw | Arm | GGUF hash | WikiText-2 PPL | C4 PPL | PIQA % | HellaSwag % | ARC-Easy % | Effective bits | Peak RAM MB | Short tok/s | Long tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026121603 | Penalty DE | ff01b1222e58 | 10.134 | 22.501 | 73.438 | 68.359 | 75.391 | 5.513 | 1,599.594 | 18.471 | 17.097 |
| 2026121603 | Hard PhaseCert-DE | 6ddd1ee0b966 | 10.114 | 22.494 | 74.609 | 70.312 | 75.781 | 5.321 | 1,567.572 | 18.615 | 17.310 |
| 2026121604 | Penalty DE | 716a11bccdac | 10.169 | 22.437 | 73.438 | 68.359 | 74.609 | 5.511 | 1,599.302 | 17.992 | 16.928 |
| 2026121604 | Hard PhaseCert-DE | 940fb88668d2 | 10.080 | 22.416 | 74.219 | 69.922 | 77.344 | 5.502 | 1,597.661 | 18.047 | 16.773 |
| 2026121605 | Penalty DE | ee1d63f24b76 | 10.152 | 22.499 | 73.438 | 68.359 | 75.000 | 5.516 | 1,599.805 | 18.099 | 16.839 |
| 2026121605 | Hard PhaseCert-DE | c9e6ade99b41 | 10.121 | 22.514 | 74.219 | 68.359 | 76.172 | 5.321 | 1,568.260 | 18.126 | 16.939 |
| 2026121606 | Penalty DE | bd9d257bf3e8 | 10.171 | 22.544 | 72.266 | 69.922 | 77.344 | 5.545 | 1,605.106 | 17.454 | 16.487 |
| 2026121606 | Hard PhaseCert-DE | 83e16234bc69 | 10.113 | 22.486 | 74.219 | 68.750 | 75.781 | 5.321 | 1,568.113 | 18.266 | 17.135 |
| 2026121607 | Penalty DE | 1f6c4bccf8c4 | 10.218 | 22.543 | 75.000 | 67.969 | 74.219 | 5.511 | 1,599.375 | 18.234 | 17.038 |
| 2026121607 | Hard PhaseCert-DE | 9df556a1a639 | 10.076 | 22.445 | 74.609 | 70.312 | 77.344 | 5.504 | 1,598.390 | 18.010 | 16.639 |
| 2026121609 | Penalty DE | feaffc0fe3b1 | 10.196 | 22.588 | 73.828 | 66.797 | 77.734 | 5.518 | 1,600.381 | 18.301 | 17.061 |
| 2026121609 | Hard PhaseCert-DE | 533379f696fc | 10.137 | 22.522 | 74.609 | 68.359 | 76.953 | 5.321 | 1,568.016 | 18.466 | 17.230 |
| 2026121610 | Penalty DE | edff7a74863b | 10.135 | 22.470 | 73.438 | 67.969 | 73.438 | 5.547 | 1,604.602 | 16.618 | 14.985 |
| 2026121610 | Hard PhaseCert-DE | 3634a22b54ba | 10.118 | 22.501 | 74.609 | 68.750 | 76.172 | 5.321 | 1,568.014 | 17.275 | 16.258 |

The supplementary hard-minus-penalty contrasts pair the same artifact-producing draw. Accuracy effects are percentage points. Holm covers these five Option A quality endpoints.

| Endpoint | Pairs | Mean difference ± SD | 95% paired t interval | Win/Tie/Loss | Exact p | Holm p | Holm p < 0.05 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wikitext2 | 7 | -0.059 ± 0.045 | -0.101 to -0.018 | 7/0/0 | 0.015625 | 0.078125 | no |
| c4 | 7 | -0.029 ± 0.046 | -0.072 to 0.014 | 5/0/2 | 0.218750 | 0.406250 | no |
| piqa | 7 | 0.893 ± 0.703 | 0.243 to 1.543 | 6/0/1 | 0.031250 | 0.125000 | no |
| hellaswag | 7 | 1.004 ± 1.232 | -0.135 to 2.144 | 5/1/1 | 0.093750 | 0.281250 | no |
| arc_easy | 7 | 1.116 ± 1.852 | -0.597 to 2.829 | 5/0/2 | 0.203125 | 0.406250 | no |

| Endpoint | Original hard minus penalty | Option A hard minus penalty | Direction |
| --- | --- | --- | --- |
| wikitext2 | -0.052 | -0.059 | same direction |
| c4 | -0.037 | -0.029 | same direction |
| piqa | -0.446 | 0.893 | changed direction |
| hellaswag | 0.781 | 1.004 | same direction |
| arc_easy | 1.674 | 1.116 | same direction |

Night 1 throughput contrasts use the same deployment receipts. The two timings have their own Holm family.

| Endpoint | Pairs | Mean difference ± SD | 95% paired t interval | Win/Tie/Loss | Exact p | Holm p | Holm p < 0.05 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| short | 7 | 0.234 ± 0.368 | -0.106 to 0.574 | 6/0/1 | 0.156250 | 0.312500 | no |
| long | 7 | 0.264 ± 0.550 | -0.245 to 0.773 | 5/0/2 | 0.296875 | 0.312500 | no |

[Original-panel paired findings](cpu-de-extension-v1.md#paired-hard-minus-penalty-contrasts) · [Exact artifact maps and added scoring receipts](../manifests/cpu-de-final-supplement-v1-results.json)

## C. Matched activation sensitivity

The closed 1,600 MB comparison pairs seven draws at the same packed size and format counts, within a 5 MB measured footprint tolerance. The effects are PhaseCert minus activation. Quality and deployment have separate Holm families. Accuracy is in percentage points, latency in ms and decode rate in tokens/s.

| Endpoint | Pairs | Mean difference ± SD | 95% paired t interval | Win/Tie/Loss | Exact p | Holm p | Holm p < 0.05 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wikitext2 | 7 | 0.007 ± 0.016 | -0.008 to 0.022 | 4/0/3 | 0.578125 | 0.578125 | no |
| c4 | 7 | -0.045 ± 0.025 | -0.068 to -0.022 | 7/0/0 | 0.015625 | 0.078125 | no |
| piqa | 7 | -1.004 ± 0.869 | -1.808 to -0.201 | 0/2/5 | 0.062500 | 0.187500 | no |
| hellaswag | 7 | -0.781 ± 0.451 | -1.198 to -0.364 | 0/1/6 | 0.031250 | 0.125000 | no |
| arc_easy | 7 | -0.558 ± 0.743 | -1.245 to 0.129 | 1/1/5 | 0.187500 | 0.375000 | no |

| Endpoint | Pairs | Mean difference ± SD | 95% paired t interval | Win/Tie/Loss | Exact p | Holm p | Holm p < 0.05 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| peak_working_set_bytes | 7 | 0.144 ± 0.480 | -0.300 to 0.588 | 2/0/5 | 0.375000 | 1.000000 | no |
| short_ttft_ms | 7 | 7.293 ± 8.810 | -0.855 to 15.441 | 2/0/5 | 0.109375 | 0.546875 | no |
| short_tpot_ms | 7 | 0.299 ± 0.409 | -0.079 to 0.677 | 1/0/6 | 0.078125 | 0.546875 | no |
| short_decode_tokens_per_second | 7 | -0.098 ± 0.134 | -0.222 to 0.026 | 1/0/6 | 0.078125 | 0.546875 | no |
| long_ttft_ms | 7 | -11.843 ± 42.205 | -50.875 to 27.190 | 4/0/3 | 0.468750 | 1.000000 | no |
| long_tpot_ms | 7 | 0.174 ± 0.548 | -0.332 to 0.681 | 4/0/3 | 0.812500 | 1.000000 | no |
| long_decode_tokens_per_second | 7 | -0.055 ± 0.157 | -0.201 to 0.090 | 4/0/3 | 0.812500 | 1.000000 | no |

[Original matched allocation and visit receipts](cpu-de-prospective.md#b-matched-footprint-comparison)

## D. Matched Q5_K comparisons

Two prespecified mixed artifacts and their uniform Q5_K references had two fresh process visits per method. The two distinct artifact comparisons are descriptive. All eight visits passed the cap and both pairs met the 5 MB measured-footprint tolerance.

| Draw | Status | Packed bytes Δ | Peak MB Δ | WikiText-2 PPL Δ | C4 PPL Δ | Short tok/s Δ | Long tok/s Δ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026121604 | matched | 365568 | -0.139 | 0.019 | -0.011 | -0.582 | -0.236 |
| 2026121607 | matched | 731136 | 0.977 | 0.020 | -0.033 | -0.381 | -0.097 |

[Eight matched Q5_K deployment receipts](cpu-de-extension-v1.md#two-map-uniform-q5_k-comparison)

## E. Option A seven-method panel

The frozen targets are 32 windows per corpus and 256 items per task. PhaseCert-DE has seven calibration draws. The activation control has one distinct artifact shared across seven draws. The fixed references have one artifact each. Available native rows reuse the Night 1 panel.

| Method | Distinct artifacts | WikiText-2 PPL | C4 PPL | PIQA % | HellaSwag % | ARC-Easy % | Coverage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PhaseCert-DE | 7 | 10.139 ± 0.006 | 22.537 ± 0.022 | 73.996 ± 0.671 | 68.638 ± 0.539 | 76.339 ± 0.443 | 7/7 rows |
| FP16 | 1 | 9.985 | 22.209 | 74.609 | 69.141 | 76.562 | 1/1 rows |
| Q8_0 | 1 | 9.985 | 22.245 | 75.391 | 69.922 | 76.562 | 1/1 rows |
| Q4_K | 1 | 10.550 | 23.047 | 74.609 | 67.969 | 72.656 | 1/1 rows |
| Q5_K | 1 | 10.070 | 22.438 | 75.000 | 69.922 | 75.391 | 1/1 rows |
| Activation sensitivity | 1 | 10.130 ± 0.000 | 22.593 ± 0.000 | 75.000 ± 0.000 | 69.141 ± 0.000 | 76.562 ± 0.000 | 7/7 rows |
| OpenVINO GPTQ Int4 | 1 | n/r | n/r | n/r | n/r | n/r | 0/5 tasks |

[Frozen Option A inputs](../../runs/raw/cpu-de-extension-v1/validation/inputs.json) · [Native Option A replay](cpu-de-extension-v1.md#option-a-expanded-native-and-vendor-validation)

## F. Resident-memory budget transfer

The 1,600 MB figures below use the archived competitive comparison. The 1,500 and 1,700 MB figures use the same seven calibration draws and original-panel quality. Valid deployment pairs use both independent process observations. Over-cap completed models remain in the descriptive quality and speed summaries.

| Cap MB | Method | Within cap | Over-cap draws | OOM draws | Peak MB | WikiText-2 PPL | C4 PPL | PIQA % | HellaSwag % | ARC-Easy % | Short tok/s | Long tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1500 | Hard PhaseCert-DE | 7/7 | 0 | 0 | 1,497.929 ± 0.208 | 10.821 ± 0.025 | 24.971 ± 0.034 | 74.777 ± 0.743 | 67.188 ± 0.638 | 73.661 ± 1.670 | 18.760 ± 0.203 | 17.485 ± 0.151 |
| 1500 | Penalty DE | 0/7 | 7 | 0 | 1,503.985 ± 0.207 | 10.794 ± 0.037 | 24.942 ± 0.059 | 74.665 ± 0.615 | 67.188 ± 0.902 | 71.429 ± 2.249 | 18.746 ± 0.250 | 17.449 ± 0.162 |
| 1500 | Count-adjusted activation | 7/7 | 0 | 0 | 1,498.001 ± 0.114 | 10.831 ± 0.000 | 25.123 ± 0.000 | 77.344 ± 0.000 | 67.969 ± 0.000 | 71.094 ± 0.000 | 18.790 ± 0.220 | 17.478 ± 0.215 |
| 1600 | Hard PhaseCert-DE | 7/7 | 0 | 0 | 1,576.575 ± 14.656 | 10.645 ± 0.027 | 24.632 ± 0.062 | 74.107 ± 0.539 | 67.634 ± 0.886 | 73.884 ± 0.886 | 18.115 ± 0.432 | 16.898 ± 0.372 |
| 1600 | Penalty DE | 4/7 | 3 | 0 | 1,601.166 ± 2.548 | 10.697 ± 0.025 | 24.670 ± 0.076 | 74.554 ± 0.615 | 66.853 ± 0.994 | 72.210 ± 2.156 | 17.881 ± 0.644 | 16.634 ± 0.756 |
| 1700 | Hard PhaseCert-DE | 7/7 | 0 | 0 | 1,665.737 ± 0.087 | 10.554 ± 0.015 | 24.471 ± 0.024 | 75.223 ± 0.381 | 68.080 ± 1.051 | 73.326 ± 1.051 | 18.011 ± 0.082 | 16.624 ± 0.138 |
| 1700 | Penalty DE | 5/7 | 2 | 0 | 1,697.485 ± 5.472 | 10.585 ± 0.023 | 24.501 ± 0.063 | 74.888 ± 0.295 | 67.746 ± 0.979 | 72.991 ± 1.486 | 17.794 ± 0.156 | 16.585 ± 0.108 |
| 1700 | Count-adjusted activation | 7/7 | 0 | 0 | 1,665.698 ± 0.111 | 10.564 ± 0.000 | 24.511 ± 0.000 | 75.000 ± 0.000 | 67.188 ± 0.000 | 75.000 ± 0.000 | 17.943 ± 0.181 | 16.767 ± 0.050 |

Hard-minus-penalty headroom is in decimal MB. The supplementary headroom tests use the deployment family for each budget. The registered 1,600 MB primary test is shown in section A.

| Endpoint | Pairs | Mean difference ± SD | 95% paired t interval | Win/Tie/Loss | Exact p | Holm p | Holm p < 0.05 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1500000000 MB | 7 | 6.056 ± 0.197 | 5.873 to 6.238 | 7/0/0 | 0.015625 | 0.109375 | no |
| 1700000000 MB | 7 | 31.748 ± 5.466 | 26.692 to 36.803 | 7/0/0 | 0.015625 | 0.109375 | no |

| Cap MB | Control | Binary endpoint | Pairs | Hard only | Control only | Exact McNemar p | Holm p | Holm p < 0.05 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1500 | Penalty DE | eligible | 7 | 7 | 0 | 0.015625 | 0.046875 | yes |
| 1500 | Penalty DE | oom | 7 | 0 | 0 | 1.000000 | 1.000000 | no |
| 1500 | Penalty DE | violation | 7 | 0 | 7 | 0.015625 | 0.046875 | yes |
| 1500 | Count-adjusted activation | eligible | 7 | 0 | 0 | 1.000000 | 1.000000 | no |
| 1500 | Count-adjusted activation | oom | 7 | 0 | 0 | 1.000000 | 1.000000 | no |
| 1500 | Count-adjusted activation | violation | 7 | 0 | 0 | 1.000000 | 1.000000 | no |
| 1600 | Penalty DE | eligible | 7 | 3 | 0 | 0.250000 | 0.750000 | no |
| 1600 | Penalty DE | oom | 7 | 0 | 0 | 1.000000 | 1.000000 | no |
| 1600 | Penalty DE | violation | 7 | 0 | 3 | 0.250000 | 0.750000 | no |
| 1700 | Penalty DE | eligible | 7 | 2 | 0 | 0.500000 | 1.000000 | no |
| 1700 | Penalty DE | oom | 7 | 0 | 0 | 1.000000 | 1.000000 | no |
| 1700 | Penalty DE | violation | 7 | 0 | 2 | 0.500000 | 1.000000 | no |
| 1700 | Count-adjusted activation | eligible | 7 | 0 | 0 | 1.000000 | 1.000000 | no |
| 1700 | Count-adjusted activation | oom | 7 | 0 | 0 | 1.000000 | 1.000000 | no |
| 1700 | Count-adjusted activation | violation | 7 | 0 | 0 | 1.000000 | 1.000000 | no |

[All per-budget tests, raw effects, intervals and sample counts](cpu-de-budget-v1.md#exploratory-paired-results) · [Allocation and request timing](cpu-de-budget-v1.md#allocation-and-request-timing)

## G. Isolated measured-verifier contribution

| Cap MB | Hard within | Penalty within | Selections changed | Uniform skips | Measured screens | Screening seconds |
| --- | --- | --- | --- | --- | --- | --- |
| 1500 | 7 | 0 | 0 | 0 | 7 | 401.495 |
| 1600 | 7 | 4 | 0 | 5 | 7 | 395.352 |
| 1700 | 7 | 5 | 7 | 0 | 14 | 773.278 |

At 1,700 MB each initial candidate passed the encoded-byte rule and exceeded the measured resident cap. Every second screened candidate passed, matched its returned GGUF hash and passed two independent process visits. The seven fallback screens took 384.12 s. The five historical 1,600 MB uniform skips occurred before measurement.

| Draw | Initial map | Initial peak MB | Fallback map | Screen peak MB | Independent peaks MB |
| --- | --- | --- | --- | --- | --- |
| 2026121603 | fc1067010127 | 1,702.916 | 3a759019353f | 1,665.950 | 1,665.790 / 1,665.733 |
| 2026121604 | a0a6cc979203 | 1,702.674 | 6ba11e6ae5db | 1,665.864 | 1,665.741 / 1,665.917 |
| 2026121605 | cc4098746340 | 1,702.715 | 8c9a876c74e1 | 1,665.675 | 1,665.774 / 1,665.765 |
| 2026121606 | bc264c7ee44b | 1,702.769 | ecb93674c6a3 | 1,665.417 | 1,665.929 / 1,665.634 |
| 2026121607 | e1098ffb50e0 | 1,703.018 | 736d0d950485 | 1,665.704 | 1,665.577 / 1,665.532 |
| 2026121609 | 6930d31af1a7 | 1,702.867 | 9707beadffbd | 1,665.466 | 1,665.458 / 1,665.978 |
| 2026121610 | 4375ac2f2cb7 | 1,703.236 | 8c477cf64a90 | 1,665.655 | 1,665.671 / 1,665.819 |

[All cap-scoped screening and independent acceptance receipts](../manifests/cpu-de-budget-v1-results.json)

## H. Optimizer performance and component ablations

The prospective optimizer study nests 30 seeds per arm within each of seven draws. Component effects pair draw means. First hit is in generations, gap area and final gap are in integer surrogate objective units, and runtime is in seconds per optimizer run. Each of the four arms reached the independent MILP surrogate optimum on 210/210 runs. The earlier fixed-profile 30-seed experiment and three exploratory calibration draws have separate evidence.

### Adaptive vs fixed

| Endpoint | Pairs | Mean difference ± SD | 95% paired t interval | Win/Tie/Loss | Exact p | Holm p | Holm p < 0.05 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_mutation/first_hit | 7 | -4.914 ± 0.851 | -5.701 to -4.127 | 7/0/0 | 0.015625 | 0.093750 | no |
| fixed_mutation/gap_area | 7 | -42,152.878 ± 13,942.339 | -55,047.392 to -29,258.365 | 7/0/0 | 0.015625 | 0.093750 | no |
| fixed_mutation/final_gap | 7 | 0.000 ± 0.000 | 0.000 to 0.000 | 0/7/0 | n/r | n/r | n/r |
| fixed_mutation/infeasible_fraction | 7 | -3.792 ± 0.315 | -4.083 to -3.501 | 7/0/0 | 0.015625 | 0.093750 | no |
| fixed_mutation/repair_moves | 7 | -308.324 ± 26.089 | -332.452 to -284.196 | 7/0/0 | 0.015625 | 0.093750 | no |
| fixed_mutation/seconds | 7 | -0.005 ± 0.004 | -0.009 to -0.002 | 7/0/0 | 0.015625 | 0.093750 | no |

### Optimizer controls exploratory

| Endpoint | Pairs | Mean difference ± SD | 95% paired t interval | Win/Tie/Loss | Exact p | Holm p | Holm p < 0.05 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| plain_repair/first_hit | 7 | -0.019 ± 0.038 | -0.054 to 0.016 | 2/5/0 | 0.500000 | 1.000000 | no |
| plain_repair/gap_area | 7 | 1,170.543 ± 2,289.562 | -946.949 to 3,288.035 | 0/5/2 | 0.500000 | 1.000000 | no |
| plain_repair/final_gap | 7 | 0.000 ± 0.000 | 0.000 to 0.000 | 0/7/0 | n/r | n/r | n/r |
| plain_repair/infeasible_fraction | 7 | 0.052 ± 0.107 | -0.047 to 0.151 | 0/3/4 | 0.125000 | 0.750000 | no |
| plain_repair/repair_moves | 7 | 2.524 ± 5.599 | -2.654 to 7.702 | 0/3/4 | 0.125000 | 0.750000 | no |
| plain_repair/seconds | 7 | 0.005 ± 0.002 | 0.003 to 0.007 | 0/0/7 | 0.015625 | 0.187500 | no |
| random_search/first_hit | 7 | -9.281 ± 3.063 | -12.114 to -6.448 | 7/0/0 | 0.015625 | 0.187500 | no |
| random_search/gap_area | 7 | 9,506.591 ± 6,124.977 | 3,841.932 to 15,171.250 | 0/0/7 | 0.015625 | 0.187500 | no |
| random_search/final_gap | 7 | 0.000 ± 0.000 | 0.000 to 0.000 | 0/7/0 | n/r | n/r | n/r |
| random_search/infeasible_fraction | 7 | -87.495 ± 0.509 | -87.965 to -87.024 | 7/0/0 | 0.015625 | 0.187500 | no |
| random_search/repair_moves | 7 | -63,461.971 ± 39.094 | -63,498.127 to -63,425.816 | 7/0/0 | 0.015625 | 0.187500 | no |
| random_search/seconds | 7 | -1.165 ± 0.176 | -1.328 to -1.002 | 7/0/0 | 0.015625 | 0.187500 | no |

[Optimizer protocol, arm means and all contrasts](cpu-de-prospective.md#c-optimizer-component-confirmation) · [Separate fixed-profile 30-seed evidence](cpu-de-optimizer.md)

## I. Optimized GPTQ CPU measurements

| Visit | Compatibility | 1,600 MB gate | Peak MB | Commit MB | Short TTFT ms | Short TPOT ms | Short tok/s | Long TTFT ms | Long TPOT ms | Long tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | reference | completed over cap | 6,968.148 | 8,777.552 | 2,052.150 | 216.256 | 4.625 | 13,636.340 | 247.421 | 4.043 |

| Compatible visits | Peak MB | Commit MB | Short TTFT ms | Short TPOT ms | Short tok/s | Long TTFT ms | Long TPOT ms | Long tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 6,968.148 | 8,777.552 | 2,052.150 | 216.256 | 4.625 | 13,636.340 | 247.421 | 4.043 |

The original receipt measures the lifetime peak including loading. It has no phase-resolved measurement for attributing the observed peak or estimating visit-to-visit SD.

The vendor checkpoint has a separately pinned revision. Its exact dense source and calibration are unattested. Vendor timing uses an in-process inference boundary. The archived model parity stage and the small backend-readiness probe document compressed AVX-512 execution.

| Admission check (EAT) | Available GB | Required GB | Decision |
| --- | --- | --- | --- |
| 2026-12-16 09:17:29 | 5.608 | 8.500 | below RAM admission floor |
| 2026-12-16 10:24:22 | 6.888 | 8.500 | below RAM admission floor |

[Pinned GPTQ raw receipt index](../manifests/cpu-gptq-packed-ov.json) · [Checkpoint and compressed-kernel readiness](../../runs/raw/cpu-de-final-supplement-v1/backend-readiness.json)

## Instructor-feedback coverage

| Requested evidence | Status | Boundary |
| --- | --- | --- |
| Native and CPU GPTQ original-panel baselines | Measured | One archived optimized GPTQ process visit. Native timing uses a different request boundary. |
| Option A seven-method comparison | Partial | Separate frozen validation panel with GPTQ coverage shown above. |
| Significant, practically relevant memory endpoint | Supported | Registered 1,600 MB headroom and supplementary 1,500 MB compliance. |
| Attribution to the measured verifier | Supported at 1,700 MB | Seven encoded-pass candidates rejected and seven verified fallbacks. |
| Predictive-quality superiority | Unestablished | Report all paired quality directions, intervals and adjusted decisions. |
| Optimizer and component evidence | Measured | Four arms and exact reference. Equal final surrogate fitness. |
| Exact live resident limit | Unverified | P4 applies to the measured artifact and workload at the stipulated OS lifetime-peak gate. |

## Scope of P1–P5

| Property | Verified scope |
| --- | --- |
| P1 | The proposed DE allocates without gradients on precision choices. |
| P2 | Each eligible block has four legal precision formats. |
| P3 | The journals report scored proposals, optimizer time, packing time, and measurement cost. |
| P4 | A returned hard allocation must satisfy the explicit measured budget for the exact artifact and workload. |
| P5 | The purpose-built DE and its component controls use the original search and repair rules. |

## Session evidence

Option A ablation completed 14/14 artifacts and verified 154/154 added scoring pieces. The seven-method panel includes 0/5 GPTQ tasks and 0/2 additional GPTQ deployment visits.

Runner elapsed across admitted attempts was 1.120 h. Retained final-session raw files occupy 2.016 MB.

[Frozen final-session protocol](../manifests/cpu-de-final-supplement-v1-plan.json) · [Consolidated manifest and receipts](../manifests/cpu-de-final-supplement-v1-results.json)

Existing budget figures

- [cpu-de-budget-v1-compliance.svg](cpu-de-budget-v1-compliance.svg)
- [cpu-de-budget-v1-memory-c4.svg](cpu-de-budget-v1-memory-c4.svg)
- [cpu-de-budget-v1-memory-throughput.svg](cpu-de-budget-v1-memory-throughput.svg)
- [cpu-de-budget-v1-memory-wikitext2.svg](cpu-de-budget-v1-memory-wikitext2.svg)
