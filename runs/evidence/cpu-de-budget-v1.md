# PhaseCert-DE transfer across resident-memory budgets

This supplementary analysis reuses the seven frozen calibration draws. The 1,600 MB competitive ablation is the cross-budget anchor. Its separate matched-footprint experiment had a fixed six-Q4_K/22-Q5_K allocation and an activation control with the same packed bytes. The 1,500 and 1,700 MB competitive runs retain the same optimizer, penalty and fallback schedule as the 1,600 MB competitive run. Count-adjusted activation rows are common-budget controls. They require separate measured evidence for any match claim.

## Common-budget results

Means ± sample SD use the draw as the unit. Deployment means use draws with both observations completed. Quality includes all scored returned models, including over-cap completions. Cap status uses every independent visit. No eligible output combines no returned artifact with returned artifacts that failed independent verification. Unavailable controls and unfinished draws are separate.

| Budget MB | Method | Within/scheduled | Returned | Over cap | OOM | No artifact | No eligible | Unavailable | Peak MB | Commit MB | Headroom MB | Wiki PPL | C4 PPL | PIQA % | HellaSwag % | ARC-Easy % | Short tok/s | Long tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1500 | Hard PhaseCert-DE | 7/7 | 7 | 0 | 0 | 0 | 0 | 0 | 1497.929 ± 0.208 | 1555.620 ± 0.107 | 2.071 ± 0.208 | 10.821 ± 0.025 | 24.971 ± 0.034 | 74.777 ± 0.743 | 67.188 ± 0.638 | 73.661 ± 1.670 | 18.760 ± 0.203 | 17.485 ± 0.151 |
| 1500 | Penalty DE | 0/7 | 7 | 7 | 0 | 0 | 7 | 0 | 1503.985 ± 0.207 | 1561.654 ± 0.162 | -3.985 ± 0.207 | 10.794 ± 0.037 | 24.942 ± 0.059 | 74.665 ± 0.615 | 67.188 ± 0.902 | 71.429 ± 2.249 | 18.746 ± 0.250 | 17.449 ± 0.162 |
| 1500 | Count-adjusted activation | 7/7 | 7 | 0 | 0 | 0 | 0 | 0 | 1498.001 ± 0.114 | 1555.560 ± 0.044 | 1.999 ± 0.114 | 10.831 ± 0.000 | 25.123 ± 0.000 | 77.344 ± 0.000 | 67.969 ± 0.000 | 71.094 ± 0.000 | 18.790 ± 0.220 | 17.478 ± 0.215 |
| 1600 | Hard PhaseCert-DE | 7/7 | 7 | 0 | 0 | 0 | 0 | 0 | 1576.575 ± 14.656 | 1634.559 ± 14.577 | 23.425 ± 14.656 | 10.645 ± 0.027 | 24.632 ± 0.062 | 74.107 ± 0.539 | 67.634 ± 0.886 | 73.884 ± 0.886 | 18.115 ± 0.432 | 16.898 ± 0.372 |
| 1600 | Penalty DE | 4/7 | 7 | 3 | 0 | 0 | 3 | 0 | 1601.166 ± 2.548 | 1659.168 ± 2.710 | -1.166 ± 2.548 | 10.697 ± 0.025 | 24.670 ± 0.076 | 74.554 ± 0.615 | 66.853 ± 0.994 | 72.210 ± 2.156 | 17.881 ± 0.644 | 16.634 ± 0.756 |
| 1700 | Hard PhaseCert-DE | 7/7 | 7 | 0 | 0 | 0 | 0 | 0 | 1665.737 ± 0.087 | 1723.529 ± 0.069 | 34.263 ± 0.087 | 10.554 ± 0.015 | 24.471 ± 0.024 | 75.223 ± 0.381 | 68.080 ± 1.051 | 73.326 ± 1.051 | 18.011 ± 0.082 | 16.624 ± 0.138 |
| 1700 | Penalty DE | 5/7 | 7 | 2 | 0 | 0 | 2 | 0 | 1697.485 ± 5.472 | 1755.537 ± 5.516 | 2.515 ± 5.472 | 10.585 ± 0.023 | 24.501 ± 0.063 | 74.888 ± 0.295 | 67.746 ± 0.979 | 72.991 ± 1.486 | 17.794 ± 0.156 | 16.585 ± 0.108 |
| 1700 | Count-adjusted activation | 7/7 | 7 | 0 | 0 | 0 | 0 | 0 | 1665.698 ± 0.111 | 1723.546 ± 0.106 | 34.302 ± 0.111 | 10.564 ± 0.000 | 24.511 ± 0.000 | 75.000 ± 0.000 | 67.188 ± 0.000 | 75.000 ± 0.000 | 17.943 ± 0.181 | 16.767 ± 0.050 |

## Reference measurements

Fixed controls and the historical activation control are shown using the archived raw observations. Changing a cap reclassifies the same observations. It adds no repeated process visits.

| Budget MB | Archived reference | Visits | All within cap | Peak MB | Wiki PPL | C4 PPL | Short tok/s | Long tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1500 | FP16 | 2 | False | 3746.671 ± 0.495 | 10.495 | 24.227 | 10.663 ± 0.019 | 10.146 ± 0.107 |
| 1500 | Uniform Q8_0 | 2 | False | 2085.044 ± 0.104 | 10.483 | 24.304 | 15.265 ± 0.295 | 14.722 ± 0.170 |
| 1500 | Uniform Q4_K | 2 | True | 1429.869 ± 0.573 | 11.046 | 25.277 | 19.615 ± 0.109 | 18.205 ± 0.334 |
| 1500 | Uniform Q5_K | 2 | False | 1597.264 ± 0.041 | 10.591 | 24.574 | 17.134 ± 0.971 | 16.378 ± 0.549 |
| 1500 | Optimized GPTQ | 1 | False | 6968.148 | 11.624 | 25.974 | 4.625 | 4.043 |
| 1500 | Original activation | 14 | 0/7 | 1562.095 ± 0.325 | 10.667 | 24.753 | 18.222 ± 0.298 | 16.998 ± 0.238 |
| 1600 | FP16 | 2 | False | 3746.671 ± 0.495 | 10.495 | 24.227 | 10.663 ± 0.019 | 10.146 ± 0.107 |
| 1600 | Uniform Q8_0 | 2 | False | 2085.044 ± 0.104 | 10.483 | 24.304 | 15.265 ± 0.295 | 14.722 ± 0.170 |
| 1600 | Uniform Q4_K | 2 | True | 1429.869 ± 0.573 | 11.046 | 25.277 | 19.615 ± 0.109 | 18.205 ± 0.334 |
| 1600 | Uniform Q5_K | 2 | True | 1597.264 ± 0.041 | 10.591 | 24.574 | 17.134 ± 0.971 | 16.378 ± 0.549 |
| 1600 | Optimized GPTQ | 1 | False | 6968.148 | 11.624 | 25.974 | 4.625 | 4.043 |
| 1600 | Original activation | 14 | 7/7 | 1562.095 ± 0.325 | 10.667 | 24.753 | 18.222 ± 0.298 | 16.998 ± 0.238 |
| 1700 | FP16 | 2 | False | 3746.671 ± 0.495 | 10.495 | 24.227 | 10.663 ± 0.019 | 10.146 ± 0.107 |
| 1700 | Uniform Q8_0 | 2 | False | 2085.044 ± 0.104 | 10.483 | 24.304 | 15.265 ± 0.295 | 14.722 ± 0.170 |
| 1700 | Uniform Q4_K | 2 | True | 1429.869 ± 0.573 | 11.046 | 25.277 | 19.615 ± 0.109 | 18.205 ± 0.334 |
| 1700 | Uniform Q5_K | 2 | True | 1597.264 ± 0.041 | 10.591 | 24.574 | 17.134 ± 0.971 | 16.378 ± 0.549 |
| 1700 | Optimized GPTQ | 1 | False | 6968.148 | 11.624 | 25.974 | 4.625 | 4.043 |
| 1700 | Original activation | 14 | 7/7 | 1562.095 ± 0.325 | 10.667 | 24.753 | 18.222 ± 0.298 | 16.998 ± 0.238 |

## Allocation and request timing

| Budget MB | Method | Q4_K blocks | Q5_K blocks | Q6_K blocks | Q8_0 blocks | Bits | File MB | Short TTFT ms | Short TPOT ms | Long TTFT ms | Long TPOT ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1500 | Hard PhaseCert-DE | 17.000 ± 0.000 | 11.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 4.893 ± 0.000 | 1303.774 ± 0.000 | 487.464 ± 10.951 | 53.333 ± 0.589 | 3648.003 ± 20.910 | 57.224 ± 0.510 |
| 1500 | Penalty DE | 16.714 ± 0.488 | 10.571 ± 0.976 | 0.714 ± 0.488 | 0.000 ± 0.000 | 4.930 ± 0.001 | 1309.884 ± 0.178 | 483.339 ± 13.669 | 53.370 ± 0.732 | 3639.713 ± 54.808 | 57.343 ± 0.564 |
| 1500 | Count-adjusted activation | 17.000 ± 0.000 | 11.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 4.893 ± 0.000 | 1303.774 ± 0.000 | 490.817 ± 16.059 | 53.263 ± 0.664 | 3662.335 ± 24.089 | 57.247 ± 0.743 |
| 1600 | Hard PhaseCert-DE | 4.000 ± 1.732 | 23.571 ± 1.134 | 0.429 ± 0.787 | 0.000 ± 0.000 | 5.373 ± 0.089 | 1382.476 ± 14.538 | 414.163 ± 9.564 | 55.289 ± 1.472 | 2952.455 ± 86.168 | 59.269 ± 1.448 |
| 1600 | Penalty DE | 7.143 ± 0.900 | 14.571 ± 1.618 | 5.714 ± 1.380 | 0.571 ± 0.535 | 5.523 ± 0.016 | 1406.969 ± 2.582 | 443.099 ± 8.567 | 56.072 ± 2.271 | 3189.918 ± 131.278 | 60.326 ± 3.170 |
| 1700 | Hard PhaseCert-DE | 0.000 ± 0.000 | 17.000 ± 0.000 | 11.000 ± 0.000 | 0.000 ± 0.000 | 5.917 ± 0.000 | 1471.570 ± 0.000 | 436.826 ± 8.202 | 55.534 ± 0.261 | 2940.124 ± 19.334 | 60.191 ± 0.523 |
| 1700 | Penalty DE | 2.429 ± 0.787 | 13.429 ± 1.902 | 8.714 ± 1.604 | 3.429 ± 0.535 | 6.111 ± 0.034 | 1503.322 ± 5.558 | 506.455 ± 19.323 | 56.236 ± 0.523 | 3580.876 ± 90.774 | 60.327 ± 0.416 |
| 1700 | Count-adjusted activation | 0.000 ± 0.000 | 17.000 ± 0.000 | 11.000 ± 0.000 | 0.000 ± 0.000 | 5.917 ± 0.000 | 1471.570 ± 0.000 | 430.481 ± 13.826 | 55.769 ± 0.587 | 2940.882 ± 32.545 | 59.651 ± 0.186 |

## Approximately matched footprints

This separate descriptive check uses the historical 5 MB margin on the two-visit mean and requires every independent visit of both methods to fit. The new control has the selected hard-arm format counts when a two-format activation ranking is available.

| Budget MB | Draw | Comparison | Match status | Hard minus control MB | Equal file bytes |
| --- | --- | --- | --- | --- | --- |
| 1500 | 2026121603 | adjusted activation control | matched | -0.200704 | True |
| 1500 | 2026121604 | adjusted activation control | matched | -0.188416 | True |
| 1500 | 2026121605 | adjusted activation control | matched | -0.288768 | True |
| 1500 | 2026121606 | adjusted activation control | matched | -0.382976 | True |
| 1500 | 2026121607 | adjusted activation control | matched | 0.120832 | True |
| 1500 | 2026121609 | adjusted activation control | matched | 0.075776 | True |
| 1500 | 2026121610 | adjusted activation control | matched | 0.362496 | True |
| 1700 | 2026121603 | adjusted activation control | matched | 0.256000 | True |
| 1700 | 2026121604 | adjusted activation control | matched | 0.073728 | True |
| 1700 | 2026121605 | adjusted activation control | matched | 0.018432 | True |
| 1700 | 2026121606 | adjusted activation control | matched | 0.198656 | True |
| 1700 | 2026121607 | adjusted activation control | matched | -0.223232 | True |
| 1700 | 2026121609 | adjusted activation control | matched | -0.081920 | True |
| 1700 | 2026121610 | adjusted activation control | matched | 0.030720 | True |
| 1600 | 2026121603 | original matched experiment | matched | -0.006144 | True |
| 1600 | 2026121604 | original matched experiment | matched | 0.673792 | True |
| 1600 | 2026121605 | original matched experiment | matched | 0.618496 | True |
| 1600 | 2026121606 | original matched experiment | matched | 0.299008 | True |
| 1600 | 2026121607 | original matched experiment | matched | -0.759808 | True |
| 1600 | 2026121609 | original matched experiment | matched | 0.155648 | True |
| 1600 | 2026121610 | original matched experiment | matched | 0.026624 | True |

## Paired changes from the 1,600 MB competitive operating point

Each difference uses the same calibration draw and competitive method. Coverage can vary by metric. Intervals are paired t intervals. These cross-cap contrasts are descriptive.

| Budget MB | Method | Metric | Pairs | Mean change ± SD | 95% CI |
| --- | --- | --- | --- | --- | --- |
| 1500 | Hard PhaseCert-DE | file_bytes | 7 | -78.702 ± 14.538 | -92.1472 to -65.2559 |
| 1500 | Hard PhaseCert-DE | effective_bits | 7 | -0.481 ± 0.089 | -0.5626 to -0.3984 |
| 1500 | Hard PhaseCert-DE | peak_working_set_bytes | 7 | -78.646 ± 14.663 | -92.2078 to -65.0850 |
| 1500 | Hard PhaseCert-DE | wikitext2 | 7 | 0.176 ± 0.045 | 0.1339 to 0.2176 |
| 1500 | Hard PhaseCert-DE | c4 | 7 | 0.338 ± 0.086 | 0.2584 to 0.4178 |
| 1500 | Hard PhaseCert-DE | piqa | 7 | 0.670 ± 1.229 | -0.4673 to 1.8066 |
| 1500 | Hard PhaseCert-DE | hellaswag | 7 | -0.446 ± 0.762 | -1.1516 to 0.2587 |
| 1500 | Hard PhaseCert-DE | arc_easy | 7 | -0.223 ± 2.003 | -2.0754 to 1.6290 |
| 1500 | Hard PhaseCert-DE | short_decode_tokens_per_second | 7 | 0.645 ± 0.407 | 0.2686 to 1.0208 |
| 1500 | Hard PhaseCert-DE | long_decode_tokens_per_second | 7 | 0.587 ± 0.426 | 0.1929 to 0.9804 |
| 1500 | Penalty DE | file_bytes | 7 | -97.084 ± 2.531 | -99.4256 to -94.7432 |
| 1500 | Penalty DE | effective_bits | 7 | -0.593 ± 0.015 | -0.6071 to -0.5785 |
| 1500 | Penalty DE | peak_working_set_bytes | 7 | -97.182 ± 2.538 | -99.5291 to -94.8343 |
| 1500 | Penalty DE | wikitext2 | 7 | 0.097 ± 0.049 | 0.0513 to 0.1423 |
| 1500 | Penalty DE | c4 | 7 | 0.272 ± 0.124 | 0.1571 to 0.3872 |
| 1500 | Penalty DE | piqa | 7 | 0.112 ± 0.949 | -0.7663 to 0.9895 |
| 1500 | Penalty DE | hellaswag | 7 | 0.335 ± 1.617 | -1.1610 to 1.8306 |
| 1500 | Penalty DE | arc_easy | 7 | -0.781 ± 2.511 | -3.1039 to 1.5414 |
| 1500 | Penalty DE | short_decode_tokens_per_second | 7 | 0.865 ± 0.826 | 0.1008 to 1.6286 |
| 1500 | Penalty DE | long_decode_tokens_per_second | 7 | 0.816 ± 0.779 | 0.0955 to 1.5357 |
| 1700 | Hard PhaseCert-DE | file_bytes | 7 | 89.094 ± 14.538 | 75.6485 to 102.5398 |
| 1700 | Hard PhaseCert-DE | effective_bits | 7 | 0.544 ± 0.089 | 0.4619 to 0.6261 |
| 1700 | Hard PhaseCert-DE | peak_working_set_bytes | 7 | 89.162 ± 14.689 | 75.5769 to 102.7466 |
| 1700 | Hard PhaseCert-DE | wikitext2 | 7 | -0.091 ± 0.030 | -0.1193 to -0.0632 |
| 1700 | Hard PhaseCert-DE | c4 | 7 | -0.162 ± 0.068 | -0.2248 to -0.0988 |
| 1700 | Hard PhaseCert-DE | piqa | 7 | 1.116 ± 0.418 | 0.7299 to 1.5023 |
| 1700 | Hard PhaseCert-DE | hellaswag | 7 | 0.446 ± 1.617 | -1.0494 to 1.9422 |
| 1700 | Hard PhaseCert-DE | arc_easy | 7 | -0.558 ± 1.476 | -1.9235 to 0.8074 |
| 1700 | Hard PhaseCert-DE | short_decode_tokens_per_second | 7 | -0.104 ± 0.415 | -0.4874 to 0.2794 |
| 1700 | Hard PhaseCert-DE | long_decode_tokens_per_second | 7 | -0.274 ± 0.357 | -0.6038 to 0.0559 |
| 1700 | Penalty DE | file_bytes | 7 | 96.353 ± 5.322 | 91.4311 to 101.2755 |
| 1700 | Penalty DE | effective_bits | 7 | 0.588 ± 0.032 | 0.5583 to 0.6184 |
| 1700 | Penalty DE | peak_working_set_bytes | 7 | 96.318 ± 5.232 | 91.4793 to 101.1567 |
| 1700 | Penalty DE | wikitext2 | 7 | -0.113 ± 0.036 | -0.1458 to -0.0794 |
| 1700 | Penalty DE | c4 | 7 | -0.168 ± 0.130 | -0.2885 to -0.0481 |
| 1700 | Penalty DE | piqa | 7 | 0.335 ± 0.615 | -0.2337 to 0.9033 |
| 1700 | Penalty DE | hellaswag | 7 | 0.893 ± 1.385 | -0.3881 to 2.1738 |
| 1700 | Penalty DE | arc_easy | 7 | 0.781 ± 2.344 | -1.3864 to 2.9489 |
| 1700 | Penalty DE | short_decode_tokens_per_second | 7 | -0.087 ± 0.625 | -0.6655 to 0.4910 |
| 1700 | Penalty DE | long_decode_tokens_per_second | 7 | -0.049 ± 0.724 | -0.7181 to 0.6202 |

## Contribution of measured verification

| Budget MB | Complete draws | Changed selections | Uniform skips | Over-cap screens | Failed screens | Fallback screens | Screen seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1500 | 7 | 0 | 0 | 0 | 0 | 0 | 401.50 |
| 1600 | 7 | 0 | 5 | 0 | 0 | 5 | 395.35 |
| 1700 | 7 | 7 | 0 | 7 | 0 | 7 | 773.28 |

A uniform skip occurs before measurement. A verifier rejection in the over-cap column requires a measured completion above the threshold. The manifest records the encoded-only counterfactual, selected map and initial candidate identity for each draw, along with every screen and independent deployment receipt.

## Exploratory paired results

Hard minus control. Accuracy differences are percentage points and headroom differences are MB. Signed-rank tests use seven complete draws. Paired t intervals describe mean differences. Holm correction is applied within each cap, comparison and endpoint family.

| Budget MB | Control | Endpoint | Pairs | Mean difference ± SD | 95% CI | W/T/L | Exact p | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1500 | Penalty DE | wikitext2 | 7 | 0.026 ± 0.048 | -0.0179 to 0.0709 | 2/0/5 | 0.156250 | 0.625000 |
| 1500 | Penalty DE | c4 | 7 | 0.029 ± 0.058 | -0.0245 to 0.0822 | 2/0/5 | 0.218750 | 0.656250 |
| 1500 | Penalty DE | piqa | 7 | 0.112 ± 1.051 | -0.8603 to 1.0836 | 2/2/3 | 0.625000 | 1.000000 |
| 1500 | Penalty DE | hellaswag | 7 | 0.000 ± 0.902 | -0.8343 to 0.8343 | 2/2/3 | 1.000000 | 1.000000 |
| 1500 | Penalty DE | arc_easy | 7 | 2.232 ± 1.772 | 0.5936 to 3.8707 | 6/1/0 | 0.031250 | 0.156250 |
| 1500 | Penalty DE | working_set_headroom_bytes | 7 | 6.056 ± 0.197 | 5.8735 to 6.2384 | 7/0/0 | 0.015625 | 0.109375 |
| 1500 | Penalty DE | short_decode_tokens_per_second | 7 | 0.014 ± 0.239 | -0.2074 to 0.2351 | 4/0/3 | 1.000000 | 1.000000 |
| 1500 | Penalty DE | long_decode_tokens_per_second | 7 | 0.035 ± 0.185 | -0.1362 to 0.2070 | 3/0/4 | 0.937500 | 1.000000 |
| 1500 | Penalty DE | short_ttft_ms | 7 | 4.125 ± 19.392 | -13.8094 to 22.0593 | 4/0/3 | 0.812500 | 1.000000 |
| 1500 | Penalty DE | short_tpot_ms | 7 | -0.037 ± 0.693 | -0.6783 to 0.6039 | 4/0/3 | 0.937500 | 1.000000 |
| 1500 | Penalty DE | long_ttft_ms | 7 | 8.290 ± 72.231 | -58.5128 to 75.0928 | 4/0/3 | 0.937500 | 1.000000 |
| 1500 | Penalty DE | long_tpot_ms | 7 | -0.119 ± 0.652 | -0.7216 to 0.4835 | 3/0/4 | 0.937500 | 1.000000 |
| 1500 | Count-adjusted activation | wikitext2 | 7 | -0.010 ± 0.025 | -0.0328 to 0.0125 | 4/0/3 | 0.343750 | 0.343750 |
| 1500 | Count-adjusted activation | c4 | 7 | -0.152 ± 0.034 | -0.1840 to -0.1209 | 7/0/0 | 0.015625 | 0.078125 |
| 1500 | Count-adjusted activation | piqa | 7 | -2.567 ± 0.743 | -3.2542 to -1.8797 | 0/0/7 | 0.015625 | 0.078125 |
| 1500 | Count-adjusted activation | hellaswag | 7 | -0.781 ± 0.638 | -1.3712 to -0.1913 | 0/2/5 | 0.062500 | 0.125000 |
| 1500 | Count-adjusted activation | arc_easy | 7 | 2.567 ± 1.670 | 1.0221 to 4.1118 | 7/0/0 | 0.015625 | 0.078125 |
| 1500 | Count-adjusted activation | working_set_headroom_bytes | 7 | 0.072 ± 0.265 | -0.1735 to 0.3168 | 4/0/3 | 0.468750 | 1.000000 |
| 1500 | Count-adjusted activation | short_decode_tokens_per_second | 7 | -0.031 ± 0.258 | -0.2695 to 0.2077 | 4/0/3 | 1.000000 | 1.000000 |
| 1500 | Count-adjusted activation | long_decode_tokens_per_second | 7 | 0.006 ± 0.294 | -0.2652 to 0.2780 | 3/0/4 | 1.000000 | 1.000000 |
| 1500 | Count-adjusted activation | short_ttft_ms | 7 | -3.353 ± 15.519 | -17.7051 to 10.9997 | 4/0/3 | 0.578125 | 1.000000 |
| 1500 | Count-adjusted activation | short_tpot_ms | 7 | 0.070 ± 0.764 | -0.6366 to 0.7764 | 4/0/3 | 1.000000 | 1.000000 |
| 1500 | Count-adjusted activation | long_ttft_ms | 7 | -14.331 ± 36.469 | -48.0595 to 19.3968 | 5/0/2 | 0.375000 | 1.000000 |
| 1500 | Count-adjusted activation | long_tpot_ms | 7 | -0.023 ± 1.014 | -0.9602 to 0.9147 | 2/0/5 | 0.937500 | 1.000000 |
| 1600 | Penalty DE | wikitext2 | 7 | -0.052 ± 0.045 | -0.0941 to -0.0109 | 6/0/1 | 0.031250 | 0.156250 |
| 1600 | Penalty DE | c4 | 7 | -0.037 ± 0.080 | -0.1107 to 0.0365 | 5/0/2 | 0.296875 | 0.500000 |
| 1600 | Penalty DE | piqa | 7 | -0.446 ± 0.418 | -0.8326 to -0.0602 | 0/3/4 | 0.125000 | 0.500000 |
| 1600 | Penalty DE | hellaswag | 7 | 0.781 ± 1.353 | -0.4702 to 2.0327 | 4/1/2 | 0.250000 | 0.500000 |
| 1600 | Penalty DE | arc_easy | 7 | 1.674 ± 2.229 | -0.3877 to 3.7359 | 5/1/1 | 0.156250 | 0.500000 |
| 1600 | Penalty DE | working_set_headroom_bytes | 7 | 24.591 ± 16.051 | 9.7470 to 39.4355 | 7/0/0 | 0.015625 | 0.109375 |
| 1600 | Penalty DE | short_decode_tokens_per_second | 7 | 0.234 ± 0.368 | -0.1061 to 0.5737 | 6/0/1 | 0.156250 | 0.625000 |
| 1600 | Penalty DE | long_decode_tokens_per_second | 7 | 0.264 ± 0.550 | -0.2448 to 0.7735 | 5/0/2 | 0.296875 | 0.625000 |
| 1600 | Penalty DE | short_ttft_ms | 7 | -28.936 ± 14.983 | -42.7934 to -15.0789 | 7/0/0 | 0.015625 | 0.109375 |
| 1600 | Penalty DE | short_tpot_ms | 7 | -0.783 ± 1.234 | -1.9249 to 0.3585 | 6/0/1 | 0.156250 | 0.625000 |
| 1600 | Penalty DE | long_ttft_ms | 7 | -237.463 ± 134.062 | -361.4498 to -113.4763 | 7/0/0 | 0.015625 | 0.109375 |
| 1600 | Penalty DE | long_tpot_ms | 7 | -1.057 ± 2.231 | -3.1199 to 1.0061 | 5/0/2 | 0.296875 | 0.625000 |
| 1700 | Penalty DE | wikitext2 | 7 | -0.031 ± 0.032 | -0.0604 to -0.0018 | 6/0/1 | 0.078125 | 0.390625 |
| 1700 | Penalty DE | c4 | 7 | -0.031 ± 0.083 | -0.1070 to 0.0458 | 5/0/2 | 0.468750 | 1.000000 |
| 1700 | Penalty DE | piqa | 7 | 0.335 ± 0.418 | -0.0514 to 0.7210 | 3/4/0 | 0.250000 | 1.000000 |
| 1700 | Penalty DE | hellaswag | 7 | 0.335 ± 1.617 | -1.1610 to 1.8306 | 3/1/3 | 0.812500 | 1.000000 |
| 1700 | Penalty DE | arc_easy | 7 | 0.335 ± 2.010 | -1.5241 to 2.1937 | 2/1/4 | 1.000000 | 1.000000 |
| 1700 | Penalty DE | working_set_headroom_bytes | 7 | 31.748 ± 5.466 | 26.6923 to 36.8028 | 7/0/0 | 0.015625 | 0.109375 |
| 1700 | Penalty DE | short_decode_tokens_per_second | 7 | 0.217 ± 0.208 | 0.0251 to 0.4089 | 6/0/1 | 0.031250 | 0.125000 |
| 1700 | Penalty DE | long_decode_tokens_per_second | 7 | 0.039 ± 0.180 | -0.1272 to 0.2058 | 4/0/3 | 0.578125 | 1.000000 |
| 1700 | Penalty DE | short_ttft_ms | 7 | -69.628 ± 20.840 | -88.9022 to -50.3543 | 7/0/0 | 0.015625 | 0.109375 |
| 1700 | Penalty DE | short_tpot_ms | 7 | -0.701 ± 0.684 | -1.3340 to -0.0685 | 6/0/1 | 0.031250 | 0.125000 |
| 1700 | Penalty DE | long_ttft_ms | 7 | -640.752 ± 100.811 | -733.9862 to -547.5169 | 7/0/0 | 0.015625 | 0.109375 |
| 1700 | Penalty DE | long_tpot_ms | 7 | -0.135 ± 0.688 | -0.7714 to 0.5013 | 4/0/3 | 0.578125 | 1.000000 |
| 1700 | Count-adjusted activation | wikitext2 | 7 | -0.010 ± 0.015 | -0.0241 to 0.0044 | 6/0/1 | 0.156250 | 0.375000 |
| 1700 | Count-adjusted activation | c4 | 7 | -0.040 ± 0.024 | -0.0630 to -0.0177 | 7/0/0 | 0.015625 | 0.078125 |
| 1700 | Count-adjusted activation | piqa | 7 | 0.223 ± 0.381 | -0.1293 to 0.5758 | 2/5/0 | 0.500000 | 0.500000 |
| 1700 | Count-adjusted activation | hellaswag | 7 | 0.893 ± 1.051 | -0.0791 to 1.8648 | 5/1/1 | 0.125000 | 0.375000 |
| 1700 | Count-adjusted activation | arc_easy | 7 | -1.674 ± 1.051 | -2.6461 to -0.7022 | 0/1/6 | 0.031250 | 0.125000 |
| 1700 | Count-adjusted activation | working_set_headroom_bytes | 7 | -0.039 ± 0.162 | -0.1888 to 0.1110 | 2/0/5 | 0.578125 | 1.000000 |
| 1700 | Count-adjusted activation | short_decode_tokens_per_second | 7 | 0.067 ± 0.172 | -0.0916 to 0.2265 | 4/0/3 | 0.375000 | 1.000000 |
| 1700 | Count-adjusted activation | long_decode_tokens_per_second | 7 | -0.143 ± 0.147 | -0.2787 to -0.0074 | 1/0/6 | 0.046875 | 0.328125 |
| 1700 | Count-adjusted activation | short_ttft_ms | 7 | 6.345 ± 13.783 | -6.4018 to 19.0922 | 2/0/5 | 0.296875 | 1.000000 |
| 1700 | Count-adjusted activation | short_tpot_ms | 7 | -0.234 ± 0.551 | -0.7440 to 0.2754 | 4/0/3 | 0.375000 | 1.000000 |
| 1700 | Count-adjusted activation | long_ttft_ms | 7 | -0.757 ± 24.426 | -23.3478 to 21.8331 | 3/0/4 | 0.937500 | 1.000000 |
| 1700 | Count-adjusted activation | long_tpot_ms | 7 | 0.540 ± 0.560 | 0.0219 to 1.0583 | 1/0/6 | 0.046875 | 0.328125 |

| Budget MB | Control | Binary outcome | Pairs | Hard only | Control only | Exact McNemar p | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1500 | Penalty DE | eligible | 7 | 7 | 0 | 0.015625 | 0.046875 |
| 1500 | Penalty DE | oom | 7 | 0 | 0 | 1.000000 | 1.000000 |
| 1500 | Penalty DE | violation | 7 | 0 | 7 | 0.015625 | 0.046875 |
| 1500 | Count-adjusted activation | eligible | 7 | 0 | 0 | 1.000000 | 1.000000 |
| 1500 | Count-adjusted activation | oom | 7 | 0 | 0 | 1.000000 | 1.000000 |
| 1500 | Count-adjusted activation | violation | 7 | 0 | 0 | 1.000000 | 1.000000 |
| 1600 | Penalty DE | eligible | 7 | 3 | 0 | 0.250000 | 0.750000 |
| 1600 | Penalty DE | oom | 7 | 0 | 0 | 1.000000 | 1.000000 |
| 1600 | Penalty DE | violation | 7 | 0 | 3 | 0.250000 | 0.750000 |
| 1700 | Penalty DE | eligible | 7 | 2 | 0 | 0.500000 | 1.000000 |
| 1700 | Penalty DE | oom | 7 | 0 | 0 | 1.000000 | 1.000000 |
| 1700 | Penalty DE | violation | 7 | 0 | 2 | 0.500000 | 1.000000 |
| 1700 | Count-adjusted activation | eligible | 7 | 0 | 0 | 1.000000 | 1.000000 |
| 1700 | Count-adjusted activation | oom | 7 | 0 | 0 | 1.000000 | 1.000000 |
| 1700 | Count-adjusted activation | violation | 7 | 0 | 0 | 1.000000 | 1.000000 |

All operating points reuse the same seven draws. The closed prospective tests keep their original results.

## Execution counts

| Budget MB | Completed draws | Distinct returned GGUFs | Distinct measured GGUFs | Screens | Independent visits | Allocation seconds | Activation recompute seconds | Preparation seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1500 | 7 | 14 | 14 | 7 | 42 | 3.27 | 0.00 | 1984.53 |
| 1700 | 7 | 15 | 22 | 14 | 42 | 3.71 | 266.87 | 2330.40 |

Runner elapsed across 1 invocation(s) was 5.349 h. The minimum free disk at admission was 96.706 GB. The journal records standby and AC checks, process durations, and any interrupted attempt.

## Research properties

The supplementary runner preserves the closed study's P1–P5 definitions. It reuses the derivative-free mixed-precision optimizer, objective, frozen sensitivity profiles, and runtime workload. The study records search and deployment costs by method. A hard-arm artifact is eligible only after a cap-bound screen and two independent within-cap process receipts. The 1,600 MB historical verifier remains the original replay path.

## Replay artifacts

- Frozen protocol in `runs/manifests/cpu-de-budget-v1-plan.json`.
- Verified draw, allocation and visit records in `runs/manifests/cpu-de-budget-v1-results.json`.
- Editable SVGs show the actual mean peak working set on the horizontal axis of the performance curves.
