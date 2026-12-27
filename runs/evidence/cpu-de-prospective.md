# PhaseCert-DE seven-draw prospective results

The frozen analysis uses only the scheduled fresh TRAIN draws. The fixed TRAIN prefix and the three earlier exploratory calibration draws are outside the prospective tests.
Resolved draws: 7/7. Missing draws: none.
[Frozen protocol](../manifests/cpu-de-prospective-plan.json) | [Frozen statistical analysis](../manifests/cpu-de-prospective-analysis.json) | [Run journal](../manifests/cpu-de-prospective.json)

The 1,600,000,000-byte cap uses Windows lifetime peak working set including loading. Process commit is separate. The native deployment uses eight CPU threads, one slot, two 128-token and two 1,024-token prompts, 64 generated tokens, and two measured requests per prompt after warm-up in each process. TTFT is short or long request-start to first-token latency. TPOT uses the 63 first-to-last token intervals. The absolute 5 MB matching margin requires every visit in the pair to pass.

## A. Primary memory-certificate ablation

| Arm | Peak resident MB | Headroom MB | Draw with over-cap finish | Confirmed OOM | Both visits within cap | Success / scheduled | Verifier rejects | No output |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Penalty-based DE | 1601.166 ± 2.548 | -1.166 ± 2.548 | 3/7 (42.9%; 95% CI 9.9 to 81.6%) | 0/7 (0.0%; 95% CI 0.0 to 41.0%) | 4/7 (57.1%; 95% CI 18.4 to 90.1%) | 4/7 | 0 | 0 |
| Hard-verified PhaseCert-DE | 1576.575 ± 14.656 | 23.425 ± 14.656 | 0/7 (0.0%; 95% CI 0.0 to 41.0%) | 0/7 (0.0%; 95% CI 0.0 to 41.0%) | 7/7 (100.0%; 95% CI 59.0 to 100.0%) | 7/7 | 0 | 0 |

The means use each draw's completed independent visits. The exact binomial rate intervals use the denominators shown. A draw with at least one over-cap completion is a violation. Confirmed OOM is a separate binary outcome. Successful deployment requires both visits within the cap. No-output and unrelated failures remain distinct.

| Endpoint | Pairs | Paired mean ± SD | 95% paired t interval | Win/Tie/Loss | Exact p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| Headroom in MB, hard minus penalty | 7 | 24.591 ± 16.051 | 9.747 to 39.435 | 7/0/0 | 0.015625 | 0.015625 |

| Draw | Penalty mean headroom MB | Hard mean headroom MB | Paired hard minus penalty MB | Penalty final visits | Hard final visits |
| --- | --- | --- | --- | --- | --- |
| 2026121603 | 0.406 | 32.428 | 32.023 | 2 x completed within cap | 2 x completed within cap |
| 2026121604 | 0.698 | 2.339 | 1.640 | 2 x completed within cap | 2 x completed within cap |
| 2026121605 | 0.195 | 31.740 | 31.545 | 2 x completed within cap | 2 x completed within cap |
| 2026121606 | -5.106 | 31.887 | 36.993 | 2 x completed over cap | 2 x completed within cap |
| 2026121607 | 0.625 | 1.610 | 0.985 | 2 x completed within cap | 2 x completed within cap |
| 2026121609 | -0.381 | 31.984 | 32.365 | 2 x completed over cap | 2 x completed within cap |
| 2026121610 | -4.602 | 31.986 | 36.588 | 2 x completed over cap | 2 x completed within cap |

| Binary outcome | Classifiable pairs | Penalty-only events | Hard-only events | Exact McNemar p |
| --- | --- | --- | --- | --- |
| actual confirmed OOM | 7 | 0 | 0 | 1 |
| both visits within cap | 7 | 0 | 3 | 0.25 |

| Arm | Optimizer s | Packing s | Measured screening s | Independent visits s | Encoded search repair moves |
| --- | --- | --- | --- | --- | --- |
| penalty_only | 2.29 | 382.07 | 0.00 | 804.17 | 0 |
| hard_verified | 2.50 | 383.32 | 395.35 | 771.89 | 29210 |

Primary significance at alpha = 0.05: yes. The practical target was +5 MB. The observed mean was 24.591 MB. The paired t interval describes the magnitude under an approximately normal-difference model. The comparison changes the combined verification and repair policy, including its encoded-search effects.

## B. Matched-footprint comparison

Qualifying pairs: **7/7**. Unmatched observed draws: none.

| Draw | DE mean peak MB | Activation mean peak MB | DE minus activation B | DE file B | Activation file B | Matched | Visits |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026121603 | 1562.349568 | 1562.355712 | -6144 | 1368114208 | 1368114208 | yes | DE 2 x completed within cap; Activation 2 x completed within cap |
| 2026121604 | 1562.234880 | 1561.561088 | 673792 | 1368114208 | 1368114208 | yes | DE 2 x completed within cap; Activation 2 x completed within cap |
| 2026121605 | 1562.419200 | 1561.800704 | 618496 | 1368114208 | 1368114208 | yes | DE 2 x completed within cap; Activation 2 x completed within cap |
| 2026121606 | 1562.300416 | 1562.001408 | 299008 | 1368114208 | 1368114208 | yes | DE 2 x completed within cap; Activation 2 x completed within cap |
| 2026121607 | 1561.649152 | 1562.408960 | -759808 | 1368114208 | 1368114208 | yes | DE 2 x completed within cap; Activation 2 x completed within cap |
| 2026121609 | 1562.306560 | 1562.150912 | 155648 | 1368114208 | 1368114208 | yes | DE 2 x completed within cap; Activation 2 x completed within cap |
| 2026121610 | 1562.411008 | 1562.384384 | 26624 | 1368114208 | 1368114208 | yes | DE 2 x completed within cap; Activation 2 x completed within cap |

| Endpoint | DE mean ± SD | Activation mean ± SD | Pairs | Paired mean ± SD | 95% paired t interval | Win/Tie/Loss | Exact p | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WikiText-2 PPL | 10.6735 ± 0.0159 | 10.6665 ± 0.0000 | 7 | 0.0069 ± 0.0159 | -0.0078 to 0.0216 | 4/0/3 | 0.578125 | 0.578125 |
| C4 PPL | 24.7078 ± 0.0248 | 24.7530 ± 0.0000 | 7 | -0.0452 ± 0.0248 | -0.0682 to -0.0222 | 7/0/0 | 0.015625 | 0.078125 |
| PIQA (%) | 73.9955 ± 0.8693 | 75.0000 ± 0.0000 | 7 | -1.0045 ± 0.8693 | -1.8084 to -0.2005 | 0/2/5 | 0.0625 | 0.1875 |
| HellaSwag (%) | 67.1875 ± 0.4511 | 67.9688 ± 0.0000 | 7 | -0.7812 ± 0.4511 | -1.1984 to -0.3641 | 0/1/6 | 0.03125 | 0.125 |
| ARC-Easy (%) | 73.6607 ± 0.7431 | 74.2188 ± 0.0000 | 7 | -0.5580 ± 0.7431 | -1.2453 to 0.1292 | 1/1/5 | 0.1875 | 0.375 |
| Peak resident MB | 1562.2387 ± 0.2679 | 1562.0947 ± 0.3250 | 7 | 0.1439 ± 0.4801 | -0.3001 to 0.5880 | 2/0/5 | 0.375 | 1 |
| Short TTFT ms | 431.0496 ± 8.3126 | 423.7568 ± 4.4046 | 7 | 7.2928 ± 8.8102 | -0.8553 to 15.4409 | 2/0/5 | 0.109375 | 0.546875 |
| Short TPOT ms | 55.2187 ± 1.0103 | 54.9195 ± 0.9347 | 7 | 0.2992 ± 0.4089 | -0.0790 to 0.6773 | 1/0/6 | 0.078125 | 0.546875 |
| Short decode tok/s | 18.1240 ± 0.3247 | 18.2220 ± 0.2984 | 7 | -0.0979 ± 0.1336 | -0.2215 to 0.0256 | 1/0/6 | 0.078125 | 0.546875 |
| Long TTFT ms | 3030.5491 ± 32.7768 | 3042.3917 ± 49.8220 | 7 | -11.8425 ± 42.2045 | -50.8752 to 27.1901 | 4/0/3 | 0.46875 | 1 |
| Long TPOT ms | 59.0563 ± 1.2689 | 58.8823 ± 0.9180 | 7 | 0.1741 ± 0.5477 | -0.3325 to 0.6806 | 4/0/3 | 0.8125 | 1 |
| Long decode tok/s | 16.9424 ± 0.3562 | 16.9977 ± 0.2384 | 7 | -0.0554 ± 0.1571 | -0.2007 to 0.0900 | 4/0/3 | 0.8125 | 1 |

Differences are DE minus activation. Accuracy differences use percentage points. Lower PPL, latency or resident memory and higher accuracy or throughput count as wins. Exact zeros are ties and are omitted from signed ranks. Holm uses the prespecified five quality and seven deployment tests separately. The complete all-draw descriptive comparison appears below. Frozen validation uses 16 windows per PPL corpus and 128 items per accuracy task.

## C. Optimizer component confirmation

The independent unit is the calibration draw. Each row aggregates 30 seeded optimizer runs within each draw before computing mean and sample SD across draws. The gap and its normalized area are in integer surrogate objective units relative to the exact per-draw MILP optimum. A miss is assigned to generation 101 for first-hit analysis. The pooled optimum-hit counts are descriptive.

| Arm | Exact optimum hits | Hit rate per draw (%) | First-hit generation | Gap area | Final gap | Infeasible proposals (%) | Repair moves | Seconds per optimizer run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PhaseCert-DE | 210/210 | 100.00 ± 0.00 | 10.0238 ± 1.1913 | 57378.9132 ± 18319.8047 | 0.0000 ± 0.0000 | 12.4900 ± 0.5091 | 1325.3286 ± 39.1724 | 0.1155 ± 0.0166 |
| Fixed-mutation DE | 210/210 | 100.00 ± 0.00 | 14.9381 ± 0.7880 | 99531.7915 ± 30398.7127 | 0.0000 ± 0.0000 | 16.2818 ± 0.5463 | 1633.6524 ± 46.3665 | 0.1208 ± 0.0177 |
| Plain-repair DE | 210/210 | 100.00 ± 0.00 | 10.0429 ± 1.2003 | 56208.3701 ± 16167.6717 | 0.0000 ± 0.0000 | 12.4380 ± 0.5089 | 1322.8048 ± 39.3918 | 0.1104 ± 0.0163 |
| Budget-matched Random Search | 210/210 | 100.00 ± 0.00 | 19.3048 ± 3.3083 | 47872.3220 ± 14499.8327 | 0.0000 ± 0.0000 | 99.9845 ± 0.0000 | 64787.3000 ± 0.2667 | 1.2804 ± 0.1923 |

### Adaptive mutation versus fixed mutation

| Endpoint | Pairs | Paired mean ± SD | 95% paired t interval | Win/Tie/Loss | Exact p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| Fixed-mutation DE / First-hit generation | 7 | -4.9143 ± 0.8509 | -5.7012 to -4.1273 | 7/0/0 | 0.015625 | 0.09375 |
| Fixed-mutation DE / Gap area | 7 | -42152.8783 ± 13942.3394 | -55047.3917 to -29258.3650 | 7/0/0 | 0.015625 | 0.09375 |
| Fixed-mutation DE / Final gap | 7 | 0.0000 ± 0.0000 | 0.0000 to 0.0000 | 0/7/0 | n/r | n/r |
| Fixed-mutation DE / Infeasible proposals (%) | 7 | -3.7918 ± 0.3149 | -4.0831 to -3.5006 | 7/0/0 | 0.015625 | 0.09375 |
| Fixed-mutation DE / Repair moves | 7 | -308.3238 ± 26.0888 | -332.4519 to -284.1957 | 7/0/0 | 0.015625 | 0.09375 |
| Fixed-mutation DE / Seconds per optimizer run | 7 | -0.0053 ± 0.0040 | -0.0090 to -0.0016 | 7/0/0 | 0.015625 | 0.09375 |

### Exploratory control contrasts

| Endpoint | Pairs | Paired mean ± SD | 95% paired t interval | Win/Tie/Loss | Exact p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| Plain-repair DE / First-hit generation | 7 | -0.0190 ± 0.0378 | -0.0540 to 0.0159 | 2/5/0 | 0.5 | 1 |
| Plain-repair DE / Gap area | 7 | 1170.5431 ± 2289.5624 | -946.9490 to 3288.0351 | 0/5/2 | 0.5 | 1 |
| Plain-repair DE / Final gap | 7 | 0.0000 ± 0.0000 | 0.0000 to 0.0000 | 0/7/0 | n/r | n/r |
| Plain-repair DE / Infeasible proposals (%) | 7 | 0.0520 ± 0.1071 | -0.0470 to 0.1510 | 0/3/4 | 0.125 | 0.75 |
| Plain-repair DE / Repair moves | 7 | 2.5238 ± 5.5985 | -2.6539 to 7.7016 | 0/3/4 | 0.125 | 0.75 |
| Plain-repair DE / Seconds per optimizer run | 7 | 0.0052 ± 0.0022 | 0.0031 to 0.0072 | 0/0/7 | 0.015625 | 0.1875 |
| Budget-matched Random Search / First-hit generation | 7 | -9.2810 ± 3.0629 | -12.1137 to -6.4482 | 7/0/0 | 0.015625 | 0.1875 |
| Budget-matched Random Search / Gap area | 7 | 9506.5911 ± 6124.9769 | 3841.9323 to 15171.2500 | 0/0/7 | 0.015625 | 0.1875 |
| Budget-matched Random Search / Final gap | 7 | 0.0000 ± 0.0000 | 0.0000 to 0.0000 | 0/7/0 | n/r | n/r |
| Budget-matched Random Search / Infeasible proposals (%) | 7 | -87.4945 ± 0.5091 | -87.9654 to -87.0237 | 7/0/0 | 0.015625 | 0.1875 |
| Budget-matched Random Search / Repair moves | 7 | -63461.9714 ± 39.0937 | -63498.1271 to -63425.8158 | 7/0/0 | 0.015625 | 0.1875 |
| Budget-matched Random Search / Seconds per optimizer run | 7 | -1.1649 ± 0.1761 | -1.3278 to -1.0020 | 7/0/0 | 0.015625 | 0.1875 |

## D. Consolidated seven-method CPU comparison

Prospective rows summarize 7 fresh draws, with two process visits per method and draw when available. Fixed-model quality is one deterministic archived result per artifact. Native fixed-model runtime dispersion is across two earlier process visits; optimized GPTQ has one earlier process visit. FP16, Q8_0, Q4_K, Q5_K, and GPTQ rows reuse the corrective comparison. Native HTTP timing and vendor in-process timing use distinct measurement boundaries. The vendor checkpoint has a separately pinned revision and unattested exact dense source and calibration.

| Method | WikiText-2 PPL | C4 PPL | PIQA (%) | HellaSwag (%) | ARC-Easy (%) | Resident MB | Commit MB | Short tok/s | Long tok/s | 1,600 MB gate | Runtime SD unit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PhaseCert-DE | 10.6735 ± 0.0159 | 24.7078 ± 0.0248 | 74.00 ± 0.87 | 67.19 ± 0.45 | 73.66 ± 0.74 | 1562.239 ± 0.268 | 1620.136 ± 0.086 | 18.124 ± 0.325 | 16.942 ± 0.356 | 14/14 within | draw means |
| FP16 | 10.4952 | 24.2266 | 74.22 | 67.19 | 73.44 | 3746.671 ± 0.495 | 3808.264 ± 0.168 | 10.663 ± 0.019 | 10.146 ± 0.107 | 0/2 within | two visits |
| Uniform Q8_0 | 10.4827 | 24.3041 | 75.00 | 68.75 | 73.44 | 2085.044 ± 0.104 | 2142.974 ± 0.104 | 15.265 ± 0.295 | 14.722 ± 0.170 | 0/2 within | two visits |
| Uniform Q4_K | 11.0455 | 25.2771 | 75.78 | 67.19 | 68.75 | 1429.869 ± 0.573 | 1486.983 ± 0.035 | 19.615 ± 0.109 | 18.205 ± 0.334 | 2/2 within | two visits |
| Uniform Q5_K | 10.5905 | 24.5739 | 75.00 | 68.75 | 73.44 | 1597.264 ± 0.041 | 1655.216 ± 0.107 | 17.134 ± 0.971 | 16.378 ± 0.549 | 2/2 within | two visits |
| Activation sensitivity | 10.6665 ± 0.0000 | 24.7530 ± 0.0000 | 75.00 ± 0.00 | 67.97 ± 0.00 | 74.22 ± 0.00 | 1562.095 ± 0.325 | 1620.159 ± 0.142 | 18.222 ± 0.298 | 16.998 ± 0.238 | 14/14 within | draw means |
| Optimized OpenVINO GPTQ Int4 | 11.6243 | 25.9743 | 75.78 | 67.97 | 75.00 | 6968.148 | 8777.552 | 4.625 | 4.043 | 0/1 within | one visit |

| Method | Short TTFT ms | Short TPOT ms | Long TTFT ms | Long TPOT ms |
| --- | --- | --- | --- | --- |
| PhaseCert-DE | 431.050 ± 8.313 | 55.219 ± 1.010 | 3030.549 ± 32.777 | 59.056 ± 1.269 |
| FP16 | 1452.868 ± 8.839 | 93.797 ± 0.151 | 12374.578 ± 28.682 | 98.640 ± 1.021 |
| Uniform Q8_0 | 993.308 ± 6.819 | 65.578 ± 1.294 | 7430.936 ± 139.968 | 67.946 ± 0.799 |
| Uniform Q4_K | 491.039 ± 1.860 | 50.988 ± 0.289 | 3948.397 ± 45.056 | 54.956 ± 1.029 |
| Uniform Q5_K | 387.378 ± 3.056 | 58.748 ± 3.695 | 2963.983 ± 128.524 | 61.113 ± 2.060 |
| Activation sensitivity | 423.757 ± 4.405 | 54.920 ± 0.935 | 3042.392 ± 49.822 | 58.882 ± 0.918 |
| Optimized OpenVINO GPTQ Int4 | 2052.150 | 216.256 | 13636.340 | 247.421 |

[Fixed native benchmark and scoring receipts](../manifests/cpu-de-corrective-results.json) | [Optimized GPTQ parity, scoring and process receipts](../manifests/cpu-gptq-packed-ov.json)

## Execution record

| Night | Start EAT | Finish EAT | Elapsed | Stop status |
| --- | --- | --- | --- | --- |
| 1 | 2026-12-13T16:37:39+03:00 | 2026-12-14T00:30:16+03:00 | 7 h 52 min 37 s | paused |
| 2 | 2026-12-14T10:03:16+03:00 | 2026-12-14T16:07:51+03:00 | 6 h 4 min 35 s | scheduled batches complete |
| 3 | 2026-12-14T17:39:34+03:00 | 2026-12-14T23:31:56+03:00 | 5 h 52 min 22 s | scheduled batches complete |

Completed 7/7 draws, 588/588 profile evaluations, and 840/840 optimizer runs. Archived 70 deployment receipts and 14 draw-method validation records.
Session elapsed time summed across the three nights: 19 h 49 min 34 s. This excludes the intervals between nights.
Prospective raw files occupy 10.927 GB.
The reserved TEST split stays sealed. Archived maps retain their measured receipts and exact reconstruction proofs.

## Interpretation and remaining constraints

Matched-footprint Holm-significant endpoints: none. Inference applies to independently resampled calibration inputs from this TRAIN corpus and the fixed validation subsets.
Adaptive-versus-fixed Holm-significant endpoints: none. First-hit mean difference: -4.914 generations. Normalized gap-area mean difference: -42152.878 objective units. The earlier single-profile convergence tests remain exploratory.
PhaseCert-DE independent deployment counts: {'completed within cap': 14}. Workspace acceptance applies to the specific artifact and measured workload. The separate Windows live-ceiling check exceeded its exact configured setting, so these runs use the common measured gate.
Small calibration-level samples limit power. The study uses one checkpoint family, one Windows laptop and fixed versioned validation subsets. Over-cap baselines remain infeasible references.

### Scientific assessment

The prespecified primary endpoint met alpha = 0.05. Hard verification and repair increased recorded mean headroom in all seven draws. The +24.591 MB mean exceeds the 5 MB practical target, with gains under 5 MB on draws 2026121604 and 2026121607. Every hard-arm independent visit met the cap. On the deployment-success endpoint, three discordant draws favored the hard arm and exact McNemar p = 0.25. Both arms recorded zero confirmed OOMs. The hard arm had seven measured screens and zero measured screen rejections. Five first proposals were uniform diagnostics that the frozen rule skipped. The hard arm's returned files averaged 24.493 MB smaller than the penalty arm's files. The primary result therefore supports the measured performance of the combined encoded-budget search, repair, and verification policy.

The native PhaseCert-DE versus activation comparison matched all seven pairs. All 28 measured visits passed the common cap. Every compared file occupied exactly 1,368,114,208 bytes with six Q4_K and 22 Q5_K blocks. PhaseCert-DE selected seven distinct map hashes. All seven activation calibrations returned one identical artifact, whose verified deterministic quality was reused. The absolute paired mean peak difference stayed below 0.760 MB.

The earlier three-draw exploratory comparison also favored the hard arm on mean headroom (+11.884 MB, unadjusted two-sided p = 0.25). The prospective result confirms that direction for the prespecified primary endpoint. C4 remains directionally favorable across the fresh matched draws. The improvement of 0.0452 PPL is about 0.183%, below the 1% practical benchmark. WikiText-2 and all three accuracy means are less favorable for PhaseCert-DE in the matched comparison. The corrected quality and deployment families contain zero significant endpoints.

Adaptive mutation again reached the exact surrogate optimum sooner and reduced the normalized gap area relative to fixed mutation on every fresh draw. The mean first-hit gain was 4.914 generations, close to the prespecified five-generation benchmark. The six-test adjusted p-value was 0.09375 for both endpoints. All four arms achieved the exact final optimum in all 210 fresh runs per arm. Random Search had lower normalized gap area and later mean first hit than PhaseCert-DE in this prospective study. Its cached runtime was substantially longer. Plain repair and excess-aware repair tied in final objective throughout. The earlier exploratory optimizer results remain separately identified.

| Requirement | Assessment for the final paper |
| --- | --- |
| P1 derivative-free allocation | Satisfied. The frozen DE optimizer scores cached objective and byte tables without gradient updates. |
| P2 multi-bit flexibility | Satisfied. Each transformer block independently has four legal formats. The four-format GGUF readback remains verified. The seven prospective selected maps each used Q4_K and Q5_K. |
| P3 quantified search cost | Satisfied. Evaluation counts, per-run optimizer costs, packing, screening, and deployment times are separately recorded. |
| P4 hard memory feasibility | Satisfied for the measured gate and exact workload. All seven selected PhaseCert-DE maps passed readback, packed byte checks, and the required measured deployment. Their independent paired visits also passed the cap. The archived maps retain receipt-specific proof. |
| P5 custom allocation algorithm | Satisfied. Discrete DE, custom repair and deployment decision rules are exercised by the prospective trajectories. HiGHS supplies the exact comparator. |
| Common-cap native and optimized CPU comparison | Fully addressed for measured resident acceptance. Strict OS live-ceiling enforcement remains partial. FP16, Q8_0 and optimized GPTQ are over-cap references. |
| Instructor quality, resident memory, throughput and paired statistical reporting | Fully addressed for the specified frozen validation subsets and development workload. |
| Competitive certificate ablation and OOM analysis | Fully addressed. The primary headroom effect is supported. Binary deployment success and OOM superiority remain unsupported at alpha = 0.05. |
| Significant superiority at matched footprint | Unsupported in the registered analysis. |
| Section 3 vector diagram and formal complexity | Existing verified artifacts remain applicable. |

Sources for historical comparison and algorithm scope are the [corrective study](cpu-de-corrective.md), [block-wise four-format evidence](p1-p5-blocks.md), and [editable Section 3 vector](../../paper/phasecert-allocation.svg).

### Final verification

- Night 3 completed in 5 h 52 min 22 s with 168 profiles, 240 optimizer runs, 20 deployment receipts, and four draw-method validation records. There were zero recorded invalid attempts or AC events. The lowest launch-time free disk was 6.375 GB. The 4 GB reserve held and wakefulness was restored.
- Across the three nights, native commands accounted for 16 h 9 min 1 s of logged wall time. This is separate from the 19 h 49 min 34 s elapsed across the scheduled sessions. Free workspace disk after the Night 3 receipt audit was 85.22 GB. The prospective raw directory retained 10.927 GB.
- The pre-analysis replay checked all seven sample and reference identities, 588 profile receipts, 840 optimizer trace hashes, 70 deployment receipts, 14 draw-method validation records, 252 shared profile materialization receipts, 28 candidate reconstruction proofs, and six historical M1-M3 evidence hashes. All 229 new native command receipts matched their separate log checksums.
- The frozen analysis command reported seven of seven verified draws and released the final tests. A separate enumeration reproduced all 31 registered signed-rank and Holm results and both exact McNemar results.
- All 81 model-free tests passed. The archived block sign-off, cached optimizer archive, original DE finalizer, fixed corrective baseline report, and optimized OpenVINO GPTQ verification commands passed.
