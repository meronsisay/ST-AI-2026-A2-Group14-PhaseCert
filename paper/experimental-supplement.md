# PhaseCert-DE experimental supplement

The seven-draw prospective analysis is the registered study. Accuracy effects and their confidence intervals in Tables S3b and S12 are displayed in percentage points. Option A, the additional budgets, the Q5_K diagnostic and the repeat deployments are supplementary. The [publication evidence ledger](publication-evidence.md) gives the source paths and fields for these tables.

## S1. Protocol and sampling

**Table S1.** Model identities, dataset revisions, and the seven calibration draws.

| Identity | Frozen value |
| --- | --- |
| Native FP16 | Qwen/Qwen2.5-1.5B-Instruct-GGUF @ 91cad51170dc346986eccefdc2dd33a9da36ead9 |
| Native SHA-256 | fc89e330deb3fd8fa560f1c0f35a1e2b8da96d59e13445559ed190307a6f5649 |
| llama.cpp archive SHA-256 | a42bf47b04636cc41a7bde6f3c8da2ce42435d8d8f5403123dc172aaf64316cc |
| Vendor GPTQ | Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4 @ 4f5a0e31008e2966e8f787964bcc4e1105e03dc3 |
| Vendor weight SHA-256 | 8917a0c73051fd3d1c41d4e1584a6283d0bf1282bf6bbbff1f1ebf01f4cf216b |
| Physical RAM | 16,423,702,528 bytes |
| Validation seeds | 2026121207 (original), 2026121501 (disjoint addition) |

| Validation dataset | Revision | Pinned validation member |
| --- | --- | --- |
| Salesforce/wikitext | b08601e04326c79dfdd32d625aee71d232d685c3 | wikitext-2-raw-v1/validation-00000-of-00001.parquet |
| allenai/c4 | 1588ec454efa1a09f29cd18ddd04fe05fc8653a2 | en/c4-validation.00000-of-00008.json.gz |
| baber/piqa | 142f6d7367fd9877f0fb3b5734ea6a545f54cdd1 | piqa_validation.parquet |
| Rowan/hellaswag | 218ec52e09a7e7462a5400043bb9a69a41d06b76 | data/validation-00000-of-00001.parquet |
| allenai/ai2_arc | 210d026faf9955653af8916fad021475a3f00453 | ARC-Easy/validation-00000-of-00001.parquet |

| Draw | TRAIN starting row | Start byte | Windows | Sample SHA-256 |
| --- | --- | --- | --- | --- |
| 2026121603 | 35991 | 10704914 | 20 | 53fbe3fb4039e3c04abeab968c5128e8ddbc3304c4b434279923c12d93240e4e |
| 2026121604 | 34870 | 10329191 | 20 | f6577c266de25c9905bd2a31d19ce4803878eb1c21c625d7ffe7d7aa9e44f409 |
| 2026121605 | 2683 | 831770 | 20 | b32f4016e8dafb8626c15d52dba104d5d0295c7cd97f80bea2af79ee7b921b7f |
| 2026121606 | 8022 | 2368279 | 20 | 488fdeeaa14b898d823b5f9fb9a5821a3803bc4d574eaa384903fa2bdb0aefc7 |
| 2026121607 | 33530 | 9961242 | 20 | a8ee10e3269207c37d4ca8ebba9bfb3078918f67a49aa1db0aca9073ff9de188 |
| 2026121609 | 14338 | 4217075 | 20 | 6de715bf6f87efdd2b0e1d00874f0c1b38afbe0c7698c5f0efe8a08acfd17853 |
| 2026121610 | 35288 | 10477073 | 20 | 3e40f199467850cc9228b3bd5e1e3730687c7e8df40a77b7ed30a0b17b7a8d28 |

Each predeclared seed samples a start from eligible WikiText-2 raw v1 TRAIN rows under the frozen non-overlap rule. The draws use 20 contiguous windows of 512 tokens. The fixed TRAIN prefix and three earlier exploratory draws remain separate. The native validation panel uses frozen validation splits. C4 samples from the first 512 available records of the pinned English shard prefix. PPL windows come from stratified text spans, and multiple-choice row IDs are sampled without replacement. Native PPL reconstructs likelihood at printed span precision, while GPTQ scores target tokens directly. The expanded ARC-Easy panel includes a frozen five-choice item with verified native scorer parity. The vendor evaluator scores every supplied choice. Accuracy is exact correct count divided by evaluated items. Both panels use fixed subsets and the original item IDs recur in Option A.

The OpenVINO 2025.4.1 CPU worker with Torch 2.6.0+cpu uses grouped U4 weights, FP32 activations and scales, and dynamic activation quantization disabled. Packed parity archived 196 compressed projections and 392 calls using brgemm_avx512_f32. Its effective bits use compressed projections and their quantization metadata. Exact vendor dense revision and calibration are unattested. Native timing includes the local HTTP boundary and vendor timing is in-process. Both process peaks include load and runtime overhead, including vendor conversion.

[Frozen plan](../runs/manifests/cpu-de-prospective-plan.json) · [Samples](../runs/manifests/cpu-de-prospective-samples.json) · [Original scoring plan](../runs/manifests/cpu-study-validation.json) · [Option A inputs](../runs/raw/cpu-de-extension-v1/validation/inputs.json) · [GPTQ packed-kernel evidence](../runs/manifests/cpu-gptq-packed-ov.json)

## S2. Panel and deployment detail

**Table S2a.** Original-panel validation. Accuracy is in percent and accuracy SD in percentage points. Single-artifact results are fixed.

| Method | Artifacts | WikiText-2 ↓ | C4 ↓ | PIQA ↑ | HellaSwag ↑ | ARC-Easy ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| PhaseCert-DE | 7 | 10.673 ± 0.016 | 24.708 ± 0.025 | 73.996 ± 0.869 | 67.188 ± 0.451 | 73.661 ± 0.743 |
| FP16 | 1 | 10.495 | 24.227 | 74.219 | 67.188 | 73.438 |
| Uniform Q8_0 | 1 | 10.483 | 24.304 | 75.000 | 68.750 | 73.438 |
| Uniform Q4_K | 1 | 11.046 | 25.277 | 75.781 | 67.188 | 68.750 |
| Uniform Q5_K | 1 | 10.591 | 24.574 | 75.000 | 68.750 | 73.438 |
| Activation sensitivity | 1 | 10.667 | 24.753 | 75.000 | 67.969 | 74.219 |
| OpenVINO GPTQ Int4 | 1 | 11.624 | 25.974 | 75.781 | 67.969 | 75.000 |

**Table S2b.** Matched-configuration and fixed-baseline process commit and request latency. Dispersion is across seven two-visit draw means for PhaseCert-DE and activation, and across technical process visits for the fixed rows.

| Method | Visits | Peak commit MB | 128 TTFT ms | 128 TPOT ms/token | 1,024 TTFT ms | 1,024 TPOT ms/token |
| --- | --- | --- | --- | --- | --- | --- |
| PhaseCert-DE | 14 | 1,620.136 ± 0.086 | 431.050 ± 8.313 | 55.219 ± 1.010 | 3,030.549 ± 32.777 | 59.056 ± 1.269 |
| FP16 | 2 | 3,808.264 ± 0.168 | 1,452.868 ± 8.839 | 93.797 ± 0.151 | 12,374.578 ± 28.682 | 98.640 ± 1.021 |
| Uniform Q8_0 | 2 | 2,142.974 ± 0.104 | 993.308 ± 6.819 | 65.578 ± 1.294 | 7,430.936 ± 139.968 | 67.946 ± 0.799 |
| Uniform Q4_K | 2 | 1,486.983 ± 0.035 | 491.039 ± 1.860 | 50.988 ± 0.289 | 3,948.397 ± 45.056 | 54.956 ± 1.029 |
| Uniform Q5_K | 2 | 1,655.216 ± 0.107 | 387.378 ± 3.056 | 58.748 ± 3.695 | 2,963.983 ± 128.524 | 61.113 ± 2.060 |
| Activation sensitivity | 14 | 1,620.159 ± 0.142 | 423.757 ± 4.405 | 54.920 ± 0.935 | 3,042.392 ± 49.822 | 58.882 ± 0.918 |
| OpenVINO GPTQ Int4 | 3 | 8,772.639 ± 5.616 | 1,821.779 ± 200.120 | 163.813 ± 45.432 | 13,519.438 ± 293.202 | 213.220 ± 29.927 |

**Table S2c.** The three optimized packed GPTQ visits. All completed over every tested threshold.

| Visit | Completion at 1,600 MB | Compatible | Launch GB | Peak MB | Commit MB | Short TTFT | Short TPOT | Short tok/s | Long TTFT | Long TPOT | Long tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Archived | completed over cap | yes | 7.380 | 6,968.148 | 8,777.552 | 2,052.150 | 216.256 | 4.625 | 13,636.340 | 247.421 | 4.043 |
| deployment-1 | completed over cap | yes | 9.370 | 8,118.952 | 8,766.517 | 1,690.940 | 136.440 | 7.330 | 13,185.818 | 200.396 | 4.992 |
| deployment-2 | completed over cap | yes | 10.385 | 8,150.634 | 8,773.849 | 1,722.247 | 138.742 | 7.213 | 13,736.155 | 191.841 | 5.213 |

Archived fixed rows are reclassified from the same observations. Uniform Q4_K passes every threshold (2/2 visits each). Q5_K passes at 1,600 and 1,700 MB (2/2 each, 0/2 at 1,500 MB). FP16, Q8_0 and optimized GPTQ pass none (0/2, 0/2 and 0/3 at each cap). The final GPTQ evidence supersedes the historical Torch reference for deployment and the interim missing GPTQ Option A entries. [Seven-method results and archived visit IDs](../runs/manifests/cpu-gptq-completion-v1-results.json)

## S3. Matched-footprint evidence

**Table S3a.** Seven registered matched pairs at 1,600 MB. Both maps in each pair use six Q4_K and 22 Q5_K blocks and 1,368,114,208 packed bytes.

| Draw | DE mean peak MB | Activation mean peak MB | DE minus activation B | DE file B | Activation file B | Matched | Visits |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026121603 | 1562.349568 | 1562.355712 | -6144 | 1368114208 | 1368114208 | yes | DE 2/2, activation 2/2 within cap |
| 2026121604 | 1562.234880 | 1561.561088 | 673792 | 1368114208 | 1368114208 | yes | DE 2/2, activation 2/2 within cap |
| 2026121605 | 1562.419200 | 1561.800704 | 618496 | 1368114208 | 1368114208 | yes | DE 2/2, activation 2/2 within cap |
| 2026121606 | 1562.300416 | 1562.001408 | 299008 | 1368114208 | 1368114208 | yes | DE 2/2, activation 2/2 within cap |
| 2026121607 | 1561.649152 | 1562.408960 | -759808 | 1368114208 | 1368114208 | yes | DE 2/2, activation 2/2 within cap |
| 2026121609 | 1562.306560 | 1562.150912 | 155648 | 1368114208 | 1368114208 | yes | DE 2/2, activation 2/2 within cap |
| 2026121610 | 1562.411008 | 1562.384384 | 26624 | 1368114208 | 1368114208 | yes | DE 2/2, activation 2/2 within cap |

**Table S3b.** Paired original-panel quality and throughput by draw. Differences are PhaseCert-DE minus activation. Accuracy differences use percentage points.

| Draw | WikiText-2 Δ | C4 Δ | PIQA pp Δ | HellaSwag pp Δ | ARC-Easy pp Δ | Short tok/s Δ | Long tok/s Δ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026121603 | -0.0092 | -0.0716 | -2.3438 | -0.7812 | 0.0000 | -0.0935 | 0.0181 |
| 2026121604 | -0.0001 | -0.0385 | 0.0000 | -0.7812 | -1.5625 | -0.0536 | 0.0080 |
| 2026121605 | 0.0196 | -0.0255 | -0.7812 | -0.7812 | -0.7812 | -0.0019 | 0.0134 |
| 2026121606 | 0.0108 | -0.0485 | -1.5625 | -0.7812 | 0.7812 | -0.3255 | -0.0953 |
| 2026121607 | 0.0350 | -0.0040 | -0.7812 | 0.0000 | -0.7812 | -0.0037 | 0.1567 |
| 2026121609 | -0.0055 | -0.0725 | 0.0000 | -1.5625 | -0.7812 | -0.2364 | -0.1541 |
| 2026121610 | -0.0022 | -0.0558 | -1.5625 | -0.7812 | -0.7812 | 0.0289 | -0.3341 |

Count matching holds size and nominal allocation counts fixed to isolate placement. The control ranks calibration-activation-weighted quantization error and produced one artifact across the seven recalibrations. The count-adjusted 1,500 and 1,700 MB activation controls are separately matched in seven draws each. [All 21 measured footprint comparisons](../runs/evidence/cpu-de-budget-v1.md#approximately-matched-footprints)

## S4. Historical matched Q5_K pairs

**Table S4.** Two interleaved historical mixed-versus-Q5_K matches. Effects are mixed minus Q5_K. These are descriptive original-panel results.

| Draw | Status | Packed bytes Δ | Peak MB Δ | WikiText-2 PPL Δ | C4 PPL Δ | Short tok/s Δ | Long tok/s Δ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026121604 | matched | 365568 | -0.139 | 0.019 | -0.011 | -0.582 | -0.236 |
| 2026121607 | matched | 731136 | 0.977 | 0.020 | -0.033 | -0.381 | -0.097 |

The later serialized-cap feasibility pass returned the same uniform Q5_K artifact on all seven draws. The uniform returns add no mixed-versus-uniform pairs. [Exact historical artifacts and visits](../runs/evidence/cpu-de-extension-v1.md#two-map-uniform-q5_k-comparison) · [Seven structural returns](../runs/evidence/cpu-de-q5-matched-v1.md)

## S5. Competitive memory certificate

**Table S5a.** Competitive artifact size, resident peak, headroom and screening cost. Means and sample SDs use the draw as unit.

| Cap MB | Arm | Eff. bits | File MB | Peak RAM MB | Headroom MB | Screen rejects | Screen s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1500 | Hard PhaseCert-DE | 4.893 ± 0.000 | 1,303.774 ± 0.000 | 1,497.929 ± 0.208 | 2.071 ± 0.208 | 0 | 401.50 |
| 1500 | Penalty DE | 4.930 ± 0.001 | 1,309.884 ± 0.178 | 1,503.985 ± 0.207 | -3.985 ± 0.207 | 0 | 0.00 |
| 1600 | Hard PhaseCert-DE | 5.373 ± 0.089 | 1,382.476 ± 14.538 | 1,576.575 ± 14.656 | 23.425 ± 14.656 | 0 | 395.35 |
| 1600 | Penalty DE | 5.523 ± 0.016 | 1,406.969 ± 2.582 | 1,601.166 ± 2.548 | -1.166 ± 2.548 | 0 | 0.00 |
| 1700 | Hard PhaseCert-DE | 5.917 ± 0.000 | 1,471.570 ± 0.000 | 1,665.737 ± 0.087 | 34.263 ± 0.087 | 7 | 773.28 |
| 1700 | Penalty DE | 6.111 ± 0.034 | 1,503.322 ± 5.558 | 1,697.485 ± 5.472 | 2.515 ± 5.472 | 0 | 0.00 |

**Table S5b.** Competitive independent outcomes. Visit denominators are 14/arm/cap. Draw success requires both visits to pass. A returned over-cap candidate is ineligible even when its process completed.

| Cap MB | Arm | Draw success | Within cap | Over cap | OOM | No artifact / non-eligible |
| --- | --- | --- | --- | --- | --- | --- |
| 1500 | Hard PhaseCert-DE | 7/7 | 14/14 (100.0%) | 0/14 (0.0%) | 0/14 (0.0%) | 0 / 0 |
| 1500 | Penalty DE | 0/7 | 0/14 (0.0%) | 14/14 (100.0%) | 0/14 (0.0%) | 0 / 7 |
| 1600 | Hard PhaseCert-DE | 7/7 | 14/14 (100.0%) | 0/14 (0.0%) | 0/14 (0.0%) | 0 / 0 |
| 1600 | Penalty DE | 4/7 | 8/14 (57.1%) | 6/14 (42.9%) | 0/14 (0.0%) | 0 / 3 |
| 1700 | Hard PhaseCert-DE | 7/7 | 14/14 (100.0%) | 0/14 (0.0%) | 0/14 (0.0%) | 0 / 0 |
| 1700 | Penalty DE | 5/7 | 10/14 (71.4%) | 4/14 (28.6%) | 0/14 (0.0%) | 0 / 2 |

**Table S5c.** Logged 1,600 MB competitive stage costs, aggregated across the seven draws.

| Arm | Optimizer s | Packing s | Measured screening s | Independent visits s | Encoded search repair moves |
| --- | --- | --- | --- | --- | --- |
| penalty_only | 2.29 | 382.07 | 0.00 | 804.17 | 0 |
| hard_verified | 2.50 | 383.32 | 395.35 | 771.89 | 29210 |

Zero confirmed OOMs in either arm leave zero OOM discordances. Over-cap completions remain ordinary completed processes under the observed classification. All 84 final visits across the six arm-by-cap cells were classifiable, with zero terminal invalid visits. Table S12 separates registered headroom and OOM results from the supplementary multi-budget Holm families.

## S6. Transfer across budgets

**Table S6a.** Original-panel quality and decode throughput across budgets. Quality includes scored over-cap returns. The 1,600 MB competitive arm is separate from the matched experiment.

| Budget MB | Method | Headroom MB | Wiki PPL | C4 PPL | PIQA % | HellaSwag % | ARC-Easy % | Short tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1500 | Hard PhaseCert-DE | 2.071 ± 0.208 | 10.821 ± 0.025 | 24.971 ± 0.034 | 74.777 ± 0.743 | 67.188 ± 0.638 | 73.661 ± 1.670 | 18.760 ± 0.203 |
| 1500 | Penalty DE | -3.985 ± 0.207 | 10.794 ± 0.037 | 24.942 ± 0.059 | 74.665 ± 0.615 | 67.188 ± 0.902 | 71.429 ± 2.249 | 18.746 ± 0.250 |
| 1500 | Count-adjusted activation | 1.999 ± 0.114 | 10.831 ± 0.000 | 25.123 ± 0.000 | 77.344 ± 0.000 | 67.969 ± 0.000 | 71.094 ± 0.000 | 18.790 ± 0.220 |
| 1600 | Hard PhaseCert-DE | 23.425 ± 14.656 | 10.645 ± 0.027 | 24.632 ± 0.062 | 74.107 ± 0.539 | 67.634 ± 0.886 | 73.884 ± 0.886 | 18.115 ± 0.432 |
| 1600 | Penalty DE | -1.166 ± 2.548 | 10.697 ± 0.025 | 24.670 ± 0.076 | 74.554 ± 0.615 | 66.853 ± 0.994 | 72.210 ± 2.156 | 17.881 ± 0.644 |
| 1700 | Hard PhaseCert-DE | 34.263 ± 0.087 | 10.554 ± 0.015 | 24.471 ± 0.024 | 75.223 ± 0.381 | 68.080 ± 1.051 | 73.326 ± 1.051 | 18.011 ± 0.082 |
| 1700 | Penalty DE | 2.515 ± 5.472 | 10.585 ± 0.023 | 24.501 ± 0.063 | 74.888 ± 0.295 | 67.746 ± 0.979 | 72.991 ± 1.486 | 17.794 ± 0.156 |
| 1700 | Count-adjusted activation | 34.302 ± 0.111 | 10.564 ± 0.000 | 24.511 ± 0.000 | 75.000 ± 0.000 | 67.188 ± 0.000 | 75.000 ± 0.000 | 17.943 ± 0.181 |

**Table S6b.** Draw-level classifications, mean resident working set and headroom at each budget.

| Budget MB | Method | Within/scheduled | Over cap | OOM | No eligible | Peak MB | Commit MB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1500 | Hard PhaseCert-DE | 7/7 | 0 | 0 | 0 | 1497.929 ± 0.208 | 1555.620 ± 0.107 |
| 1500 | Penalty DE | 0/7 | 7 | 0 | 7 | 1503.985 ± 0.207 | 1561.654 ± 0.162 |
| 1500 | Count-adjusted activation | 7/7 | 0 | 0 | 0 | 1498.001 ± 0.114 | 1555.560 ± 0.044 |
| 1600 | Hard PhaseCert-DE | 7/7 | 0 | 0 | 0 | 1576.575 ± 14.656 | 1634.559 ± 14.577 |
| 1600 | Penalty DE | 4/7 | 3 | 0 | 3 | 1601.166 ± 2.548 | 1659.168 ± 2.710 |
| 1700 | Hard PhaseCert-DE | 7/7 | 0 | 0 | 0 | 1665.737 ± 0.087 | 1723.529 ± 0.069 |
| 1700 | Penalty DE | 5/7 | 2 | 0 | 2 | 1697.485 ± 5.472 | 1755.537 ± 5.516 |
| 1700 | Count-adjusted activation | 7/7 | 0 | 0 | 0 | 1665.698 ± 0.111 | 1723.546 ± 0.106 |

At 1,500 MB the hard arm was about 6.06 MB lower and all penalty visits completed over cap. At 1,700 MB the hard arm had about 31.75 MB more mean headroom and all seven draws passed. The eligibility and violation contrasts at 1,500 MB are complementary views of the same seven discordances. [Budget results and pair families](../runs/manifests/cpu-de-budget-v1-results.json)

## S7. Measured verifier contribution

**Table S7a.** Selection changes relative to encoded-only mixed selection.

| Budget MB | Complete draws | Changed selections | Uniform skips | Over-cap screens | Failed screens | Fallback screens | Screen seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1500 | 7 | 0 | 0 | 0 | 0 | 0 | 401.50 |
| 1600 | 7 | 0 | 5 | 0 | 0 | 5 | 395.35 |
| 1700 | 7 | 7 | 0 | 7 | 0 | 7 | 773.28 |

**Table S7b.** Seven 1,700 MB candidates that passed encoded screening and exceeded the actual resident cap. The fallback passed on its screen and its two independent visits.

| Draw | First encoded bytes | Rejected peak MB | Fallback screen MB | Independent fallback peaks MB | First receipt | Fallback receipt |
| --- | --- | --- | --- | --- | --- | --- |
| 2026121603 | 1508857888 | 1,702.916 | 1,665.950 | 1,665.790, 1,665.733 | [initial](../runs/raw/cpu-de-budget-v1/1700/commands/000001.json) | [fallback](../runs/raw/cpu-de-budget-v1/1700/commands/000003.json) |
| 2026121604 | 1508857888 | 1,702.674 | 1,665.864 | 1,665.741, 1,665.917 | [initial](../runs/raw/cpu-de-budget-v1/1700/commands/000046.json) | [fallback](../runs/raw/cpu-de-budget-v1/1700/commands/000048.json) |
| 2026121605 | 1508857888 | 1,702.715 | 1,665.675 | 1,665.774, 1,665.765 | [initial](../runs/raw/cpu-de-budget-v1/1700/commands/000079.json) | [fallback](../runs/raw/cpu-de-budget-v1/1700/commands/000081.json) |
| 2026121606 | 1508857888 | 1,702.769 | 1,665.417 | 1,665.929, 1,665.634 | [initial](../runs/raw/cpu-de-budget-v1/1700/commands/000112.json) | [fallback](../runs/raw/cpu-de-budget-v1/1700/commands/000114.json) |
| 2026121607 | 1508857888 | 1,703.018 | 1,665.704 | 1,665.577, 1,665.532 | [initial](../runs/raw/cpu-de-budget-v1/1700/commands/000145.json) | [fallback](../runs/raw/cpu-de-budget-v1/1700/commands/000147.json) |
| 2026121609 | 1508857888 | 1,702.867 | 1,665.466 | 1,665.458, 1,665.978 | [initial](../runs/raw/cpu-de-budget-v1/1700/commands/000178.json) | [fallback](../runs/raw/cpu-de-budget-v1/1700/commands/000180.json) |
| 2026121610 | 1508857888 | 1,703.236 | 1,665.655 | 1,665.671, 1,665.819 | [initial](../runs/raw/cpu-de-budget-v1/1700/commands/000211.json) | [fallback](../runs/raw/cpu-de-budget-v1/1700/commands/000213.json) |

At 1,500 MB every first mixed proposal passed. At 1,600 MB five first proposals were uniform and skipped before measurement. At 1,700 MB resident measurement rejected all seven first mixed maps, changing seven selections. This counterfactual holds candidate order fixed and isolates the selection changes from the measured gate.

## S8. Same-artifact quality-memory ablation

**Table S8a.** Option A predictive scores for the exact 14 competitive GGUFs at 1,600 MB.

| Arm | Complete artifacts | WikiText-2 PPL | C4 PPL | PIQA % | HellaSwag % | ARC-Easy % |
| --- | --- | --- | --- | --- | --- | --- |
| Hard PhaseCert-DE | 7/7 | 10.108 ± 0.022 | 22.482 ± 0.039 | 74.442 ± 0.209 | 69.252 ± 0.894 | 76.507 ± 0.693 |
| Penalty DE | 7/7 | 10.168 ± 0.031 | 22.512 ± 0.051 | 73.549 ± 0.804 | 68.248 ± 0.922 | 75.391 ± 1.595 |

**Table S8b.** Precision and pre-existing deployment results for the same 14 artifacts.

| Arm | Effective bits | Peak RAM MB | Short tok/s | Long tok/s |
| --- | --- | --- | --- | --- |
| Hard PhaseCert-DE | 5.373 ± 0.089 | 1,576.575 ± 14.656 | 18.115 ± 0.432 | 16.898 ± 0.372 |
| Penalty DE | 5.523 ± 0.016 | 1,601.166 ± 2.548 | 17.881 ± 0.644 | 16.634 ± 0.756 |

**Table S8c.** Individual competitive artifacts and their Option A scores.

| Draw | Arm | GGUF hash | WikiText-2 PPL | C4 PPL | PIQA % | HellaSwag % | ARC-Easy % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026121603 | Penalty DE | ff01b1222e58 | 10.134 | 22.501 | 73.438 | 68.359 | 75.391 |
| 2026121603 | Hard PhaseCert-DE | 6ddd1ee0b966 | 10.114 | 22.494 | 74.609 | 70.312 | 75.781 |
| 2026121604 | Penalty DE | 716a11bccdac | 10.169 | 22.437 | 73.438 | 68.359 | 74.609 |
| 2026121604 | Hard PhaseCert-DE | 940fb88668d2 | 10.080 | 22.416 | 74.219 | 69.922 | 77.344 |
| 2026121605 | Penalty DE | ee1d63f24b76 | 10.152 | 22.499 | 73.438 | 68.359 | 75.000 |
| 2026121605 | Hard PhaseCert-DE | c9e6ade99b41 | 10.121 | 22.514 | 74.219 | 68.359 | 76.172 |
| 2026121606 | Penalty DE | bd9d257bf3e8 | 10.171 | 22.544 | 72.266 | 69.922 | 77.344 |
| 2026121606 | Hard PhaseCert-DE | 83e16234bc69 | 10.113 | 22.486 | 74.219 | 68.750 | 75.781 |
| 2026121607 | Penalty DE | 1f6c4bccf8c4 | 10.218 | 22.543 | 75.000 | 67.969 | 74.219 |
| 2026121607 | Hard PhaseCert-DE | 9df556a1a639 | 10.076 | 22.445 | 74.609 | 70.312 | 77.344 |
| 2026121609 | Penalty DE | feaffc0fe3b1 | 10.196 | 22.588 | 73.828 | 66.797 | 77.734 |
| 2026121609 | Hard PhaseCert-DE | 533379f696fc | 10.137 | 22.522 | 74.609 | 68.359 | 76.953 |
| 2026121610 | Penalty DE | edff7a74863b | 10.135 | 22.470 | 73.438 | 67.969 | 73.438 |
| 2026121610 | Hard PhaseCert-DE | 3634a22b54ba | 10.118 | 22.501 | 74.609 | 68.750 | 76.172 |

**Table S8d.** Precision and independent deployment results for the same exact GGUFs.

| Draw | Arm | GGUF hash | Effective bits | Peak RAM MB | Short tok/s | Long tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| 2026121603 | Penalty DE | ff01b1222e58 | 5.513 | 1,599.594 | 18.471 | 17.097 |
| 2026121603 | Hard PhaseCert-DE | 6ddd1ee0b966 | 5.321 | 1,567.572 | 18.615 | 17.310 |
| 2026121604 | Penalty DE | 716a11bccdac | 5.511 | 1,599.302 | 17.992 | 16.928 |
| 2026121604 | Hard PhaseCert-DE | 940fb88668d2 | 5.502 | 1,597.661 | 18.047 | 16.773 |
| 2026121605 | Penalty DE | ee1d63f24b76 | 5.516 | 1,599.805 | 18.099 | 16.839 |
| 2026121605 | Hard PhaseCert-DE | c9e6ade99b41 | 5.321 | 1,568.260 | 18.126 | 16.939 |
| 2026121606 | Penalty DE | bd9d257bf3e8 | 5.545 | 1,605.106 | 17.454 | 16.487 |
| 2026121606 | Hard PhaseCert-DE | 83e16234bc69 | 5.321 | 1,568.113 | 18.266 | 17.135 |
| 2026121607 | Penalty DE | 1f6c4bccf8c4 | 5.511 | 1,599.375 | 18.234 | 17.038 |
| 2026121607 | Hard PhaseCert-DE | 9df556a1a639 | 5.504 | 1,598.390 | 18.010 | 16.639 |
| 2026121609 | Penalty DE | feaffc0fe3b1 | 5.518 | 1,600.381 | 18.301 | 17.061 |
| 2026121609 | Hard PhaseCert-DE | 533379f696fc | 5.321 | 1,568.016 | 18.466 | 17.230 |
| 2026121610 | Penalty DE | edff7a74863b | 5.547 | 1,604.602 | 16.618 | 14.985 |
| 2026121610 | Hard PhaseCert-DE | 3634a22b54ba | 5.321 | 1,568.014 | 17.275 | 16.258 |

PIQA changed direction from −0.446 percentage points on the original panel to +0.893 on Option A. The five expanded quality tests were nonsignificant after Holm adjustment. Changes describe the combined search, encoded repair and measured-verification policy. [Complete artifact and scoring bindings](../runs/manifests/cpu-de-final-supplement-v1-results.json)

## S9. Repeat deployment robustness

![Resident working-set headroom across the three caps](phasecert-robustness.svg)

**Figure S1.** Sixty-three fresh process visits. The dashed zero line in each panel marks its cap. The three vertical scales differ and the horizontal positions separate visits within draw.

**Table S9.** New technical visits only. Peak statistics use seven draw means per cap.

| Budget MB | Draws | Distinct artifacts | Valid new visits | Draw mean peak ± SD | Median | Range of draw means | Worst peak | Minimum headroom | Within budget | Fully compliant draws | Confirmed OOM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1500 | 7 | 6 | 21 | 1,497.650 ± 1.039 | 1,498.055 | 1,495.295 to 1,498.097 | 1,498.329 | 1.671 | 21/21 (100.0%) | 7/7 (100.0%) | 0/21 (0.0%) |
| 1600 | 7 | 7 | 21 | 1,576.107 ± 14.771 | 1,568.104 | 1,565.811 to 1,597.809 | 1,598.308 | 1.692 | 21/21 (100.0%) | 7/7 (100.0%) | 0/21 (0.0%) |
| 1700 | 7 | 7 | 21 | 1,665.538 ± 0.166 | 1,665.513 | 1,665.326 to 1,665.843 | 1,666.109 | 33.891 | 21/21 (100.0%) | 7/7 (100.0%) | 0/21 (0.0%) |

The smallest headroom was 1.671 MB at 1,500 MB. The largest new increase from the accepted screen was 1.077 MB at 1,600 MB. The seven fallback artifacts all passed their additional visits. The nested and sometimes shared artifact identities prevent a future-failure estimate treating 63 instances as independent. [All per-case peaks and receipt IDs](../runs/evidence/cpu-de-memory-robustness-v1.md#a-per-artifact-robustness)

## S10. Cached optimizer and historical profiling costs

**Table S10a.** Prospective final fitness. J is the integer objective. Best and worst cover the observed draw-specific optima. Means and sample SDs use the seven draws.

| Optimizer | Runs | Fitness calls/run | Best / mean ± SD / median / worst J | Final gap (hits) |
| --- | --- | --- | --- | --- |
| PhaseCert-DE | 210 | 3,232 | 39,968,868 / 45,949,335.4 ± 5,657,873.9 / 44,774,759 / 55,857,763 | 0% (210/210) |
| Fixed mutation | 210 | 3,232 | 39,968,868 / 45,949,335.4 ± 5,657,873.9 / 44,774,759 / 55,857,763 | 0% (210/210) |
| Plain repair | 210 | 3,232 | 39,968,868 / 45,949,335.4 ± 5,657,873.9 / 44,774,759 / 55,857,763 | 0% (210/210) |
| Random search | 210 | 3,232 | 39,968,868 / 45,949,335.4 ± 5,657,873.9 / 44,774,759 / 55,857,763 | 0% (210/210) |
| MILP reference | 7 | — | 39,968,868 / 45,949,335.4 ± 5,657,873.9 / 44,774,759 / 55,857,763 | Exact |

**Table S10b.** Convergence, pre-repair infeasible proposals, repair moves and cached optimizer runtime. Gap area is the recorded generation-normalized integer surrogate gap.

| Optimizer | First hit (gen.) | Gap area | Over proxy (%) | Repair moves | Seconds/run |
| --- | --- | --- | --- | --- | --- |
| PhaseCert-DE | 10.024 ± 1.191 | 57,378.913 ± 18,319.805 | 12.490 ± 0.509 | 1,325.329 ± 39.172 | 0.116 ± 0.017 |
| Fixed mutation | 14.938 ± 0.788 | 99,531.792 ± 30,398.713 | 16.282 ± 0.546 | 1,633.652 ± 46.367 | 0.121 ± 0.018 |
| Plain repair | 10.043 ± 1.200 | 56,208.370 ± 16,167.672 | 12.438 ± 0.509 | 1,322.805 ± 39.392 | 0.110 ± 0.016 |
| Random search | 19.305 ± 3.308 | 47,872.322 ± 14,499.833 | 99.985 ± 0.000 | 64,787.300 ± 0.267 | 1.280 ± 0.192 |
| MILP reference | — | — | — | — | — |

All four arms have zero final gap and zero final-gap variance. The separate historical fixed-profile run had 30/30 DE hits and 29/30 random-search hits. The prospective study has 588 isolated profile scores, with 252 shared materialization receipts across three batches. The three prospective sessions consumed 19 h 49 min 34 s of logged elapsed time, excluding the intervals between nights. Cached optimization cost excludes reference generation, packing, scoring, measured screening and independent deployment. [Historical stage costs](../runs/evidence/cpu-calibration-draw.md#profiling-and-cache-cost) · [Historic fixed-profile plot](phasecert-optimizer.svg) · [Prospective execution log](../runs/evidence/cpu-de-prospective.md#execution-record)

## S11. Serialized Q5_K diagnostics

**Table S11.** Independent diagnostic counts under the two encoded limits.

| Bound | Runs | Uniform returns | Mixed returns | Distinct uniform/mixed | Exact hits | Fitness calls | DE s | MILP s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serialized | 210 | 190 | 20 | 1/2 | 190 | 678,720 | 18.081 | 0.179 |
| resident_derived | 210 | 150 | 60 | 1/2 | 210 | 678,720 | 18.593 | 0.210 |

At 1,403,208,736 bytes uniform Q5_K is the unique exact TRAIN-surrogate optimum on 7/7 draws. At the 1,409,172,512-byte resident-derived encoded cap, mixed maps are exact optima in two draws. The diagnostic uses 42 MILP solves (best, best distinct, and best mixed across two limits and seven draws) and 420 DE traces. This establishes surrogate optimality only. [Per-draw diagnostics and receipt paths](../runs/manifests/cpu-de-q5-surrogate-audit-v1-results.json)

## S12. Paired statistical results

For continuous endpoints + / = / − counts the direction favorable to the proposed arm, exact ties, and unfavorable differences. Mean Δ is in the original metric direction. Accuracy uses percentage points, computation time uses seconds, deployment latencies use ms or ms/token, and decode uses tokens/s. ¹ Binary rows instead give hard-only event / concordant / comparator-only event. A hard-only OOM or violation is unfavorable. Paired t intervals assume approximately normal differences; the signed-rank test assumes symmetry for a location interpretation. Exact zeros are omitted and tied absolute values receive midranks. Alpha is 0.05. Holm correction retains the frozen family size, including all-tied rows. All-tied prospective rows have no informative ranks.

Practical thresholds were +5 MB headroom, 5 MB for footprint/memory change, 1% relative PPL, 2 percentage points accuracy, 5% relative timing and five generations for first-hit improvement. Numeric tests exclude pairs without valid observations. Binary rates retain the scheduled draw denominator where defined. Technical visits are aggregated within draws.

**Table S12a.** Registered paired families and binary readouts.

| Frozen family / comparator | Endpoint | Pairs | Mean Δ | 95% t CI | + / = / − | Raw p | Holm p | Decision | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Registered primary 1600 | headroom (MB) | 7 | 24.5912 | 9.7470 to 39.4355 | 7/0/0 | 0.015625 | 0.015625 | Significant | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| matched_quality | wikitext2 | 7 | 0.0069 | -0.0078 to 0.0216 | 4/0/3 | 0.578125 | 0.578125 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| matched_quality | c4 | 7 | -0.0452 | -0.0682 to -0.0222 | 7/0/0 | 0.015625 | 0.078125 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| matched_quality | piqa | 7 | -1.0045 | -1.8084 to -0.2005 | 0/2/5 | 0.0625 | 0.1875 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| matched_quality | hellaswag | 7 | -0.7812 | -1.1984 to -0.3641 | 0/1/6 | 0.03125 | 0.125 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| matched_quality | arc_easy | 7 | -0.5580 | -1.2453 to 0.1292 | 1/1/5 | 0.1875 | 0.375 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| matched_deployment | peak RAM (MB) | 7 | 0.1439 | -0.3001 to 0.5880 | 2/0/5 | 0.375 | 1 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| matched_deployment | short_ttft_ms | 7 | 7.2928 | -0.8553 to 15.4409 | 2/0/5 | 0.109375 | 0.546875 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| matched_deployment | short_tpot_ms | 7 | 0.2992 | -0.0790 to 0.6773 | 1/0/6 | 0.078125 | 0.546875 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| matched_deployment | short_decode_tokens_per_second | 7 | -0.0979 | -0.2215 to 0.0256 | 1/0/6 | 0.078125 | 0.546875 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| matched_deployment | long_ttft_ms | 7 | -11.8425 | -50.8752 to 27.1901 | 4/0/3 | 0.46875 | 1 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| matched_deployment | long_tpot_ms | 7 | 0.1741 | -0.3325 to 0.6806 | 4/0/3 | 0.8125 | 1 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| matched_deployment | long_decode_tokens_per_second | 7 | -0.0554 | -0.2007 to 0.0900 | 4/0/3 | 0.8125 | 1 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| adaptive_vs_fixed | fixed_mutation/first_hit | 7 | -4.9143 | -5.7012 to -4.1273 | 7/0/0 | 0.015625 | 0.09375 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| adaptive_vs_fixed | fixed_mutation/gap_area | 7 | -42,152.8783 | -55,047.3917 to -29,258.3650 | 7/0/0 | 0.015625 | 0.09375 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| adaptive_vs_fixed | fixed_mutation/final_gap | 7 | 0.0000 | 0.0000 to 0.0000 | 0/7/0 | — | — | No ranks | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| adaptive_vs_fixed | fixed_mutation/over proxy (%) | 7 | -0.0379 | -0.0408 to -0.0350 | 7/0/0 | 0.015625 | 0.09375 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| adaptive_vs_fixed | fixed_mutation/repair_moves | 7 | -308.3238 | -332.4519 to -284.1957 | 7/0/0 | 0.015625 | 0.09375 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| adaptive_vs_fixed | fixed_mutation/seconds | 7 | -0.0053 | -0.0090 to -0.0016 | 7/0/0 | 0.015625 | 0.09375 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| optimizer_controls_exploratory | plain_repair/first_hit | 7 | -0.0190 | -0.0540 to 0.0159 | 2/5/0 | 0.5 | 1 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| optimizer_controls_exploratory | plain_repair/gap_area | 7 | 1,170.5431 | -946.9490 to 3,288.0351 | 0/5/2 | 0.5 | 1 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| optimizer_controls_exploratory | plain_repair/final_gap | 7 | 0.0000 | 0.0000 to 0.0000 | 0/7/0 | — | — | No ranks | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| optimizer_controls_exploratory | plain_repair/over proxy (%) | 7 | 0.0005 | -0.0005 to 0.0015 | 0/3/4 | 0.125 | 0.75 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| optimizer_controls_exploratory | plain_repair/repair_moves | 7 | 2.5238 | -2.6539 to 7.7016 | 0/3/4 | 0.125 | 0.75 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| optimizer_controls_exploratory | plain_repair/seconds | 7 | 0.0052 | 0.0031 to 0.0072 | 0/0/7 | 0.015625 | 0.1875 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| optimizer_controls_exploratory | random_search/first_hit | 7 | -9.2810 | -12.1137 to -6.4482 | 7/0/0 | 0.015625 | 0.1875 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| optimizer_controls_exploratory | random_search/gap_area | 7 | 9,506.5911 | 3,841.9323 to 15,171.2500 | 0/0/7 | 0.015625 | 0.1875 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| optimizer_controls_exploratory | random_search/final_gap | 7 | 0.0000 | 0.0000 to 0.0000 | 0/7/0 | — | — | No ranks | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| optimizer_controls_exploratory | random_search/over proxy (%) | 7 | -0.8749 | -0.8797 to -0.8702 | 7/0/0 | 0.015625 | 0.1875 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| optimizer_controls_exploratory | random_search/repair_moves | 7 | -63,461.9714 | -63,498.1271 to -63,425.8158 | 7/0/0 | 0.015625 | 0.1875 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| optimizer_controls_exploratory | random_search/seconds | 7 | -1.1649 | -1.3278 to -1.0020 | 7/0/0 | 0.015625 | 0.1875 | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| Registered 1600 binary | oom | 7 | — | — | 0/7/0¹ | 1.0 | — | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |
| Registered 1600 binary | success | 7 | — | — | 3/4/0¹ | 0.25 | — | No | [manifest](../runs/manifests/cpu-de-prospective-analysis.json) |

**Table S12b.** Supplementary competitive quality, deployment and binary families. Original and expanded panels retain their own tests.

| Frozen family / comparator | Endpoint | Pairs | Mean Δ | 95% t CI | + / = / − | Raw p | Holm p | Decision | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1600000000 hard vs penalty_only quality | wikitext2 | 7 | -0.0525 | -0.0941 to -0.0109 | 6/0/1 | 0.03125 | 0.15625 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1600000000 hard vs penalty_only quality | c4 | 7 | -0.0371 | -0.1107 to 0.0365 | 5/0/2 | 0.296875 | 0.5 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1600000000 hard vs penalty_only quality | piqa | 7 | -0.4464 | -0.8326 to -0.0602 | 0/3/4 | 0.125 | 0.5 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1600000000 hard vs penalty_only quality | hellaswag | 7 | 0.7812 | -0.4702 to 2.0327 | 4/1/2 | 0.25 | 0.5 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1600000000 hard vs penalty_only quality | arc_easy | 7 | 1.6741 | -0.3877 to 3.7359 | 5/1/1 | 0.15625 | 0.5 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1600000000 hard vs penalty_only deployment | headroom (MB) | 7 | 24.5912 | 9.7470 to 39.4355 | 7/0/0 | 0.015625 | 0.109375 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1600000000 hard vs penalty_only deployment | short_decode_tokens_per_second | 7 | 0.2338 | -0.1061 to 0.5737 | 6/0/1 | 0.15625 | 0.625 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1600000000 hard vs penalty_only deployment | long_decode_tokens_per_second | 7 | 0.2643 | -0.2448 to 0.7735 | 5/0/2 | 0.296875 | 0.625 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1600000000 hard vs penalty_only deployment | short_ttft_ms | 7 | -28.9362 | -42.7934 to -15.0789 | 7/0/0 | 0.015625 | 0.109375 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1600000000 hard vs penalty_only deployment | short_tpot_ms | 7 | -0.7832 | -1.9249 to 0.3585 | 6/0/1 | 0.15625 | 0.625 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1600000000 hard vs penalty_only deployment | long_ttft_ms | 7 | -237.4631 | -361.4498 to -113.4763 | 7/0/0 | 0.015625 | 0.109375 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1600000000 hard vs penalty_only deployment | long_tpot_ms | 7 | -1.0569 | -3.1199 to 1.0061 | 5/0/2 | 0.296875 | 0.625 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1600000000 hard vs penalty_only binary | eligible | 7 | — | — | 3/4/0¹ | 0.25 | 0.75 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1600000000 hard vs penalty_only binary | violation | 7 | — | — | 0/4/3¹ | 0.25 | 0.75 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1600000000 hard vs penalty_only binary | oom | 7 | — | — | 0/7/0¹ | 1.0 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs penalty_only quality | wikitext2 | 7 | 0.0265 | -0.0179 to 0.0709 | 2/0/5 | 0.15625 | 0.625 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs penalty_only quality | c4 | 7 | 0.0289 | -0.0245 to 0.0822 | 2/0/5 | 0.21875 | 0.65625 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs penalty_only quality | piqa | 7 | 0.1116 | -0.8603 to 1.0836 | 2/2/3 | 0.625 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs penalty_only quality | hellaswag | 7 | 0.0000 | -0.8343 to 0.8343 | 2/2/3 | 1.0 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs penalty_only quality | arc_easy | 7 | 2.2321 | 0.5936 to 3.8707 | 6/1/0 | 0.03125 | 0.15625 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs penalty_only deployment | headroom (MB) | 7 | 6.0559 | 5.8735 to 6.2384 | 7/0/0 | 0.015625 | 0.109375 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs penalty_only deployment | short_decode_tokens_per_second | 7 | 0.0138 | -0.2074 to 0.2351 | 4/0/3 | 1.0 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs penalty_only deployment | long_decode_tokens_per_second | 7 | 0.0354 | -0.1362 to 0.2070 | 3/0/4 | 0.9375 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs penalty_only deployment | short_ttft_ms | 7 | 4.1249 | -13.8094 to 22.0593 | 4/0/3 | 0.8125 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs penalty_only deployment | short_tpot_ms | 7 | -0.0372 | -0.6783 to 0.6039 | 4/0/3 | 0.9375 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs penalty_only deployment | long_ttft_ms | 7 | 8.2900 | -58.5128 to 75.0928 | 4/0/3 | 0.9375 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs penalty_only deployment | long_tpot_ms | 7 | -0.1191 | -0.7216 to 0.4835 | 3/0/4 | 0.9375 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs penalty_only binary | eligible | 7 | — | — | 7/0/0¹ | 0.015625 | 0.046875 | Significant | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs penalty_only binary | violation | 7 | — | — | 0/0/7¹ | 0.015625 | 0.046875 | Significant | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs penalty_only binary | oom | 7 | — | — | 0/7/0¹ | 1.0 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs activation_adjusted quality | wikitext2 | 7 | -0.0102 | -0.0328 to 0.0125 | 4/0/3 | 0.34375 | 0.34375 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs activation_adjusted quality | c4 | 7 | -0.1524 | -0.1840 to -0.1209 | 7/0/0 | 0.015625 | 0.078125 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs activation_adjusted quality | piqa | 7 | -2.5670 | -3.2542 to -1.8797 | 0/0/7 | 0.015625 | 0.078125 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs activation_adjusted quality | hellaswag | 7 | -0.7812 | -1.3712 to -0.1913 | 0/2/5 | 0.0625 | 0.125 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs activation_adjusted quality | arc_easy | 7 | 2.5670 | 1.0221 to 4.1118 | 7/0/0 | 0.015625 | 0.078125 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs activation_adjusted deployment | headroom (MB) | 7 | 0.0717 | -0.1735 to 0.3168 | 4/0/3 | 0.46875 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs activation_adjusted deployment | short_decode_tokens_per_second | 7 | -0.0309 | -0.2695 to 0.2077 | 4/0/3 | 1.0 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs activation_adjusted deployment | long_decode_tokens_per_second | 7 | 0.0064 | -0.2652 to 0.2780 | 3/0/4 | 1.0 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs activation_adjusted deployment | short_ttft_ms | 7 | -3.3527 | -17.7051 to 10.9997 | 4/0/3 | 0.578125 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs activation_adjusted deployment | short_tpot_ms | 7 | 0.0699 | -0.6366 to 0.7764 | 4/0/3 | 1.0 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs activation_adjusted deployment | long_ttft_ms | 7 | -14.3313 | -48.0595 to 19.3968 | 5/0/2 | 0.375 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs activation_adjusted deployment | long_tpot_ms | 7 | -0.0228 | -0.9602 to 0.9147 | 2/0/5 | 0.9375 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs activation_adjusted binary | eligible | 7 | — | — | 0/7/0¹ | 1.0 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs activation_adjusted binary | oom | 7 | — | — | 0/7/0¹ | 1.0 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1500000000 hard vs activation_adjusted binary | violation | 7 | — | — | 0/7/0¹ | 1.0 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs penalty_only quality | wikitext2 | 7 | -0.0311 | -0.0604 to -0.0018 | 6/0/1 | 0.078125 | 0.390625 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs penalty_only quality | c4 | 7 | -0.0306 | -0.1070 to 0.0458 | 5/0/2 | 0.46875 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs penalty_only quality | piqa | 7 | 0.3348 | -0.0514 to 0.7210 | 3/4/0 | 0.25 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs penalty_only quality | hellaswag | 7 | 0.3348 | -1.1610 to 1.8306 | 3/1/3 | 0.8125 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs penalty_only quality | arc_easy | 7 | 0.3348 | -1.5241 to 2.1937 | 2/1/4 | 1.0 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs penalty_only deployment | headroom (MB) | 7 | 31.7475 | 26.6923 to 36.8028 | 7/0/0 | 0.015625 | 0.109375 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs penalty_only deployment | short_decode_tokens_per_second | 7 | 0.2170 | 0.0251 to 0.4089 | 6/0/1 | 0.03125 | 0.125 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs penalty_only deployment | long_decode_tokens_per_second | 7 | 0.0393 | -0.1272 to 0.2058 | 4/0/3 | 0.578125 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs penalty_only deployment | short_ttft_ms | 7 | -69.6282 | -88.9022 to -50.3543 | 7/0/0 | 0.015625 | 0.109375 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs penalty_only deployment | short_tpot_ms | 7 | -0.7013 | -1.3340 to -0.0685 | 6/0/1 | 0.03125 | 0.125 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs penalty_only deployment | long_ttft_ms | 7 | -640.7515 | -733.9862 to -547.5169 | 7/0/0 | 0.015625 | 0.109375 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs penalty_only deployment | long_tpot_ms | 7 | -0.1350 | -0.7714 to 0.5013 | 4/0/3 | 0.578125 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs penalty_only binary | eligible | 7 | — | — | 2/5/0¹ | 0.5 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs penalty_only binary | violation | 7 | — | — | 0/5/2¹ | 0.5 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs penalty_only binary | oom | 7 | — | — | 0/7/0¹ | 1.0 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs activation_adjusted quality | wikitext2 | 7 | -0.0099 | -0.0241 to 0.0044 | 6/0/1 | 0.15625 | 0.375 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs activation_adjusted quality | c4 | 7 | -0.0404 | -0.0630 to -0.0177 | 7/0/0 | 0.015625 | 0.078125 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs activation_adjusted quality | piqa | 7 | 0.2232 | -0.1293 to 0.5758 | 2/5/0 | 0.5 | 0.5 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs activation_adjusted quality | hellaswag | 7 | 0.8929 | -0.0791 to 1.8648 | 5/1/1 | 0.125 | 0.375 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs activation_adjusted quality | arc_easy | 7 | -1.6741 | -2.6461 to -0.7022 | 0/1/6 | 0.03125 | 0.125 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs activation_adjusted deployment | headroom (MB) | 7 | -0.0389 | -0.1888 to 0.1110 | 2/0/5 | 0.578125 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs activation_adjusted deployment | short_decode_tokens_per_second | 7 | 0.0675 | -0.0916 to 0.2265 | 4/0/3 | 0.375 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs activation_adjusted deployment | long_decode_tokens_per_second | 7 | -0.1430 | -0.2787 to -0.0074 | 1/0/6 | 0.046875 | 0.328125 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs activation_adjusted deployment | short_ttft_ms | 7 | 6.3452 | -6.4018 to 19.0922 | 2/0/5 | 0.296875 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs activation_adjusted deployment | short_tpot_ms | 7 | -0.2343 | -0.7440 to 0.2754 | 4/0/3 | 0.375 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs activation_adjusted deployment | long_ttft_ms | 7 | -0.7573 | -23.3478 to 21.8331 | 3/0/4 | 0.9375 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs activation_adjusted deployment | long_tpot_ms | 7 | 0.5401 | 0.0219 to 1.0583 | 1/0/6 | 0.046875 | 0.328125 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs activation_adjusted binary | eligible | 7 | — | — | 0/7/0¹ | 1.0 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs activation_adjusted binary | oom | 7 | — | — | 0/7/0¹ | 1.0 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| 1700000000 hard vs activation_adjusted binary | violation | 7 | — | — | 0/7/0¹ | 1.0 | 1 | No | [manifest](../runs/manifests/cpu-de-budget-v1-results.json) |
| night1_original_quality_tests | wikitext2 | 7 | -0.0525 | -0.0941 to -0.0109 | 6/0/1 | 0.03125 | 0.15625 | No | [manifest](../runs/manifests/cpu-de-final-supplement-v1-results.json) |
| night1_original_quality_tests | c4 | 7 | -0.0371 | -0.1107 to 0.0365 | 5/0/2 | 0.296875 | 0.5 | No | [manifest](../runs/manifests/cpu-de-final-supplement-v1-results.json) |
| night1_original_quality_tests | piqa | 7 | -0.4464 | -0.8326 to -0.0602 | 0/3/4 | 0.125 | 0.5 | No | [manifest](../runs/manifests/cpu-de-final-supplement-v1-results.json) |
| night1_original_quality_tests | hellaswag | 7 | 0.7812 | -0.4702 to 2.0327 | 4/1/2 | 0.25 | 0.5 | No | [manifest](../runs/manifests/cpu-de-final-supplement-v1-results.json) |
| night1_original_quality_tests | arc_easy | 7 | 1.6741 | -0.3877 to 3.7359 | 5/1/1 | 0.15625 | 0.5 | No | [manifest](../runs/manifests/cpu-de-final-supplement-v1-results.json) |
| night1_original_speed_tests | short | 7 | 0.2338 | -0.1061 to 0.5737 | 6/0/1 | 0.15625 | 0.3125 | No | [manifest](../runs/manifests/cpu-de-final-supplement-v1-results.json) |
| night1_original_speed_tests | long | 7 | 0.2643 | -0.2448 to 0.7735 | 5/0/2 | 0.296875 | 0.3125 | No | [manifest](../runs/manifests/cpu-de-final-supplement-v1-results.json) |
| expanded_ablation_tests | wikitext2 | 7 | -0.0594 | -0.1006 to -0.0181 | 7/0/0 | 0.015625 | 0.078125 | No | [manifest](../runs/manifests/cpu-de-final-supplement-v1-results.json) |
| expanded_ablation_tests | c4 | 7 | -0.0293 | -0.0722 to 0.0137 | 5/0/2 | 0.21875 | 0.40625 | No | [manifest](../runs/manifests/cpu-de-final-supplement-v1-results.json) |
| expanded_ablation_tests | piqa | 7 | 0.8929 | 0.2428 to 1.5429 | 6/0/1 | 0.03125 | 0.125 | No | [manifest](../runs/manifests/cpu-de-final-supplement-v1-results.json) |
| expanded_ablation_tests | hellaswag | 7 | 1.0045 | -0.1352 to 2.1442 | 5/1/1 | 0.09375 | 0.28125 | No | [manifest](../runs/manifests/cpu-de-final-supplement-v1-results.json) |
| expanded_ablation_tests | arc_easy | 7 | 1.1161 | -0.5967 to 2.8288 | 5/0/2 | 0.203125 | 0.40625 | No | [manifest](../runs/manifests/cpu-de-final-supplement-v1-results.json) |

Earlier comparisons remain in the [complete 151-row audit index](../runs/evidence/instructor-feedback-audit-v1/paired-statistics.csv). They were not pooled into the prospective families.

## S13. Earlier matched-size KL control

The historical MILP scoring ablation held six Q4_K and 22 Q5_K blocks and 1,368,114,208 file bytes fixed. On its in-sample TRAIN prefix, block-specific scoring gave PPL 13.274590 versus 13.374741 for format-average placement, a derived difference of 0.100151 from the printed means. This single placement comparison used a separate peak-commit acceptance protocol. The original four-format engineering check verified 196 eligible matrix types at readback, including different choices for blocks within a former depth group. [Historical ablation inputs and receipts](../runs/manifests/p1-p5-block-kl-ablation.json)
