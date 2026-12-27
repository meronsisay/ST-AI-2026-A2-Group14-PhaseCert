# PhaseCert-DE CPU deployment and validation

Status **complete native and GPTQ**. Random calibration seeds 2026121201, 2026121202 and 2026121203. The fixed TRAIN prefix is descriptive. Each perplexity result uses 16 validation windows. Each zero-shot score uses 128 items. Peak working set is decimal MB. Rate and latency columns show short / long workloads with 128 / 1,024 input tokens and 64 generated tokens. The native deployment protocol uses llama-server b12900 on the Ryzen 7 8840HS, eight CPU threads, one slot and no mmap. The frozen working-set cap is 1,600,000,000 bytes. Peak process commit is in the manifest.

| Method | WikiText-2 PPL | C4 PPL | PIQA | HellaSwag | ARC-Easy | Peak RSS (MB) | Decode (tok/s) | TTFT (ms) | TPOT (ms/token) | Budget status | Receipts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP16 | 10.4952 | 24.2266 | 74.22% | 67.19% | 73.44% | 3,747.25 | 10.51 / 10.07 | 1,436.43 / 12,157.15 | 95.17 / 99.34 | completed over cap | [visit](../../runs/raw/cpu-ram-pilot/commands/000007.json) · [scores](../../runs/raw/cpu-study/validation/fc89e330deb3fd8fa560f1c0f35a1e2b8da96d59e13445559ed190307a6f5649-scores.json) |
| Uniform Q8_0 | 10.4827 | 24.3041 | 75.00% | 68.75% | 73.44% | 2,084.82 | 15.34 / 14.44 | 969.77 / 7,159.26 | 65.21 / 69.31 | completed over cap | [visit](../../runs/raw/cpu-ram-pilot/commands/000006.json) · [scores](../../runs/raw/cpu-study/validation/638c616e65580140670a5ee88d09e4c4adce3e67cf7d11e4090a91f2657a0a39-scores.json) |
| Uniform Q4_K | 11.0455 | 25.2771 | 75.78% | 67.19% | 68.75% | 1,430.26 | 18.39 / 18.01 | 507.96 / 3,938.36 | 55.08 / 55.58 | completed within cap | [visit](../../runs/raw/cpu-ram-pilot/commands/000005.json) · [scores](../../runs/raw/cpu-study/validation/2e39c294d50b62d4e94b0a55035b9c731b1ec055e4e77b234960d3bfbae03820-scores.json) |
| Uniform Q5_K | 10.5905 | 24.5739 | 75.00% | 68.75% | 73.44% | 1,597.54 | 18.05 / 16.92 | 419.81 / 2,812.39 | 55.40 / 59.09 | completed within cap | [visit](../../runs/raw/cpu-ram-pilot/commands/000003.json) · [scores](../../runs/raw/cpu-study/validation/f69942550afb2ea5ac0fd5d1da71852db55d39a10a939177b5555e5ab0e53d38-scores.json) |
| PhaseCert-DE (2026121201) | 10.6841 | 24.6549 | 74.22% | 67.97% | 72.66% | 1,562.32 | 18.55 / 17.19 | 429.74 / 3,098.84 | 53.90 / 58.19 | completed within cap | [visit](../../runs/raw/cpu-calibration-draw/commands/000114.json) · [scores](../../runs/raw/cpu-study/validation/383dcd572ff7d8f8e8cd9e1555b821adfde309fc903377397b311221fab111e2-scores.json) |
| Activation sensitivity (2026121201) | 10.6665 | 24.7530 | 75.00% | 67.97% | 74.22% | 1,561.74 | 18.50 / 17.01 | 448.14 / 3,071.28 | 54.05 / 58.79 | completed within cap | [visit](../../runs/raw/cpu-calibration-draw/commands/000116.json) · [scores](../../runs/raw/cpu-study/validation/ccdc0c437c22b1f5124102e4dcd53dadca7f5fbacf88a204b22abb339cb7cc58-scores.json) |
| PhaseCert-DE (2026121202) | 10.7015 | 24.7490 | 74.22% | 67.97% | 73.44% | 1,562.30 | 18.71 / 17.59 | 415.19 / 3,135.87 | 53.45 / 56.87 | completed within cap | [visit](../../runs/raw/cpu-study/cpu-de-study-3-seed-2026121202/commands/000100.json) · [scores](../../runs/raw/cpu-study/validation/5e6e35070b84c7d076f26fa02fbfa1ad96b024e02fc4c4923b9f1ffc5e103bf4-scores.json) |
| Activation sensitivity (2026121202) | 10.6665 | 24.7530 | 75.00% | 67.97% | 74.22% | 1,562.38 | 18.44 / 17.07 | 420.29 / 3,092.27 | 54.23 / 58.59 | completed within cap | [visit](../../runs/raw/cpu-study/cpu-de-study-3-seed-2026121202/commands/000106.json) · [scores](../../runs/raw/cpu-study/validation/ccdc0c437c22b1f5124102e4dcd53dadca7f5fbacf88a204b22abb339cb7cc58-scores.json) |
| PhaseCert-DE (2026121203) | 10.6709 | 24.6874 | 73.44% | 66.41% | 74.22% | 1,562.21 | 18.51 / 17.06 | 414.48 / 3,071.92 | 54.02 / 58.61 | completed within cap | [visit](../../runs/raw/cpu-study/cpu-de-study-3-seed-2026121203/commands/000100.json) · [scores](../../runs/raw/cpu-study/validation/468cb1805768fc7eb05b66f371c5be8985661208e2dad282e065f630fc8cd2f8-scores.json) |
| Activation sensitivity (2026121203) | 10.6665 | 24.7530 | 75.00% | 67.97% | 74.22% | 1,562.14 | 18.61 / 17.16 | 449.54 / 3,094.46 | 53.74 / 58.28 | completed within cap | [visit](../../runs/raw/cpu-study/cpu-de-study-3-seed-2026121203/commands/000102.json) · [scores](../../runs/raw/cpu-study/validation/ccdc0c437c22b1f5124102e4dcd53dadca7f5fbacf88a204b22abb339cb7cc58-scores.json) |
| Vendor GPTQ (Torch CPU reference) | 11.6240 | 25.9760 | 75.00% | 67.97% | 75.00% | 2,037.42 | 0.19 / 0.18 | 6,596.67 / 14,185.98 | 5,367.71 / 5,406.55 | completed over cap | [manifest](../manifests/cpu-gptq-validation.json) · [worker peak](../../runs/raw/cpu-feasibility/quant-backend/validation/deployment-2026-12-12T20-52-50.478691+00-00.process.json) |

## Selected allocations by draw

| Draw | Method | Map | Block formats | Packed bytes | Optimizer s | Objective evaluations |
| --- | --- | --- | --- | --- | --- | --- |
| 2026121201 | PhaseCert-DE | 948f3438d904 | 7 Q4_K, 20 Q5_K, 1 Q6_K | 1,368,479,776 | 0.1176 | 3232 |
| 2026121201 | Activation sensitivity | d3167c35c1df | 6 Q4_K, 22 Q5_K | 1,368,114,208 | n/r | n/r |
| 2026121202 | PhaseCert-DE | 05b5a3cdab60 | 6 Q4_K, 22 Q5_K | 1,368,114,208 | 0.1089 | 3232 |
| 2026121202 | Activation sensitivity | d3167c35c1df | 6 Q4_K, 22 Q5_K | 1,368,114,208 | n/r | n/r |
| 2026121203 | PhaseCert-DE | b76b410ea1d3 | 6 Q4_K, 22 Q5_K | 1,368,114,208 | 0.0800 | 3232 |
| 2026121203 | Activation sensitivity | d3167c35c1df | 6 Q4_K, 22 Q5_K | 1,368,114,208 | n/r | n/r |

## Calibration variability

| Method | Endpoint | Draws | Mean | Sample SD | Range |
| --- | --- | --- | --- | --- | --- |
| PhaseCert-DE | peak_working_set_mb | 3 | 1,562.276 | 0.062 | 1,562.206 to 1,562.325 |
| PhaseCert-DE | wikitext2 | 3 | 10.685 | 0.015 | 10.671 to 10.702 |
| PhaseCert-DE | c4 | 3 | 24.697 | 0.048 | 24.655 to 24.749 |
| PhaseCert-DE | piqa | 3 | 0.740 | 0.005 | 0.734 to 0.742 |
| PhaseCert-DE | hellaswag | 3 | 0.674 | 0.009 | 0.664 to 0.680 |
| PhaseCert-DE | arc_easy | 3 | 0.734 | 0.008 | 0.727 to 0.742 |
| PhaseCert-DE | short_ttft_ms | 3 | 419.801 | 8.612 | 414.477 to 429.736 |
| PhaseCert-DE | short_tpot_ms | 3 | 53.790 | 0.301 | 53.448 to 54.017 |
| PhaseCert-DE | short_decode_tokens_per_second | 3 | 18.592 | 0.104 | 18.514 to 18.710 |
| PhaseCert-DE | long_ttft_ms | 3 | 3,102.208 | 32.110 | 3,071.915 to 3,135.870 |
| PhaseCert-DE | long_tpot_ms | 3 | 57.890 | 0.910 | 56.869 to 58.613 |
| PhaseCert-DE | long_decode_tokens_per_second | 3 | 17.279 | 0.272 | 17.065 to 17.585 |
| Activation sensitivity | peak_working_set_mb | 3 | 1,562.085 | 0.323 | 1,561.739 to 1,562.378 |
| Activation sensitivity | wikitext2 | 3 | 10.667 | 0.000 | 10.667 to 10.667 |
| Activation sensitivity | c4 | 3 | 24.753 | 0.000 | 24.753 to 24.753 |
| Activation sensitivity | piqa | 3 | 0.750 | 0.000 | 0.750 to 0.750 |
| Activation sensitivity | hellaswag | 3 | 0.680 | 0.000 | 0.680 to 0.680 |
| Activation sensitivity | arc_easy | 3 | 0.742 | 0.000 | 0.742 to 0.742 |
| Activation sensitivity | short_ttft_ms | 3 | 439.325 | 16.500 | 420.290 to 449.542 |
| Activation sensitivity | short_tpot_ms | 3 | 54.006 | 0.247 | 53.741 to 54.231 |
| Activation sensitivity | short_decode_tokens_per_second | 3 | 18.517 | 0.085 | 18.440 to 18.608 |
| Activation sensitivity | long_ttft_ms | 3 | 3,086.002 | 12.800 | 3,071.276 to 3,094.457 |
| Activation sensitivity | long_tpot_ms | 3 | 58.554 | 0.260 | 58.278 to 58.793 |
| Activation sensitivity | long_decode_tokens_per_second | 3 | 17.080 | 0.075 | 17.012 to 17.160 |

## Wilcoxon and Win/Tie/Loss

The comparison is PhaseCert-DE versus the same-draw activation control. Positive raw differences mean PhaseCert-DE is numerically larger. A win follows the endpoint direction. With at most three nonzero independent pairs the exact two-sided p-value cannot be below 0.25. P-values below are descriptive and carry no calibration-level significance claim.

| Family | Endpoint | Pairs | Win / Tie / Loss | Exact p | Holm p | Raw paired differences in seed order |
| --- | --- | --- | --- | --- | --- | --- |
| quality | wikitext2 | 3 | 0 / 0 / 3 | 0.250 | 1.000 | 0.018 / 0.035 / 0.004 |
| quality | c4 | 3 | 3 / 0 / 0 | 0.250 | 1.000 | -0.098 / -0.004 / -0.066 |
| quality | piqa | 3 | 0 / 0 / 3 | 0.250 | 1.000 | -0.008 / -0.008 / -0.016 |
| quality | hellaswag | 3 | 0 / 2 / 1 | 1.000 | 1.000 | 0.000 / 0.000 / -0.016 |
| quality | arc_easy | 3 | 0 / 1 / 2 | 0.500 | 1.000 | -0.016 / -0.008 / 0.000 |
| deployment | short_ttft_ms | 3 | 3 / 0 / 0 | 0.250 | 1.000 | -18.406 / -5.101 / -35.065 |
| deployment | short_tpot_ms | 3 | 2 / 0 / 1 | 0.750 | 1.000 | -0.142 / -0.783 / 0.276 |
| deployment | short_decode_tokens_per_second | 3 | 2 / 0 / 1 | 0.750 | 1.000 | 0.049 / 0.270 / -0.094 |
| deployment | long_ttft_ms | 3 | 1 / 0 / 2 | 0.500 | 1.000 | 27.563 / 43.598 / -22.541 |
| deployment | long_tpot_ms | 3 | 2 / 0 / 1 | 0.500 | 1.000 | -0.604 / -1.724 / 0.335 |
| deployment | long_decode_tokens_per_second | 3 | 2 / 0 / 1 | 0.500 | 1.000 | 0.174 / 0.517 / -0.095 |
| deployment | peak_working_set_bytes | 3 | 1 / 0 / 2 | 0.750 | 1.000 | 585,728.000 / -81,920.000 / 69,632.000 |

## Paired memory-certificate ablation

| Arm | Peak RSS MB, mean ± SD | Headroom MB, mean ± SD | Over cap / completed | OOM / classifiable | Success / draws | Verifier rejections | No eligible output | Other failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| penalty_only | 2,084.59 ± 0.44 | -484.59 ± 0.44 | 3/3 (100%, exact 95% CI 29%–100%) | 0/3 (0%, exact 95% CI 0%–71%) | 0/3 (0%, exact 95% CI 0%–71%) | 0 | 0 | 0 |
| hard_verified | 1,562.05 ± 0.11 | 37.95 ± 0.11 | 0/3 (0%, exact 95% CI 0%–71%) | 0/3 (0%, exact 95% CI 0%–71%) | 3/3 (100%, exact 95% CI 29%–100%) | 3 | 0 | 0 |

Headroom Wilcoxon p = 0.250. Hard versus penalty headroom wins / ties / losses = 3 / 0 / 0. Exact McNemar p = 1.000 over 3 classifiable pairs. The number of discordant pairs is 0. Over-cap completions are counted separately from OOM.

- 2026121201, penalty_only, completed over cap, peak and headroom bytes 2,084,106,240 / -484,106,240. [Raw visit](../../runs/raw/cpu-calibration-draw/commands/000120.json)
- 2026121201, hard_verified, completed within cap, peak and headroom bytes 1,562,165,248 / 37,834,752. [Raw visit](../../runs/raw/cpu-calibration-draw/commands/000121.json)
- 2026121202, penalty_only, completed over cap, peak and headroom bytes 2,084,687,872 / -484,687,872. [Raw visit](../../runs/raw/cpu-study/cpu-de-study-3-seed-2026121202/commands/000110.json)
- 2026121202, hard_verified, completed within cap, peak and headroom bytes 1,561,944,064 / 38,055,936. [Raw visit](../../runs/raw/cpu-study/cpu-de-study-3-seed-2026121202/commands/000111.json)
- 2026121203, penalty_only, completed over cap, peak and headroom bytes 2,084,962,304 / -484,962,304. [Raw visit](../../runs/raw/cpu-study/cpu-de-study-3-seed-2026121203/commands/000106.json)
- 2026121203, hard_verified, completed within cap, peak and headroom bytes 1,562,030,080 / 37,969,920. [Raw visit](../../runs/raw/cpu-study/cpu-de-study-3-seed-2026121203/commands/000107.json)

## Cost and limits

Calibration batch elapsed from its first saved command through its last saved command: 20,912.74 seconds, including intervening work. The sum of command wall times was 16,246.50 seconds. Validation scoring command time was 2,567.11 seconds. The 30-run optimizer study and both final-objective operator ablations are reported separately. A 0% surrogate gap does not measure language-model performance.

[Optimizer experiment](cpu-de-optimizer.md) · [Final data manifest](../manifests/cpu-de-final.json)

Draw 2026121202 recovered draw-blk-25-q4_k after standby invalidated commands 60, 64. The recovery used the same profile, inputs and scoring settings. The invalid commands remain archived.

## CPU GPTQ

The pinned Qwen GPTQ v1 checkpoint used CPU Torch bit unpacking and FP32 aten::linear. It used the same development token IDs, greedy token count, threads, scoring subsets and cap. Request latency starts before in-process tensor construction and has no HTTP/SSE transport. The safetensors loading policy differs from llama-server's explicit no-mmap setting. Vendor calibration samples and exact dense revision were not attested.

The budget classification uses the actual Torch process's lifetime counters. The separate Windows launcher counters are retained as diagnostics.

| Stage | Outcome | Wall seconds |
| --- | --- | --- |
| deployment | complete | 3,532.79 |
| wikitext2 | complete | 189.35 |
| c4 | complete | 190.43 |
| piqa | complete | 1,533.34 |
| hellaswag | complete | 3,885.48 |
| arc_easy | complete | 3,136.01 |

hellaswag reused 120 saved item scores after a supervisor timeout. [Original output](../../runs/raw/cpu-feasibility/quant-backend/validation/hellaswag-2026-12-12T22-23-36.454339+00-00.stdout) · [Verified result](../../runs/raw/cpu-feasibility/quant-backend/validation/hellaswag-2026-12-12T23-23-53.778577+00-00.recovered.stdout)
