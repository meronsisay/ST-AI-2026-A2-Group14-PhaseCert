# PhaseCert-DE corrective CPU study

The corrective comparison applies the same 1,600,000,000-byte acceptance threshold to all fresh workers. The main sessions observe the operating system's lifetime peak including loading. Rows that exceed the threshold are references. Decode rates use the mean per-request reciprocal TPOT with 63 intervals between 64 token arrivals. Native HTTP timing includes transport. The packed vendor worker records the input preparation and completion of each token in process. The native model uses its original FP16 KV settings. Vendor cache and operator details remain a backend difference. The OpenVINO CPU profiler recorded 392 vectorized compressed calls over prefill and one decode step (brgemm_avx512_f32). Maximum logit RMS difference across the two parity prompts was 0.00816, and all 16 checked greedy token IDs matched. The tied output head uses a floating-point linear path.

Native quality uses the frozen 16/16 perplexity windows and 128 items for each of the three accuracy tasks. PhaseCert-DE and paired activation results report mean ± sample SD over the three calibration draws. Fixed baseline latency and memory SD describe fresh process repetitions. Fixed quality appears once. Native effective bits count quantization metadata within eligible tensor payloads and exclude fixed tensors and container overhead. Vendor effective bits include stored scales, packed zero points and group indices. The all-weight scope adds each serialized .weight tensor once, including the tied embedding where applicable. Container metadata and bias tensors are outside the per-weight calculation.

| Method | WikiText-2 PPL | C4 PPL | PIQA % | HellaSwag % | ARC-Easy % | Working set MB | Commit MB | Headroom MB | Short tok/s | Long tok/s | Bits/eligible weight | Cap outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PhaseCert-DE | 10.6855 ± 0.0154 | 24.6971 ± 0.0478 | 73.96 ± 0.45 | 67.45 ± 0.90 | 73.44 ± 0.78 | 1,562.223 ± 0.270 | 1,620.239 ± 0.287 | 37.777 ± 0.270 | 18.398 ± 0.270 | 16.803 ± 0.546 | 5.286–5.288 | 6/6 within |
| FP16 | 10.4952 | 24.2266 | 74.22 | 67.19 | 73.44 | 3,746.671 ± 0.495 | 3,808.264 ± 0.168 | -2,146.671 ± 0.495 | 10.663 ± 0.019 | 10.146 ± 0.107 | 16.000 | 0/2 within |
| Uniform Q8_0 | 10.4827 | 24.3041 | 75.00 | 68.75 | 73.44 | 2,085.044 ± 0.104 | 2,142.974 ± 0.104 | -485.044 ± 0.104 | 15.265 ± 0.295 | 14.722 ± 0.170 | 8.500 | 0/2 within |
| Uniform Q4_K | 11.0455 | 25.2771 | 75.78 | 67.19 | 68.75 | 1,429.869 ± 0.573 | 1,486.983 ± 0.035 | 170.131 ± 0.573 | 19.615 ± 0.109 | 18.205 ± 0.334 | 4.500 | 2/2 within |
| Uniform Q5_K | 10.5905 | 24.5739 | 75.00 | 68.75 | 73.44 | 1,597.264 ± 0.041 | 1,655.216 ± 0.107 | 2.736 ± 0.041 | 17.134 ± 0.971 | 16.378 ± 0.549 | 5.500 | 2/2 within |
| Activation sensitivity | 10.6665 ± 0.0000 | 24.7530 ± 0.0000 | 75.00 ± 0.00 | 67.97 ± 0.00 | 74.22 ± 0.00 | 1,562.008 ± 0.444 | 1,620.155 ± 0.031 | 37.992 ± 0.444 | 18.016 ± 0.520 | 16.864 ± 0.430 | 5.286 | 6/6 within |
| Vendor GPTQ Int4, packed CPU | 11.6243 | 25.9743 | 75.78 | 67.97 | 75.00 | 6,968.148 | 8,777.552 | -5,368.148 | 4.625 | 4.043 | 4.169 | 0/1 within |

## Encoded precision

| Method | Bits per eligible weight | Bits per weight across all .weight tensors | Serialized file bytes | Container |
| --- | --- | --- | --- | --- |
| PhaseCert-DE | 5.28571–5.28795 | 6.13128–6.13293 | 1,368,114,208–1,368,479,776 | GGUF |
| FP16 | 16.00000 | 16.00079 | 3,560,416,288 | GGUF |
| Uniform Q8_0 | 8.50000 | 8.50116 | 1,894,532,128 | GGUF |
| Uniform Q4_K | 4.50000 | 5.55198 | 1,239,434,272 | GGUF |
| Uniform Q5_K | 5.50000 | 6.28927 | 1,403,208,736 | GGUF |
| Activation sensitivity | 5.28571 | 6.13128 | 1,368,114,208 | GGUF |
| Vendor GPTQ Int4, packed CPU | 4.16868 | 5.95804 | 1,149,862,960 | vendor safetensors |

## Backend and live-ceiling evidence

The local Torch 2.6 ATen path passed parity with 392 packed calls. Its parity run took 725.15 s. The pinned PyTorch x86 SIMD specialization excludes the Windows MSVC path. This result establishes packed compatibility on this machine. [Pinned PyTorch kernel](https://raw.githubusercontent.com/pytorch/pytorch/v2.6.0/aten/src/ATen/native/cpu/int4mm_kernel.cpp)

- parity: complete, 196.53 s. [Worker output](../../runs/raw/cpu-gptq-packed-ov/parity-2026-12-13T09-22-54.148834+00-00.stdout) · [Worker counters](../../runs/raw/cpu-gptq-packed-ov/parity-2026-12-13T09-22-54.148834+00-00.stderr) · [Post-exit process receipt](../../runs/raw/cpu-gptq-packed-ov/parity-2026-12-13T09-22-54.148834+00-00.process.json)
- deployment: complete, 270.43 s. [Worker output](../../runs/raw/cpu-gptq-packed-ov/deployment-2026-12-13T09-26-10.744191+00-00.stdout) · [Worker counters](../../runs/raw/cpu-gptq-packed-ov/deployment-2026-12-13T09-26-10.744191+00-00.stderr) · [Post-exit process receipt](../../runs/raw/cpu-gptq-packed-ov/deployment-2026-12-13T09-26-10.744191+00-00.process.json)
- wikitext2: complete, 201.46 s. [Worker output](../../runs/raw/cpu-gptq-packed-ov/wikitext2-2026-12-13T09-30-41.280149+00-00.stdout) · [Worker counters](../../runs/raw/cpu-gptq-packed-ov/wikitext2-2026-12-13T09-30-41.280149+00-00.stderr) · [Post-exit process receipt](../../runs/raw/cpu-gptq-packed-ov/wikitext2-2026-12-13T09-30-41.280149+00-00.process.json)
- c4: complete, 196.47 s. [Worker output](../../runs/raw/cpu-gptq-packed-ov/c4-2026-12-13T09-34-02.832058+00-00.stdout) · [Worker counters](../../runs/raw/cpu-gptq-packed-ov/c4-2026-12-13T09-34-02.832058+00-00.stderr) · [Post-exit process receipt](../../runs/raw/cpu-gptq-packed-ov/c4-2026-12-13T09-34-02.832058+00-00.process.json)
- piqa: complete, 271.72 s. [Worker output](../../runs/raw/cpu-gptq-packed-ov/piqa-2026-12-13T09-37-19.385896+00-00.stdout) · [Worker counters](../../runs/raw/cpu-gptq-packed-ov/piqa-2026-12-13T09-37-19.385896+00-00.stderr) · [Post-exit process receipt](../../runs/raw/cpu-gptq-packed-ov/piqa-2026-12-13T09-37-19.385896+00-00.process.json)
- hellaswag: complete, 869.62 s. [Worker output](../../runs/raw/cpu-gptq-packed-ov/hellaswag-2026-12-13T09-41-51.185620+00-00.stdout) · [Worker counters](../../runs/raw/cpu-gptq-packed-ov/hellaswag-2026-12-13T09-41-51.185620+00-00.stderr) · [Post-exit process receipt](../../runs/raw/cpu-gptq-packed-ov/hellaswag-2026-12-13T09-41-51.185620+00-00.process.json)
- arc_easy: complete, 407.60 s. [Worker output](../../runs/raw/cpu-gptq-packed-ov/arc_easy-2026-12-13T09-56-20.906193+00-00.stdout) · [Worker counters](../../runs/raw/cpu-gptq-packed-ov/arc_easy-2026-12-13T09-56-20.906193+00-00.stderr) · [Post-exit process receipt](../../runs/raw/cpu-gptq-packed-ov/arc_easy-2026-12-13T09-56-20.906193+00-00.process.json)

- Rejected parity attempt. Exit code 3221225477. 141.94 s. [Worker output](../../runs/raw/cpu-gptq-packed-ov/parity-2026-12-13T09-17-34.922925+00-00.stdout) and [stderr](../../runs/raw/cpu-gptq-packed-ov/parity-2026-12-13T09-17-34.922925+00-00.stderr).

A suspended-child Windows probe installed QUOTA_LIMITS_HARDWS_MAX_ENABLE before resuming. With 402,653,184 bytes touched, the uncapped worker peaked at 498,835,456 and the 256 MiB capped worker at 268,439,552 working-set bytes. Windows also accepted exactly 1,600,000,000 bytes. Peak commit remained a separate counter. The hardware probe measures pageable process working set and the cap changes paging behavior. The bounded probe did not establish reliable enforcement. Failed checks: bounded_resident_peak_within_small_ceiling. [Probe receipt](../manifests/cpu-resident-ceiling.json) [Windows API](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-setprocessworkingsetsizeex)

A separate live-capped Q8_0 workload visit returned completed over cap, with peak working set 1,600,270,336 bytes and process commit 2,142,867,456 bytes. The common comparison retains its measured acceptance gate and does not pool the capped run. [Separate visit evidence](../manifests/cpu-resident-ceiling-native.json)

## Recorded computation

The native corrective session took 3,210.14 s from its initial manifest to the final checkpoint. The subprocess totals below include warm-ups and failed attempts. Cache verification, solver setup and report replay are outside those command totals.

| Native executable | Summed command seconds |
| --- | --- |
| llama-quantize.exe | 163.40 |
| llama-perplexity.exe | 0.08 |
| llama-bench.exe | 0.15 |
| llama-server.exe | 2,182.70 |

## Matched footprints

DE minus activation. The frozen descriptive matching margin is 5,000,000 bytes and both fresh visits per method must pass.

| Draw | Historical RSS delta B | Fresh mean RSS delta B | Identical file bytes | Close footprint |
| --- | --- | --- | --- | --- |
| 2026121201 | 585728 | 892928.0 | False | True |
| 2026121202 | -81920 | 188416.0 | True | True |
| 2026121203 | 69632 | -438272.0 | True | True |

## Individual fresh visits

| Draw | Method | Fresh visit | Working set MB | Commit MB | Headroom MB | Short TTFT ms | Short TPOT ms | Short tok/s | Long TTFT ms | Long TPOT ms | Long tok/s | Cap decision | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026121201 | PhaseCert-DE | match-2026121201-1-phasecert_de | 1,562.202112 | 1,620.627456 | 37.797888 | 421.833 | 54.164 | 18.463 | 3,092.231 | 58.203 | 17.182 | completed within cap | [raw receipt](../../runs/raw/cpu-de-corrective/commands/000024.json) |
| 2026121201 | PhaseCert-DE | match-2026121201-4-phasecert_de | 1,562.595328 | 1,620.512768 | 37.404672 | 434.023 | 56.452 | 17.766 | 3,218.607 | 66.768 | 15.167 | completed within cap | [raw receipt](../../runs/raw/cpu-de-corrective/commands/000027.json) |
| 2026121201 | Activation sensitivity | match-2026121201-2-activation | 1,561.481216 | 1,620.111360 | 38.518784 | 416.920 | 54.204 | 18.449 | 3,067.385 | 58.058 | 17.224 | completed within cap | [raw receipt](../../runs/raw/cpu-de-corrective/commands/000025.json) |
| 2026121201 | Activation sensitivity | match-2026121201-3-activation | 1,561.530368 | 1,620.135936 | 38.469632 | 436.737 | 59.554 | 16.952 | 3,224.013 | 61.229 | 16.344 | completed within cap | [raw receipt](../../runs/raw/cpu-de-corrective/commands/000026.json) |
| 2026121202 | Activation sensitivity | match-2026121202-1-activation | 1,562.300416 | 1,620.271104 | 37.699584 | 436.750 | 60.345 | 16.820 | 3,391.051 | 64.829 | 15.621 | completed within cap | [raw receipt](../../runs/raw/cpu-de-corrective/commands/000028.json) |
| 2026121202 | Activation sensitivity | match-2026121202-4-activation | 1,562.038272 | 1,620.099072 | 37.961728 | 428.543 | 53.650 | 18.640 | 3,089.930 | 57.687 | 17.337 | completed within cap | [raw receipt](../../runs/raw/cpu-de-corrective/commands/000031.json) |
| 2026121202 | PhaseCert-DE | match-2026121202-2-phasecert_de | 1,562.558464 | 1,620.152320 | 37.441536 | 428.863 | 54.966 | 18.194 | 3,060.385 | 59.233 | 16.884 | completed within cap | [raw receipt](../../runs/raw/cpu-de-corrective/commands/000029.json) |
| 2026121202 | PhaseCert-DE | match-2026121202-3-phasecert_de | 1,562.157056 | 1,620.021248 | 37.842944 | 443.617 | 53.598 | 18.658 | 3,032.286 | 57.815 | 17.297 | completed within cap | [raw receipt](../../runs/raw/cpu-de-corrective/commands/000030.json) |
| 2026121203 | PhaseCert-DE | match-2026121203-1-phasecert_de | 1,561.436160 | 1,620.025344 | 38.563840 | 479.791 | 53.892 | 18.556 | 3,108.896 | 58.963 | 16.969 | completed within cap | [raw receipt](../../runs/raw/cpu-de-corrective/commands/000032.json) |
| 2026121203 | PhaseCert-DE | match-2026121203-4-phasecert_de | 1,562.386432 | 1,620.094976 | 37.613568 | 437.308 | 53.336 | 18.749 | 3,122.088 | 57.736 | 17.321 | completed within cap | [raw receipt](../../runs/raw/cpu-de-corrective/commands/000035.json) |
| 2026121203 | Activation sensitivity | match-2026121203-2-activation | 1,562.275840 | 1,620.234240 | 37.724160 | 449.231 | 53.649 | 18.640 | 3,068.644 | 57.800 | 17.301 | completed within cap | [raw receipt](../../runs/raw/cpu-de-corrective/commands/000033.json) |
| 2026121203 | Activation sensitivity | match-2026121203-3-activation | 1,562.423296 | 1,620.078592 | 37.576704 | 432.917 | 53.787 | 18.593 | 3,062.481 | 57.624 | 17.354 | completed within cap | [raw receipt](../../runs/raw/cpu-de-corrective/commands/000034.json) |
| fixed | FP16 | fixed-1-fp16 | 3,747.020800 | 3,808.145408 | -2,147.020800 | 1,459.119 | 93.904 | 10.650 | 12,354.297 | 97.918 | 10.222 | completed over cap | [raw receipt](../../runs/raw/cpu-de-corrective/commands/000036.json) |
| fixed | FP16 | fixed-8-fp16 | 3,746.320384 | 3,808.382976 | -2,146.320384 | 1,446.618 | 93.691 | 10.676 | 12,394.860 | 99.363 | 10.071 | completed over cap | [raw receipt](../../runs/raw/cpu-de-corrective/commands/000043.json) |
| fixed | Uniform Q8_0 | fixed-2-q8_0 | 2,085.117952 | 2,143.047680 | -485.117952 | 998.130 | 66.493 | 15.057 | 7,529.909 | 68.511 | 14.602 | completed over cap | [raw receipt](../../runs/raw/cpu-de-corrective/commands/000037.json) |
| fixed | Uniform Q8_0 | fixed-7-q8_0 | 2,084.970496 | 2,142.900224 | -484.970496 | 988.486 | 64.663 | 15.474 | 7,331.964 | 67.381 | 14.843 | completed over cap | [raw receipt](../../runs/raw/cpu-de-corrective/commands/000042.json) |
| fixed | Uniform Q4_K | fixed-3-q4_k | 1,429.463040 | 1,486.958592 | 170.536960 | 489.724 | 50.783 | 19.692 | 3,980.257 | 55.683 | 17.968 | completed within cap | [raw receipt](../../runs/raw/cpu-de-corrective/commands/000038.json) |
| fixed | Uniform Q4_K | fixed-6-q4_k | 1,430.274048 | 1,487.007744 | 169.725952 | 492.355 | 51.192 | 19.538 | 3,916.538 | 54.228 | 18.441 | completed within cap | [raw receipt](../../runs/raw/cpu-de-corrective/commands/000041.json) |
| fixed | Uniform Q5_K | fixed-4-q5_k | 1,597.235200 | 1,655.291904 | 2.764800 | 389.539 | 61.361 | 16.448 | 3,054.863 | 62.570 | 15.990 | completed within cap | [raw receipt](../../runs/raw/cpu-de-corrective/commands/000039.json) |
| fixed | Uniform Q5_K | fixed-5-q5_k | 1,597.292544 | 1,655.140352 | 2.707456 | 385.217 | 56.136 | 17.820 | 2,873.103 | 59.657 | 16.767 | completed within cap | [raw receipt](../../runs/raw/cpu-de-corrective/commands/000040.json) |
| fixed | Vendor GPTQ Int4, packed CPU | 1 | 6,968.147968 | 8,777.551872 | -5,368.147968 | 2,052.150 | 216.256 | 4.625 | 13,636.340 | 247.421 | 4.043 | completed over cap | [raw receipt](../../runs/raw/cpu-gptq-packed-ov/deployment-2026-12-13T09-26-10.744191+00-00.stdout) |

## Competitive memory-certificate ablation

Starts, seeds, profiles, format space, mutation and crossover are shared. Each arm scores 9,696 candidates over three allocation attempts per draw. The soft arm selects using predicted RAM and never screens a candidate during selection. The hard arm uses encoded-byte repair and measures proposals in descending file-limit order before selection. The adaptive mutation function and constants are shared. In the unconstrained penalty arm the encoded-repair violation indicator remains zero, so its scale stays at 0.85. The comparison estimates the effect of the entire enforcement policy and does not isolate the measured gate alone. Final deployments are separate, in ABBA or BAAB order.

| Arm | Peak MB | Headroom MB | Over cap / completed | OOM / classifiable | Successful / draws | Verifier rejections | No output | Total s: search / build / screen / final |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| penalty_only | 1,599.759 ± 0.594 | 0.241 ± 0.594 | 2/3 (67%, 95% CI 9%–99%) | 0/3 (0%, 95% CI 0%–71%) | 1/3 (33%, 95% CI 1%–91%) | 0 | 0 | 0.75 / 137.33 / 0.00 / 334.51 |
| hard_verified | 1,587.875 ± 17.126 | 12.125 ± 17.126 | 0/3 (0%, 95% CI 0%–71%) | 0/3 (0%, 95% CI 0%–71%) | 3/3 (100%, 95% CI 29%–100%) | 0 | 0 | 0.80 / 136.01 / 166.27 / 326.55 |

The proxy adds the median fixed-prefix uniform-control residual of 190,827,488 bytes to encoded size. The selected penalty is λ = 0.64; the table preserves every predeclared development-grid outcome. The hard file boundaries start from the same proxy target and then tighten by 32 MiB per attempt.

| λ | Development winning map | Predicted peak working set B |
| --- | --- | --- |
| 0.01 | 26d7f57accbb | 2,006,031,360 |
| 0.02 | 44b1073bf922 | 1,897,823,232 |
| 0.04 | 351422c514e5 | 1,798,754,304 |
| 0.08 | a85af795b8d0 | 1,661,300,736 |
| 0.16 | f769347fb20e | 1,608,293,376 |
| 0.32 | 170b67f7812f | 1,602,078,720 |
| 0.64 | b0bf70ee3a69 | 1,596,595,200 |
| 1.28 | 88735d37346e | 1,590,380,544 |

| Draw | Arm | Final RSS MB by visit | Final commit MB by visit | Headroom MB by visit | Both within cap |
| --- | --- | --- | --- | --- | --- |
| 2026121201 | penalty_only | 1,599.070208 / 1,599.180800 | 1,656.811520 / 1,656.971264 | 0.929792 / 0.819200 | True |
| 2026121201 | hard_verified | 1,597.779968 / 1,597.820928 | 1,655.746560 / 1,655.685120 | 2.220032 / 2.179072 | True |
| 2026121202 | penalty_only | 1,600.212992 / 1,600.393216 | 1,658.216448 / 1,658.310656 | -0.212992 / -0.393216 | False |
| 2026121202 | hard_verified | 1,568.112640 / 1,568.088064 | 1,626.075136 / 1,625.829376 | 31.887360 / 31.911936 | True |
| 2026121203 | penalty_only | 1,599.492096 / 1,600.204800 | 1,657.737216 / 1,657.827328 | 0.507904 / -0.204800 | False |
| 2026121203 | hard_verified | 1,597.698048 / 1,597.751296 | 1,655.668736 / 1,655.664640 | 2.301952 / 2.248704 | True |

- 2026121201, penalty_only. Map 20ddd1192e3f, 1,405,036,576 packed bytes. Final visits [completed within cap](../../runs/raw/cpu-de-corrective/commands/000006.json), [completed within cap](../../runs/raw/cpu-de-corrective/commands/000009.json). Screening none.
- 2026121201, hard_verified. Map f971f197df45, 1,403,574,304 packed bytes. Final visits [completed within cap](../../runs/raw/cpu-de-corrective/commands/000007.json), [completed within cap](../../runs/raw/cpu-de-corrective/commands/000008.json). Screening [completed within cap](../../runs/raw/cpu-de-corrective/commands/000005.json).
- 2026121202, penalty_only. Map 0191d3fb11fe, 1,406,133,280 packed bytes. Final visits [completed over cap](../../runs/raw/cpu-de-corrective/commands/000014.json), [completed over cap](../../runs/raw/cpu-de-corrective/commands/000015.json). Screening none.
- 2026121202, hard_verified. Map 1d5d8bca6e80, 1,373,963,296 packed bytes. Final visits [completed within cap](../../runs/raw/cpu-de-corrective/commands/000013.json), [completed within cap](../../runs/raw/cpu-de-corrective/commands/000016.json). Screening [completed within cap](../../runs/raw/cpu-de-corrective/commands/000012.json).
- 2026121203, penalty_only. Map 1d94332b8a4a, 1,405,767,712 packed bytes. Final visits [completed within cap](../../runs/raw/cpu-de-corrective/commands/000020.json), [completed over cap](../../runs/raw/cpu-de-corrective/commands/000023.json). Screening none.
- 2026121203, hard_verified. Map f919ddcd3ea0, 1,403,574,304 packed bytes. Final visits [completed within cap](../../runs/raw/cpu-de-corrective/commands/000021.json), [completed within cap](../../runs/raw/cpu-de-corrective/commands/000022.json). Screening [completed within cap](../../runs/raw/cpu-de-corrective/commands/000019.json).

The over-cap denominator counts draws with a completed visit, the OOM denominator counts draws with classifiable outcomes on both scheduled visits for that arm, and success requires both visits within cap. Means use completed visits. Confidence intervals on rates are exact binomial intervals over draws. The build column covers recorded candidate materialization, including its cache checks. The quantizer subprocess total is recorded separately. Screening durations cover model requests only. The original two-candidate selection-policy ablation is archived separately.

## Paired statistical analysis

The technical visits are averaged within a draw. Differences are DE minus activation, or hard minus penalty for headroom. Exact equalities are ties and are omitted in the two-sided signed-rank test. Holm is applied separately to the five quality tests and the seven deployment tests. The headroom test is separate. Small-sample t intervals assume approximately normal paired differences and are descriptive at three draws.

| Family | Endpoint | Pairs | Win/Tie/Loss | Paired difference ± SD | 95% t interval | Exact p | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| quality | wikitext2 | 3 | 0/0/3 | 0.01895 ± 0.01538 | -0.01925 to 0.05714 | 0.2500 | 1.0000 |
| quality | c4 | 3 | 3/0/0 | -0.05590 ± 0.04778 | -0.17458 to 0.06279 | 0.2500 | 1.0000 |
| quality | piqa (pp) | 3 | 0/0/3 | -1.04167 ± 0.45105 | -2.16215 to 0.07882 | 0.2500 | 1.0000 |
| quality | hellaswag (pp) | 3 | 0/2/1 | -0.52083 ± 0.90211 | -2.76180 to 1.72013 | 1.0000 | 1.0000 |
| quality | arc_easy (pp) | 3 | 0/1/2 | -0.78125 ± 0.78125 | -2.72198 to 1.15948 | 0.5000 | 1.0000 |
| deployment | peak_working_set_bytes (MB) | 3 | 1/0/2 | 0.21436 ± 0.66598 | -1.44003 to 1.86874 | 0.7500 | 1.0000 |
| deployment | short_ttft_ms | 3 | 0/0/3 | 7.38947 ± 8.82334 | -14.52891 to 29.30785 | 0.2500 | 1.0000 |
| deployment | short_tpot_ms | 3 | 3/0/0 | -1.46340 ± 1.30879 | -4.71460 to 1.78781 | 0.2500 | 1.0000 |
| deployment | short_decode_tokens_per_second | 3 | 3/0/0 | 0.38208 ± 0.33099 | -0.44014 to 1.20430 | 0.2500 | 1.0000 |
| deployment | long_ttft_ms | 3 | 1/0/2 | -44.83517 ± 130.86787 | -369.92899 to 280.25865 | 1.0000 | 1.0000 |
| deployment | long_tpot_ms | 3 | 1/0/2 | 0.24821 ± 2.80788 | -6.72694 to 7.22337 | 0.7500 | 1.0000 |
| deployment | long_decode_tokens_per_second | 3 | 1/0/2 | -0.06038 ± 0.61999 | -1.60052 to 1.47975 | 1.0000 | 1.0000 |
| competitive memory | headroom_bytes (MB) | 3 | 3/0/0 | 11.88386 ± 17.60121 | -31.83996 to 55.60768 | 0.2500 | 0.2500 |

Exact paired McNemar for actual OOM used 3 draws, with 0 penalty-only and 0 hard-only OOM outcomes (p = 1.0000).

## Post-hoc optimizer analysis

All 120 seed trajectories are included. The first-hit generation identifies a batch, and misses rank after the last batch. Gap area is the average trapezoidal gap over the recorded evaluation grid. The six post-hoc endpoints crossed with three comparators share one Holm family. The archived final-fitness comparison is kept separate. All statements are conditional on the single fixed profile.

| Arm | Exact hits | Median first hit generation (successes) | Gap area | Pre-repair over cap % | Mean moves | Mean repair options | Mean seconds | Mean final gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| phasecert_de | 30 | 9.0 | 52,611.06 | 11.458 | 1,250.93 | 35,815.27 | 0.1255 | 0.00 |
| random_search | 29 | 11 | 62,656.74 | 99.985 | 64,787.13 | 2,158,840.03 | 1.4129 | 314.47 |
| fixed_mutation | 30 | 16.0 | 107,508.28 | 15.745 | 1,578.47 | 43,669.17 | 0.1281 | 0.00 |
| plain_repair | 30 | 9.0 | 52,145.72 | 11.473 | 1,251.53 | 35,829.37 | 0.1171 | 0.00 |

| Comparison / endpoint | Seed pairs | Win/Tie/Loss | DE minus comparator (mean and SD) | Exact p | Holm p |
| --- | --- | --- | --- | --- | --- |
| random_search/hit_batch | 30 | 17/2/11 | -9.733333 ± 22.912026 | 0.063534178 | 0.508273423 |
| random_search/gap_area | 30 | 16/1/13 | -10,045.680333 ± 44,875.167239 | 0.369238246 | 1.000000000 |
| random_search/over_cap | 30 | 30/0/0 | -2,861.166667 ± 53.167973 | 0.000000002 | 0.000000034 |
| random_search/repair_moves | 30 | 30/0/0 | -63,536.200000 ± 307.212203 | 0.000000002 | 0.000000034 |
| random_search/repair_options | 30 | 30/0/0 | -2,123,024.766667 ± 12,524.046013 | 0.000000002 | 0.000000034 |
| random_search/seconds | 30 | 30/0/0 | -1.287360 ± 0.123821 | 0.000000002 | 0.000000034 |
| fixed_mutation/hit_batch | 30 | 24/2/4 | -5.600000 ± 4.945217 | 0.000002302 | 0.000025325 |
| fixed_mutation/gap_area | 30 | 25/1/4 | -54,897.227000 ± 59,505.912688 | 0.000004698 | 0.000046976 |
| fixed_mutation/over_cap | 30 | 30/0/0 | -138.533333 ± 64.213938 | 0.000000002 | 0.000000034 |
| fixed_mutation/repair_moves | 30 | 30/0/0 | -327.533333 ± 132.544783 | 0.000000002 | 0.000000034 |
| fixed_mutation/repair_options | 30 | 30/0/0 | -7,853.900000 ± 3,160.721702 | 0.000000002 | 0.000000034 |
| fixed_mutation/seconds | 30 | 18/0/12 | -0.002585 ± 0.021298 | 0.308520770 | 1.000000000 |
| plain_repair/hit_batch | 30 | 0/29/1 | 0.100000 ± 0.547723 | 1.000000000 | 1.000000000 |
| plain_repair/gap_area | 30 | 0/29/1 | 465.334333 ± 2,548.741111 | 1.000000000 | 1.000000000 |
| plain_repair/over_cap | 30 | 1/29/0 | -0.466667 ± 2.556039 | 1.000000000 | 1.000000000 |
| plain_repair/repair_moves | 30 | 1/28/1 | -0.600000 ± 3.479992 | 1.000000000 | 1.000000000 |
| plain_repair/repair_options | 30 | 1/28/1 | -14.100000 ± 81.878948 | 1.000000000 | 1.000000000 |
| plain_repair/seconds | 30 | 6/0/24 | 0.008414 ± 0.018389 | 0.008705463 | 0.078349169 |

## Prospective study planning

The exploratory paired log-PPL estimate was -0.000244 ± 0.001559. The 1% planning effect is a practical target. The pilot offers little precision for the across-draw SD and does not supply evidence that this effect will occur.

Primary endpoint is equal-weight mean log PPL across the two frozen corpora, comparing PhaseCert-DE with fixed-count activation sensitivity under the measured cap and 5 MB paired footprint margin. This values intrinsic predictive fidelity across domains without selecting the favorable corpus. The planning effect is a 1% lower geometric-mean PPL. The exact two-sided signed-rank rejection region is simulated under normal paired log-PPL differences, with power for a favorable rejection.

| Usable pairs | Assumed SD of paired log PPL | Estimated power | Monte Carlo 95% half-width |
| --- | --- | --- | --- |
| 16 | 0.01 | 0.950 | 0.0030 |
| 16 | 0.015 | 0.677 | 0.0065 |
| 16 | 0.02 | 0.440 | 0.0069 |
| 20 | 0.01 | 0.986 | 0.0016 |
| 20 | 0.015 | 0.788 | 0.0057 |
| 20 | 0.02 | 0.543 | 0.0069 |
| 24 | 0.01 | 0.996 | 0.0009 |
| 24 | 0.015 | 0.867 | 0.0047 |
| 24 | 0.02 | 0.634 | 0.0067 |
| 28 | 0.01 | 0.999 | 0.0005 |
| 28 | 0.015 | 0.915 | 0.0039 |
| 28 | 0.02 | 0.700 | 0.0064 |
| 32 | 0.01 | 1.000 | 0.0001 |
| 32 | 0.015 | 0.948 | 0.0031 |
| 32 | 0.02 | 0.763 | 0.0059 |

Proposed fixed schedule is 28 fresh TRAIN seeds 2027011401–2027011428. The experiment runs all 28. Disjoint rows and token windows must be frozen before profile generation, including separation from the current draws and validation windows. A replacement schedule, if needed for duplicate windows, must be frozen before inspecting quality. Predeclare the primary test at two-sided alpha 0.05. Drop zero signed ranks, report unmatched cases and failures separately, and use a single Holm family for the two individual PPL endpoints, the three zero-shot accuracies, short and long TTFT, TPOT and decode rates, and peak working set. The 1% planning effect and raw interval must accompany any significance claim. At SD 0.015, 24 usable pairs give about 87% power. At SD 0.020, even 28 usable pairs give only about 70%. Use the footprint margin as an inclusion rule fixed in advance and report all excluded draws and success rates. No outcome-based top-up. The inference conditions on the frozen validation corpora and the held workload.

Each proposed draw needs its own FP16 TRAIN reference, 84 KL profiles, activation scores, two verified artifacts, two interleaved visits per arm, and the same five frozen validation tasks. Budget 64–79 h at 2.3–2.8 h per draw with shared profile packing. With two distinct packed artifacts and a 1.55 GB reference per draw, retaining everything would occupy up to about 120 GB plus scratch. A one-profile spool, batched reference retention, and archived deterministic receipts can reduce scratch demand if independently approved. No additional draws are part of the corrective pass.

[Native protocol](../manifests/cpu-de-corrective-plan.json) · [Native visits and candidate receipts](../manifests/cpu-de-corrective.json) · [Versioned results](../manifests/cpu-de-corrective-results.json)
