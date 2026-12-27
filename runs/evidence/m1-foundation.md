# M1 foundation evidence

Run status **complete**.

## Gates

| Gate | Outcome | Evidence |
| --- | --- | --- |
| Required llama.cpp flags | pass | 3/3 required flags. Depth option --n-depth |
| Zero tensor mismatches | pass | 0 mismatches in 6 packs |
| Uniform Q4_K latency CV < 5% for every phase and prompt | pass | attempt 1 max CV 268.436%, attempt 2 max CV 3.944% |
| Strictly decreasing TRAIN mean KL | pass | q4_k 0.037073, q5_k 0.011023, q6_k 0.004471, q8_0 0.001550 |

## Packing

| Map | File bytes | Tensor payload bytes | Type counts (all tensors) | Mismatches |
| --- | ---: | ---: | --- | ---: |
| q4_k | 1,239,434,272 | 1,233,483,776 | F32 141, Q4_K 196, Q8_0 2 | 0 |
| q5_k | 1,403,208,736 | 1,397,258,240 | F32 141, Q5_K 196, Q8_0 2 | 0 |
| q6_k | 1,577,219,104 | 1,571,268,608 | F32 141, Q6_K 196, Q8_0 2 | 0 |
| q8_0 | 1,894,532,128 | 1,888,581,632 | F32 141, Q8_0 198 | 0 |
| mixed-seed-0 | 1,615,797,280 | 1,609,846,784 | F32 141, Q4_K 35, Q5_K 35, Q6_K 63, Q8_0 65 | 0 |
| mixed-seed-1 | 1,597,368,352 | 1,591,417,856 | F32 141, Q4_K 77, Q5_K 28, Q6_K 21, Q8_0 72 | 0 |

## Latency and peak working set

| Map | Attempt | Prompt | Decode depth | Metric | Mean (ms) | SD (ms) | CV (%) | Upper 95% (ms) | Phase peak (MiB) | Workload peak (MiB) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q4_k | 1 | 128 | 0 | TTFT | 499.895 | 10.162 | 2.03 | 505.786 | 1750.62 | 1750.96 |
| q4_k | 1 | 128 | 128 | TPOT | 50.031 | 0.423 | 0.84 | 50.276 | 1750.96 | 1750.96 |
| q4_k | 1 | 1024 | 0 | TTFT | 3899.483 | 25.289 | 0.65 | 3914.143 | 1849.38 | 1859.19 |
| q4_k | 1 | 1024 | 1024 | TPOT | 365.306 | 980.615 | 268.44 | 933.750 | 1859.19 | 1859.19 |
| q4_k | 2 | 128 | 0 | TTFT | 515.562 | 20.335 | 3.94 | 527.350 | 1750.50 | 1751.03 |
| q4_k | 2 | 128 | 128 | TPOT | 50.119 | 0.399 | 0.80 | 50.351 | 1751.03 | 1751.03 |
| q4_k | 2 | 1024 | 0 | TTFT | 3935.228 | 48.076 | 1.22 | 3963.097 | 1852.44 | 1859.37 |
| q4_k | 2 | 1024 | 1024 | TPOT | 53.318 | 0.262 | 0.49 | 53.469 | 1859.37 | 1859.37 |
| mixed-seed-0 | 1 | 128 | 0 | TTFT | 672.312 | 24.035 | 3.57 | 686.244 | 1532.87 | 1533.30 |
| mixed-seed-0 | 1 | 128 | 128 | TPOT | 59.179 | 0.397 | 0.67 | 59.409 | 1533.30 | 1533.30 |
| mixed-seed-0 | 1 | 1024 | 0 | TTFT | 5032.030 | 113.187 | 2.25 | 5097.642 | 1631.68 | 1641.23 |
| mixed-seed-0 | 1 | 1024 | 1024 | TPOT | 62.373 | 0.442 | 0.71 | 62.629 | 1641.23 | 1641.23 |
| mixed-seed-1 | 1 | 128 | 0 | TTFT | 724.562 | 14.437 | 1.99 | 732.931 | 1631.00 | 1631.64 |
| mixed-seed-1 | 1 | 128 | 128 | TPOT | 58.630 | 0.418 | 0.71 | 58.872 | 1631.64 | 1631.64 |
| mixed-seed-1 | 1 | 1024 | 0 | TTFT | 5638.607 | 51.044 | 0.91 | 5668.197 | 1730.38 | 1737.14 |
| mixed-seed-1 | 1 | 1024 | 1024 | TPOT | 80.439 | 0.416 | 0.52 | 80.680 | 1737.14 | 1737.14 |
| q8_0 | 1 | 128 | 0 | TTFT | 1246.284 | 28.325 | 2.27 | 1262.703 | 1672.43 | 1672.82 |
| q8_0 | 1 | 128 | 128 | TPOT | 86.518 | 1.071 | 1.24 | 87.139 | 1672.82 | 1672.82 |
| q8_0 | 1 | 1024 | 0 | TTFT | 9424.455 | 75.775 | 0.80 | 9468.381 | 1774.07 | 1780.84 |
| q8_0 | 1 | 1024 | 1024 | TPOT | 90.556 | 0.945 | 1.04 | 91.104 | 1780.84 | 1780.84 |

CV and upper bounds use the retained latency samples. The workload peak is the larger of the two phase process peaks. Windows reported that peak through the process handle after exit.

## Reference files

| Split | Context | Chunks | Bytes | SHA256 |
| --- | ---: | ---: | ---: | --- |
| train | 512 | 20 | 1,549,828,980 | `a6891adc9be1c4468e05b84fef104e76af58cf3e69197bda4ddf861d78d78403` |
| test | 512 | 20 | 1,549,828,980 | `9634bd5a1a126e430fe0c9a152cc56cd58564b7aa70c2ad493b9c46faeab7666` |

## TRAIN KL

| Map | Mean KL ± error | PPL(Q) ± error | Same top p ± error (%) |
| --- | ---: | ---: | ---: |
| q4_k | 0.037073 ± 0.000763 | 13.792371 ± 0.549436 | 89.902000 ± 0.422000 |
| q5_k | 0.011023 ± 0.000320 | 13.237423 ± 0.523478 | 94.451000 ± 0.321000 |
| q6_k | 0.004471 ± 0.000088 | 13.116755 ± 0.517363 | 96.392000 ± 0.261000 |
| q8_0 | 0.001550 ± 0.000021 | 13.113531 ± 0.517925 | 97.627000 ± 0.213000 |

## Wall-clock times

| Step | Status | Seconds |
| --- | --- | ---: |
| runtime_help_gate | setup | 0.23 |
| model_download_and_metadata | setup | 15.57 |
| dataset_download_and_materialization | setup | 1.41 |
| Virtual environment (observed file interval) | complete | 19.94 |
| Install and pin dependencies | complete | 180.16 |
| Runtime ZIP transfer and extraction (observed file interval) | complete | 47.01 |
| Model-free tests (PowerShell wall time) | 5 passed | 11.30 |
| Model range transfer, initial attempt (observed interval) | resumed | 596.14 |
| Model range transfer, small requests (observed interval) | resumed | 95.28 |
| WikiText Parquet transfer (observed file interval) | complete | 23.81 |
| Model HTTP range recovery | complete | 192.64 |
| Runtime help and input hashes | complete | 7.03 |
| Pack q4_k | complete | 59.82 |
| Pack q5_k | complete | 51.95 |
| Pack q6_k | complete | 41.57 |
| Pack q8_0 | complete | 32.26 |
| Pack mixed-seed-0 | complete | 40.78 |
| Pack mixed-seed-1 | complete | 39.15 |
| Recheck runtime, input and pack hashes | complete | 17.81 |
| Benchmark q4_k attempt 1 | complete | 344.34 |
| Benchmark q4_k attempt 2 | complete | 144.42 |
| Build train reference | complete | 156.89 |
| Build test reference | complete | 151.63 |
| TRAIN KL q4_k | complete | 51.86 |
| Recheck runtime, input and pack hashes (continuation 2) | complete | 18.06 |
| TRAIN KL q5_k | complete | 38.94 |
| TRAIN KL q6_k | complete | 40.23 |
| TRAIN KL q8_0 | complete | 87.56 |
| Benchmark mixed-seed-0 | complete | 172.89 |
| Benchmark mixed-seed-1 | complete | 195.33 |
| Benchmark q8_0 | complete | 279.73 |
| M1 foundation total | complete | 1976.44 |

## Provenance

| Input | Identifier | SHA256 |
| --- | --- | --- |
| Runtime | `b12900` | `a42bf47b04636cc41a7bde6f3c8da2ce42435d8d8f5403123dc172aaf64316cc` |
| FP16 model | `91cad51170dc346986eccefdc2dd33a9da36ead9` | `fc89e330deb3fd8fa560f1c0f35a1e2b8da96d59e13445559ed190307a6f5649` |
| WikiText TRAIN | `data/wiki.train.raw` | `fc1dd2874bf42e945db9bd38e856ae18010f5c088e7446c706c5ba2f39310ee3` |
| WikiText TEST | `data/wiki.test.raw` | `bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a` |

The packer anchors the whole tensor name and verifies the GGUF readback. [Source for the build's first matching regex search](https://github.com/ggml-org/llama.cpp/blob/441d0459869d534e94919e61c2193b4b7e8ef4a4/src/llama-quant.cpp#L208-L216).

[Run manifest](../manifests/m1-foundation.json) records command lines, per-repetition samples, per-unit bytes, machine and package versions. Raw output paths are relative to the project root.

## Run conditions and verification

Windows reported AC power and the operator confirmed the other apps were closed before timing. Windows logged Modern Standby during the first Q4_K decode process at depth 1024. The largest TPOT sample was 3,156.162 ms per token and was retained. A temporary Windows wakefulness request started during the retry and was released after M1. [Windows execution-state API](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-setthreadexecutionstate).

The Hugging Face CLI transfer was interrupted. Resumed HTTP ranges fetched the same pinned file and the assembled SHA256 matched Hugging Face. A transient Windows reader lock interrupted a manifest replacement after Q4_K TRAIN KL. The saved result was recovered and the run resumed with bounded retries for manifest replacement.

The final checks matched 200 retained and 40 warmup samples across 20 benchmark phases to the raw JSON. All four KL summaries matched the raw output. Both reference hashes and the runtime ZIP hash matched. Six model-free tests passed in 3.02 seconds. M1 spanned 2134.66 seconds from the first runtime recheck to completion, including checkpoint pauses.
