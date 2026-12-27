# Plan: test a predictor of peak memory

Written on 26 December 2026, before the first new visit. MB means 1,000,000 bytes. Peak means the Windows peak working set, or `VmHWM` on Linux. Overhead means peak minus file size. All measurements stop at 18:00 local time (UTC+3), and nothing starts after 17:49.

## The frozen formula

> peak = file + KV cache + compute buffer + output buffer + extra samplers + **82.71 MB** + **0.454 MB × threads** (the last term only if the file has a matrix that takes the tiled path)

The tool is `tools/peak_predictor.py`, with its two constants in `tools/peak_predictor.json`. It reads only the file header.

| Term | How it is calculated |
|---|---|
| KV cache | layers × total context × key-value width × 2 (keys and values) × 2 bytes |
| Compute buffer | 512 × 4 × (3 × feed-forward width + 5 × embedding width) bytes, **without the attention mask** |
| Output buffer | slots × vocabulary × 4 bytes |
| Extra samplers | (slots − 1) × vocabulary × 12 bytes. Not fitted: `sampling.cpp` keeps one table for each active slot |
| Tiled path | From `tiled.cpp` and `repack.cpp`: a two-dimensional weight in a K-quant or IQ format that is multiplied, except Q4_K with a row count divisible by 8, which is repacked. A shared embedding counts as multiplied |

- **Buffer check.** Log-only starts of the Q4_K file of each model gave the logged buffer sizes for 11 settings. No peak was read. The formula, with the mask added, differs from the logs by at most 0.02 MiB, including for Llama. The compute formula itself was worked out from the two Qwen models.
- **The attention mask is left out** because the log reserves it for the whole context, but pages are used only as the context fills. The base covers the part our requests use. If the context is filled, the peak can be higher by up to 1 KB per token of slot context. The tool prints this.
- **The fit** used 43 file-and-setting combinations (108 visits) from `runs/reframe_2026_12/` and `runs/final_2026_12/`, Windows only. Nothing will be refitted.

| Version tried | Constants | Cross-validated mean error (MB) | Worst setting (MB) |
|---|---|---|---|
| A: whole compute buffer, as first suggested | 2 | 1.14 | 2.76 |
| **B: without the unused mask (frozen)** | 2 | 0.25 | 0.37 |
| C: B plus a cost per thread for every format | 3 | 0.22 | 0.33 |
| D: B with the workspace fixed at the reserved 0.524 MB | 1 | 0.40 | 0.64 |
| E: B without a workspace term | 1 | 2.04 | 3.55 |

Each combination of model, context and threads was left out in turn. C is slightly better, but by less than the usual difference between repeated visits, so the simpler B was chosen.

**Weak points known in advance.** The existing data has only one visit group at another context and none with several slots. Both Qwen models have the same vocabulary, so the base may not fit a model with another one, such as Llama.

## Part A. New setups on Windows

20 setups, two visits each (40), in `predictions.csv`. Round 1 takes every second setup and then the rest. Round 2 runs in reverse. All setups fit in RAM, so none was replaced. The mixed file is our saved 1,600 MB file of draw 2026121603 (5 Q4_K and 23 Q5_K blocks).

- With several slots, every slot sends the same request at the same time.
- **Predictors compared:** file size; file + 190.8 MB; our formula without the workspace term; `gguf-parser-go` v0.32.0; `llama-fit-params`; our full formula. Every value is in `predictions.csv`.
- **Choices that favour the other predictors:** the version without the workspace term has its base refitted (84.70 MB). The version with the term simply removed is also shown. For `gguf-parser-go`, the lower of its two RAM figures (UMA) is the main one, because it was closer on a known file. For `llama-fit-params`, the full table is used, because its printed line leaves out repacked weights. The other figure of each is also shown.
- **Errors** are predicted minus measured, for every valid visit. Mean absolute error, largest absolute error and largest underestimate are given for all setups, and separately for setups with and without the workspace.
- **Target for the full formula: mean absolute error at most 2 MB, and no error above 5 MB.**

## Part B. Linux

Same Linux build, files and requests as on 26 December. Five visits per file, 35 in total.

| Group | Threads | Processors | Files | If too few processors was the cause | If not |
|---|---|---|---|---|---|
| B1 | 4 | 4 | Q4_K, Q5_K | gap about 1.7 MB | about 0.5 MB |
| B2 | 8 | 4 | Q5_K with `GGML_CPU_TILED_MM=0` | see below | |
| B3 | 8 | 4 | Q4_K, Q5_K with `MALLOC_MMAP_THRESHOLD_=131072` | see below | |
| B4 | 8 | 8 | Q4_K, Q5_K | gap about 3.6 MB | about 1.0 MB |

- **B1 and B4:** a gap supports the explanation it is closer to, if it is within 0.6 MB (B1) or 0.8 MB (B4) of it. Otherwise the result is unclear.
- **B2:** without a visit group of its own for Q4_K, the comparison uses the earlier Linux means (Q4_K 184.71, Q5_K 185.70 MB). If the tiled code causes the remaining gap, the overhead should be about 184.7. If not, about 185.7. The earlier Q4_K visits ranged over 1.7 MB, so this test is weak.
- **B3 is an addition to the request.** A guess from the source: on Linux, memory freed during loading may stay with the process, and the workspace may reuse it, so it adds little to the peak. This setting makes glibc return large freed blocks at once. If the guess is right, the gap should rise to about 3.6 MB. If not, it should stay near 1.0 MB. The other explanations are not tested.
- In the earlier Linux visits the peak equalled the memory still in use at the end, so the peak was not a short spike during loading.
- For B4, one line of `.wslconfig` changes from 4 to 8 processors. The original file is put back afterwards and checked.

## Part C. Llama-3.2-1B-Instruct

Five files built with Q8_0 embedding (it is shared with the output): Q4_K, Q5_K, Q6_K, Q8_0, and 15 Q4_K blocks with one Q5_K. Two visits each at 8 threads, and Q5_K also at 4 and 16 threads: 14 visits. The first Q4_K visit runs first.

- **No calibration:** the frozen formula. The values are in `predictions.csv`.
- **One calibration visit:** the base becomes 82.71 plus the measured minus predicted peak of the first Q4_K visit. Every other prediction moves by the same amount. That visit is left out of the calibrated errors.
- The requests use the same texts and lengths, tokenised by the Llama model.

## Part D. Other Windows computers

The kit is in `models/memory-test-kit/`. It is built from `tools/kit/`, and its hashes are in `kit_sha256.txt`. Five setups, three visits each (15). It runs on this laptop first. There, each mean overhead must be within 1.5 MB of the known value: Q4_K 190.60 (4 threads) and 190.70 (8), Q5_K 192.24 (4) and 193.97 (8), and 190.68 with the tiled path off.

**Predictions for other computers.** In the source, the tiled path is built into every processor library with AVX. Q4_K is repacked only with AVX2.

| Processor | Q5_K minus Q4_K, 4 threads | 8 threads | Q5_K with the path off, minus Q4_K |
|---|---|---|---|
| AVX2 or newer (Intel Core from about 2013, AMD Ryzen) | 1.8 MB | 3.6 MB | 0 MB |
| AVX without AVX2 (Intel Core 2011 to 2012, AMD FX) | 0, because Q4_K also uses the workspace | 0 | −3.6 MB |
| No AVX (some older or low-cost Pentium, Celeron and Atom) | 0, because nothing uses the workspace | 0 | 0 |

With 2 threads the first gap is 0.9 MB. A gap holds within 0.8 MB. The full overheads should be near the values of this laptop, within 5 MB, but this is less certain, because the processor library and the Windows version can change the base. Laptops with an ARM processor are not predicted.

## Order and rules

Part A, B, C, then the kit on this laptop. Parts A to C are one resumable command, `tools/predictor_runs.py`. It refuses to start unless this plan, the predictions and its code are committed unchanged. An invalid visit is retried once, and every attempt is kept. Nothing is built, scored or downloaded during a visit. No setup is added or dropped after seeing results.

**Rehearsals.** One Windows run with two slots, one Linux run and one kit run tested the code. None read or saved a peak.
