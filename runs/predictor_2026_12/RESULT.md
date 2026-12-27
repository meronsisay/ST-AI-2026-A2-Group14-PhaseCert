# Result: a tested predictor of peak memory

Finished on 26 December 2026. All 104 planned visits ran and were valid on the first attempt, after one failed start of the kit that measured nothing. MB means 1,000,000 bytes. Peak means the Windows peak working set, or `VmHWM` on Linux. Overhead means peak minus file size.

## Summary

**The predictor met its target on new setups of the Qwen2.5 family on this computer.** Over 40 visits of 20 setups that were never measured before, its mean error was 0.92 MB and its largest was 3.92 MB. The target was at most 2 MB on average and none above 5 MB. The formula, every prediction and the analysis were committed before the first visit, and nothing was refitted.

- **The workspace finding is useful for prediction.** In setups that use the per-thread workspace, the term for it cuts the mean error from 3.17 to 0.87 MB. This is a small part of the total memory, which was 1.4 to 3.1 GB in these setups.
- **The weak point is several slots.** There the formula is 0.9 to 3.7 MB too low.
- **Other tools were much further off.** `llama-fit-params` was on average 161 MB too high and `gguf-parser-go` 514 MB too high. Both err on the safe side and were not built for this exact figure. Our formula was fitted on this same build and computer, so the comparison favours it.
- **It does not transfer to another model family without calibration.** On Llama-3.2-1B it was 16 to 18 MB too low in every visit. After one calibration visit, the mean error was 0.56 MB, and the workspace term still helped (2.99 MB without it).
- **It does not cover Linux.** There, the difference between Q5_K and Q4_K is smaller. A shortage of processors is probably not the reason. When freed memory was returned at once, the difference rose from 0.98 to 3.21 MB, close to the 3.6 MB on Windows. This supports memory kept after loading as the explanation, but does not prove it.
- **The kit works on this laptop.** All five setups were within 0.11 MB of our known values. **No other computer has been tested yet**, so all Windows results still come from one processor.

## The frozen formula

> peak = file + KV cache + compute buffer + output buffer + extra samplers + **82.71 MB** + **0.454 MB x threads**

The last term counts only if the file has a matrix that takes the tiled path. Only the two numbers in bold were fitted, on 108 earlier visits (43 combinations of file and setting).

| Term | How it is calculated |
|---|---|
| KV cache | layers x total context x key-value width x 2 x 2 bytes |
| Compute buffer | 512 x 4 x (3 x feed-forward width + 5 x embedding width) bytes, without the attention mask |
| Output buffer | slots x vocabulary x 4 bytes |
| Extra samplers | (slots - 1) x vocabulary x 12 bytes |
| Tiled path | a multiplied weight in a K-quant or IQ format, except Q4_K with a row count divisible by 8, which is repacked |

If the whole context is filled, the peak can be up to 1 KB per token of slot context higher. We did not test this. The tool is `tools/peak_predictor.py`. The full definition is in `PLAN.md`.

## Part A: the predictor on setups never measured before

**The target was met.** Over 40 visits of 20 new setups, the full formula has a mean absolute error of 0.92 MB (target: at most 2) and a largest error of 3.92 MB (target: none above 5). Every visit was valid on the first attempt.

- **The workspace term helps.** In the 26 visits with the workspace, the mean error is 0.87 MB with the term and 3.17 MB without it, even with the base refitted. The largest error falls from 6.68 to 3.92 MB. In the 14 visits without the workspace, both versions are similar (1.02 and 1.26 MB).
- **Several slots are the weak point.** Every setup with one slot was predicted within 1 MB on average. With two or four slots, the formula is 0.9 to 3.7 MB too low. The largest error comes from Q5_K with four slots. No existing data covered slots, so this was a known risk. The formula was not changed afterwards.
- **It tends to be slightly too low** (mean error -0.82 MB). A safety margin of 3.92 MB would have prevented every wrong "it fits" in this test.

### Predictors compared

Error is predicted minus measured, for every visit. The largest underestimate is the margin that would have prevented every wrong "it fits".

**All, 40 visits**

| Predictor | Mean absolute error (MB) | Largest absolute error (MB) | Largest underestimate (MB) |
|---|---|---|---|
| File size alone | 273.46 | 485.02 | 485.02 |
| File size + 190.8 MB | 82.70 | 294.22 | 294.22 |
| Our formula without the workspace term, base refitted | 2.50 | 6.68 | 6.68 |
| Our formula, workspace term removed, same base | 3.58 | 8.67 | 8.67 |
| gguf-parser-go v0.32.0, UMA figure | 514.29 | 526.99 | 0.00 |
| gguf-parser-go v0.32.0, non-UMA figure | 671.58 | 684.28 | 0.00 |
| llama-fit-params b12900, full table | 160.93 | 173.74 | 0.00 |
| llama-fit-params b12900, printed line | 318.00 | 1,404.32 | 1,404.32 |
| **Our full formula** | **0.92** | **3.92** | **3.92** |

**Setups with workspace, 26 visits**

| Predictor | Mean absolute error (MB) | Largest absolute error (MB) | Largest underestimate (MB) |
|---|---|---|---|
| File size alone | 262.91 | 485.02 | 485.02 |
| File size + 190.8 MB | 72.11 | 294.22 | 294.22 |
| Our formula without the workspace term, base refitted | 3.17 | 6.68 | 6.68 |
| Our formula, workspace term removed, same base | 4.95 | 8.67 | 8.67 |
| gguf-parser-go v0.32.0, UMA figure | 511.83 | 523.77 | 0.00 |
| gguf-parser-go v0.32.0, non-UMA figure | 669.11 | 681.05 | 0.00 |
| llama-fit-params b12900, full table | 158.93 | 171.36 | 0.00 |
| llama-fit-params b12900, printed line | 148.52 | 170.32 | 0.00 |
| **Our full formula** | **0.87** | **3.92** | **3.92** |

**Setups without workspace, 14 visits**

| Predictor | Mean absolute error (MB) | Largest absolute error (MB) | Largest underestimate (MB) |
|---|---|---|---|
| File size alone | 293.06 | 393.06 | 393.06 |
| File size + 190.8 MB | 102.36 | 202.26 | 202.26 |
| Our formula without the workspace term, base refitted | 1.26 | 2.69 | 0.81 |
| Our formula, workspace term removed, same base | 1.02 | 2.80 | 2.80 |
| gguf-parser-go v0.32.0, UMA figure | 518.88 | 526.99 | 0.00 |
| gguf-parser-go v0.32.0, non-UMA figure | 676.16 | 684.28 | 0.00 |
| llama-fit-params b12900, full table | 164.65 | 173.74 | 0.00 |
| llama-fit-params b12900, printed line | 632.74 | 1,404.32 | 1,404.32 |
| **Our full formula** | **1.02** | **2.80** | **2.80** |

- **`gguf-parser-go`** was 498 to 527 MB too high in every visit with its lower figure. It never underestimated. Its maintainers say that estimates usually differ from real use by about 100 MiB, which does not hold for these CPU-only settings.
- **`llama-fit-params`** was 147 to 174 MB too high with its full table. Its printed line leaves out repacked weights, so for files with Q4_K blocks it can be far too low.
- Neither tool was built to predict this exact quantity, and both err on the safe side in their main figures. The formula was fitted on this build and this computer, so it has an advantage here.
- **File size + 190.8 MB** works only at a context of 1,280 with one slot. It does not know about context, slots or model size.

### Every prediction beside its measurement

Means of two visits. "Error" is for the full formula.

| Group | File | Context | Threads | Slots | Workspace | Measured (MB) | Predicted (MB) | Error (MB) | Error without the term (MB) |
|---|---|---|---|---|---|---|---|---|---|
| Context | Q4_K | 2,048 | 8 | 1 | no | 1,452.25 | 1,452.25 | +0.00 | +1.99 |
| Context | Q4_K | 8,192 | 8 | 1 | no | 1,628.80 | 1,628.41 | -0.39 | +1.60 |
| Context | Q5_K | 2,048 | 8 | 1 | yes | 1,619.63 | 1,619.66 | +0.03 | -1.61 |
| Context | Q5_K | 8,192 | 8 | 1 | yes | 1,795.92 | 1,795.82 | -0.10 | -1.75 |
| Threads | Q5_K | 1,280 | 2 | 1 | yes | 1,594.66 | 1,594.91 | +0.25 | +1.33 |
| Threads | Q5_K | 1,280 | 6 | 1 | yes | 1,596.49 | 1,596.73 | +0.24 | -0.49 |
| Threads | Q5_K | 1,280 | 12 | 1 | yes | 1,599.82 | 1,599.45 | -0.36 | -3.82 |
| Threads | Q6_K | 1,280 | 16 | 1 | yes | 1,775.81 | 1,775.28 | -0.53 | -5.80 |
| Threads | Q8_0 | 1,280 | 16 | 1 | no | 2,084.98 | 2,085.33 | +0.35 | +2.34 |
| Slots | Q4_K | 2,560 | 8 | 2 | no | 1,471.06 | 1,469.36 | -1.70 | +0.29 |
| Slots | Q4_K | 5,120 | 8 | 4 | no | 1,550.26 | 1,547.62 | -2.63 | -0.64 |
| Slots | Q5_K | 2,560 | 8 | 2 | yes | 1,637.71 | 1,636.77 | -0.94 | -2.59 |
| Slots | Q5_K | 5,120 | 8 | 4 | yes | 1,718.76 | 1,715.03 | -3.73 | -5.37 |
| Larger model | 3B Q4_K | 4,096 | 8 | 1 | no | 2,552.14 | 2,551.74 | -0.40 | +1.59 |
| Larger model | 3B Q5_K | 1,280 | 4 | 1 | yes | 2,796.97 | 2,796.56 | -0.41 | -0.23 |
| Larger model | 3B Q5_K | 1,280 | 16 | 1 | yes | 2,802.84 | 2,802.01 | -0.82 | -6.10 |
| Larger model | 3B Q5_K | 4,096 | 8 | 1 | yes | 2,902.56 | 2,902.19 | -0.38 | -2.02 |
| Several changes | 3B Q5_K | 8,192 | 12 | 2 | yes | 3,060.07 | 3,057.43 | -2.64 | -6.10 |
| Several changes | our mixed 1,600 MB | 2,048 | 12 | 1 | yes | 1,592.75 | 1,592.23 | -0.52 | -3.98 |
| Several changes | Q4_K | 8,192 | 4 | 2 | no | 1,632.45 | 1,630.84 | -1.61 | +0.38 |

The context is the total for all slots. The errors of every predictor in every visit are in `a_visits.csv`.

## Part B: why the difference is smaller on Linux

**A shortage of processors is probably not the cause.** With 8 threads on 8 processors, the gap between Q5_K and Q4_K is 1.22 MB. The plan expected about 3.6 MB if the shortage was the cause and about 1.0 MB if it was not. **How Linux handles memory freed during loading is the best-supported explanation:** when that memory is returned at once, the gap rises to 3.21 MB, close to the 3.6 MB seen on Windows. All 35 visits were valid on the first attempt.

| Threads | Processors | Setting | Q4_K overhead (MB) | Q5_K overhead (MB) | Gap (MB) | Expected if yes / if no |
|---|---|---|---|---|---|---|
| 8 | 4 | none (26 December) | 184.71 | 185.70 | 0.98 | |
| 4 | 4 | none | 184.24 | 185.98 | 1.74 | processors: 1.7 / 0.5 |
| 8 | 8 | none | 184.25 | 185.47 | 1.22 | processors: 3.6 / 1.0 |
| 8 | 4 | freed memory returned at once | 178.48 | 181.69 | 3.21 | freed memory: 3.6 / 1.0 |
| 8 | 4 | tiled path off | 184.71 (26 December) | 183.37 | -1.35 | see below |

Means of five visits, except the 26 December values, which are means of three. Every new visit is in `b_visits.csv`.

- **The two processor tests disagree.** By the rule in the plan, the test at 4 threads alone supports the processor explanation (1.74 against 1.7 MB), and the test at 8 threads supports the opposite. The second is the direct test, because it removes the shortage at the thread count where the gap was missing. It did not bring the gap back. We cannot explain why the gap at 4 threads is as large as on Windows.
- **Freed memory: supported, not proven.** The setting (`MALLOC_MMAP_THRESHOLD_=131072`) makes the Linux C library return large freed blocks at once. It lowered Q4_K by 6.2 MB and Q5_K by 4.0 MB, so memory kept after loading hides part of the difference. That the workspace itself reuses this memory is still a guess. The setting also changes how other blocks are allocated, and we did not trace individual blocks. This group was our addition to the request, and was planned before the visits.
- **Tiled path off:** Q5_K fell by 2.3 MB, against 3.3 MB on Windows. So the workspace does take memory on Linux. The result is 1.3 MB below what the plan expected (about 184.7 MB), and the Q4_K visits it is compared with were run at another time, so this test is weak.
- **The frozen formula does not cover Linux.** The base differs by several MB, and the workspace term is too large at 8 threads.

## Part C: a second model family, Llama-3.2-1B-Instruct

**Without calibration, the formula failed. With one calibration visit, it worked.** The frozen formula was 16 to 18 MB too low in every one of the 14 visits, outside the limits used in part A. After one Q4_K visit was used to correct the base, the mean error on the other 13 visits was 0.56 MB and the largest was 1.41 MB. Every visit was valid on the first attempt.

- **The base depends on the model family.** It is 100.41 MB for Llama, against 82.71 MB for Qwen. A different tokenizer is one possible reason, but we did not test this.
- **The workspace term carries over.** With calibration, leaving it out raises the mean error from 0.56 to 2.99 MB and the largest from 1.41 to 8.01 MB. The term was fitted only on Qwen files.
- **One Q5_K block is enough.** The file with 15 Q4_K blocks and one Q5_K block needed 3.30 MB more overhead than Q4_K, almost the same as the full Q5_K file (3.11 MB).
- **Limit:** this is one other model, at one context and one slot.

### Every prediction beside its measurement

Means of two visits. Context 1,280, one slot.

| File | Threads | Workspace | Measured (MB) | Frozen prediction (MB) | Error (MB) | Error after calibration (MB) | Calibrated, without the term (MB) |
|---|---|---|---|---|---|---|---|
| Q4_K * | 8 | no | 1,048.74 | 1,031.01 | -17.72 | -0.05 | -0.05 |
| 15 Q4_K blocks, one Q5_K | 8 | yes | 1,059.63 | 1,042.25 | -17.39 | +0.31 | -3.32 |
| Q5_K | 4 | yes | 1,171.82 | 1,154.46 | -17.36 | +0.34 | -1.48 |
| Q5_K | 8 | yes | 1,173.48 | 1,156.28 | -17.20 | +0.50 | -3.14 |
| Q5_K | 16 | yes | 1,178.08 | 1,159.91 | -18.17 | -0.47 | -7.73 |
| Q6_K | 8 | yes | 1,302.25 | 1,285.52 | -16.73 | +0.97 | -2.67 |
| Q8_0 | 8 | no | 1,534.19 | 1,517.55 | -16.64 | +1.06 | +1.06 |

\* The first Q4_K visit is the calibration visit. The errors after calibration use only the second one.

### Predictors compared

| Predictor | Visits | Mean absolute error (MB) | Largest absolute error (MB) | Largest underestimate (MB) |
|---|---|---|---|---|
| File size alone | 14 | 216.64 | 222.18 | 222.18 |
| File size + 190.8 MB | 14 | 25.84 | 31.38 | 31.38 |
| Our formula without the workspace term, base refitted | 14 | 18.18 | 23.72 | 23.72 |
| Our formula, workspace term removed, same base | 14 | 20.17 | 25.71 | 25.71 |
| gguf-parser-go v0.32.0, UMA figure | 14 | 695.17 | 699.06 | 0.00 |
| gguf-parser-go v0.32.0, non-UMA figure | 14 | 852.46 | 856.34 | 0.00 |
| llama-fit-params b12900, full table | 14 | 102.18 | 106.14 | 0.00 |
| llama-fit-params b12900, printed line | 14 | 194.36 | 443.73 | 443.73 |
| Our full formula | 14 | 17.32 | 18.44 | 18.44 |
| Our full formula, base from one Q4_K visit (calibrated) | 13 | 0.56 | 1.41 | 0.74 |
| The same without the workspace term (calibrated) | 13 | 2.99 | 8.01 | 8.01 |

Every visit is in `c_visits.csv`, and the split by workspace is in `c_predictors.csv`.

## Part D: the kit for other Windows computers

**The kit passed on this laptop.** The limit was 1.5 MB. The largest difference was 0.11 MB. It took 17 minutes for 15 visits.

| File | Threads | Tiled path | Kit overhead (MB) | Known (MB) | Difference (MB) | Gap to Q4_K (MB) | Predicted gap (MB) |
|---|---|---|---|---|---|---|---|
| Q4_K | 4 | on | 190.63 | 190.60 | +0.03 | | |
| Q4_K | 8 | on | 190.60 | 190.70 | -0.10 | | |
| Q5_K | 4 | on | 192.22 | 192.24 | -0.02 | 1.59 | 1.8 |
| Q5_K | 8 | on | 193.98 | 193.97 | +0.01 | 3.39 | 3.6 |
| Q5_K | 8 | off | 190.57 | 190.68 | -0.11 | -0.03 | 0 |

Means of three visits. Every visit is in `d_visits.csv`.

- **Predictions for other computers** were committed before the kit was shared. With AVX2 or newer, the gap should be 1.8 MB at 4 threads, 3.6 MB at 8 threads and 0 with the tiled path off, each within 0.8 MB. `PLAN.md` also covers older processors.
- **Privacy:** the result file and the kit contain no name, username, computer name or outside folder path. All 32 files match their hashes.
- **Not run:** no other computer has been tested. Returned files go in `kit_results/`, and `tools/predictor_analysis.py` then adds them to the tables.

## What went wrong

- **The first kit run measured nothing.** PowerShell split each setup into separate values, so the server never started. The rehearsal had skipped that step. One line of `run.ps1` was fixed, and the kit was run again from the start. The failed result is in `raw/part-d-first-run/`, and the first hash list is `kit_sha256-first.txt`. The predictions, model files and llama.cpp files did not change.
- **The first build of the Llama files was rejected** by our own check, which assumed 28 blocks (Llama has 16). The check was corrected and the files were rebuilt before any visit. The record is in `problems-first-build.json`.
- **Free RAM was tight in parts A to C.** The runner waited 20 times until 3 GB was free. No visit started below that limit.
- **Seven earlier `o-*.gguf` files were deleted**, with approval, to make room. Their hashes and rebuild recipes are in `deleted_models.csv`.
- **WSL had 8 processors during the last Linux group.** The original setting (4) was put back and checked.

## Files

- **Predictions and fit:** `PLAN.md`, `predictions.csv`, `fit_data.csv`, `fit_versions.csv`
- **Part A:** `a_visits.csv`, `a_predictors.csv`, `a_setups.csv`
- **Part B:** `b_visits.csv`, `b_gaps.csv`
- **Part C:** `c_visits.csv`, `c_predictors.csv`
- **Part D:** `d_visits.csv`, `d_summary.csv`, `kit_results/`
- **Raw logs:** `raw/`
