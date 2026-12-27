# Plan: is the memory finding real, and how do llama.cpp's own mixed formats compare?

Written on 24 December 2026, before any visit in this check and before any of the new files was built. MB means 1,000,000 bytes. "Overhead" means peak working set minus file size.

## What was already known

- The audit (`audit_2026_12/REPORT.md`, section C) found about 190.4 MB of overhead for uniform Q4_K and Q8_0, and about 194.0 MB for every file containing Q5_K or Q6_K. The A1 predictions for Q4_K, Q5_K and Q8_0 are therefore repeats, not blind predictions.
- **The llama.cpp source for this build was read before this plan was written**, and it suggests a cause. In `ggml/src/ggml-cpu/tiled/tiled.cpp`, the matrix-multiply code reserves a 512 KiB workspace per thread when a weight is Q5_K, Q6_K, Q3_K or IQ4_XS. Q8_0 does not use it. Q4_K normally does not either, because `repack.cpp` converts it to another layout first. With 8 threads, the reserved space is 4.19 MB. The parts of the structure that hold data add up to about 3.56 MB, close to the observed gap of 3.6 MB.
- So the predictions below come from the audit's numbers and this mechanism together.

## Fixed conditions

- llama.cpp b12900, the workload, server settings, eight threads and peak reading (Windows `PeakWorkingSetSize` after exit) are those of the existing final visits. The code is the original `measure` function. Only A2 changes the context size, and only the switch-off group sets an environment variable.
- One fresh process per visit. AC power is required.
- A visit starts only when free RAM is at least 3 GB and at least the file size plus 1.25 GB. The batch waits up to 30 minutes for this, then pauses.
- No download, build or scoring runs during a visit.
- `tools/reframe.py` holds the exact schedule and refuses to start unless it and this plan are committed unchanged.

## Files

| Group | File | Contents |
|---|---|---|
| A1 | `q4_k`, `q8_0`, `q5_k`, `q6_k` | The existing uniform files |
| A1 | `alt-q4_k-q8_0` | Even blocks Q4_K, odd blocks Q8_0 (14 and 14) |
| A1 | `one-q5_k-in-q4_k` | Block 14 Q5_K, the other 27 Q4_K |
| A1 | `one-q6_k-in-q8_0` | Block 14 Q6_K, the other 27 Q8_0 |
| A2 | `q4_k`, `q5_k` | The existing uniform files, context setting 4,096 |
| A3 | `3b-q4_k`, `3b-q5_k`, `3b-q6_k`, `3b-q8_0` | Uniform Qwen2.5-3B-Instruct |
| A3 | `3b-alt-q4_k-q5_k` | Even blocks Q4_K, odd blocks Q5_K (18 and 18) |
| Switch-off | `q4_k`, `q5_k` | The existing uniform files, run with `GGML_CPU_TILED_MM=0` |
| B | `q4_k_m-imatrix`, `q5_k_m-imatrix`, `q3_k_l-imatrix`, `iq4_xs-imatrix` | llama.cpp mixtures with an importance matrix and default embedding and output |
| B | `q4_k_m-plain-q8`, `q5_k_m-plain-q8` | No importance matrix, Q8_0 embedding and output, as in our models |

- All A1 and A3 files use Q8_0 embedding and output.
- Block 14 was chosen because it is in the middle, not from any result.
- After each build, the format of every tensor is read back and recorded, with the file's SHA-256.
- **Importance matrix:** the file already computed for draw 2026121603 is reused (`draw-activation.gguf`, SHA-256 `019c5163...`). It was made by `llama-imatrix` of this build from the FP16 model on that draw's 20 WikiText-2 TRAIN windows of 512 tokens. No validation text was used.

**Choice of second model, decided before measuring.** Qwen2.5-3B-Instruct, official FP16 GGUF, revision `7dabda4`. Its Q8_0 file should be about 3.6 GB, so its peak should be about 3.9 GB. Launches in the Q5_K check had 4.65 to 6.37 GB free, and FP16 1.5B already ran at 3.75 GB. The visit needs about 4.9 GB free. If that is unavailable, the batch pauses. The model will not be changed after visits begin.

## Visits: 60 in total

| Batch | Group | Files | Visits each | Total | Order |
|---|---|---|---|---|---|
| 1 | A1 | 7 | 3 | 21 | Forward, reversed, then rotated by half |
| 1 | B | 6 | 2 | 12 | Forward, reversed |
| 1 | Switch-off | 2 | 3 | 6 | Q5_K Q4_K, Q4_K Q5_K, Q4_K Q5_K |
| 2 | A3 | 5 | 3 | 15 | Forward, reversed, then rotated by half |
| 2 | A2 | 2 | 3 | 6 | Q4_K Q5_K, Q5_K Q4_K, Q5_K Q4_K |

Batch 1 runs A1, then B visits, then B scoring, then switch-off. The switch-off visits were not in the original request. They were added with the user's approval before any measurement.

## Predictions for Part A

A prediction holds if the mean of a file's visits is within 1.5 MB of the predicted value. For A1 it must also be nearer to that value than to the other group's. The median, range and every single visit are reported too.

| Test | Prediction |
|---|---|
| A1: Q4_K, Q8_0, alternating Q4_K/Q8_0 | 190.4 MB |
| A1: Q5_K, Q6_K, and both files with a single Q5_K or Q6_K block | 194.0 MB |
| A2: Q5_K minus Q4_K at context 4,096 | 3.6 MB, the same gap as at 1,280 |
| A3: Q8_0 minus Q4_K on 3B | 0 MB |
| A3: Q5_K, Q6_K and mixed minus Q4_K on 3B | 3.6 MB, because the workspace depends on threads, not model size |
| Switch-off: Q5_K minus Q4_K | 0 MB, with Q4_K unchanged from A1 |

The absolute overhead of the 3B model is not predicted.

**A4.** The round-1 visit of each uniform file sets one overhead value per format, separately for each model. For a mixed file, the largest value among its block formats is used. Predicted peaks are compared with the measured mean peak of the three mixed files in A1 and the one in A3. The comparison method uses the round-1 value of uniform Q4_K alone. Errors are in MB. A negative error means the peak was underestimated.

**A5.** The logged model, KV, compute and output buffers are compared between the two groups. The cause is called **confirmed for this build and computer** only if the switch-off prediction holds in full. Otherwise it is called likely or unsupported.

## Part B

- **Scoring:** the same expanded validation panel as Table 4, which is the original half plus the added half. That is 32 windows each for WikiText-2 and C4, and 256 items each for PIQA, HellaSwag and ARC-Easy. The same scorer and settings are used, including five answer slots for added ARC-Easy. The reserved test data stays sealed.
- **Comparisons:** each of the six files against uniform Q4_K, uniform Q5_K, our mixed models at each cap, and our matched DE models. Our seven mixed files are averaged within each window or item.
- **Missing data, known now:** our 1,500 and 1,700 MB mixed models have saved scores on the original half only. They are compared on that half, and no extra scoring will be done. Uniform Q6_K has no saved scores.
- **Statistics:** paired bootstrap over windows and items, 10,000 resamples, 95% percentile intervals, seed 20261225. Holm correction covers the five endpoints of each comparison on each panel. A difference is called a win only if its Holm-adjusted p is below 0.05. Differences in means alone are not called wins.
- **Limits of the statistics:** windows come in spans of four neighbouring windows, so intervals may be somewhat too narrow. There are many comparisons across families, and they are exploratory.
- **Fit at each cap:** a file fits if every valid visit is within the cap. Our mixed models at a cap count as one entry.
- **Fairness:** our models use no importance matrix, so the first four files have an extra advantage. The two `plain-q8` files are the like-for-like comparison.
- **Speed:** saved speeds come from other days. Speed differences against saved models are descriptive only.

## Rules fixed in advance

- Every visit is kept, including failures and unusually low peaks. An invalid visit is retried once under the existing rule.
- No visit is added or dropped after results are seen. Visit counts are not reduced to save time.
- A build or score that fails is recorded in `problems.json`, and the batch moves on.
- Anything unfinished by the end of 25 December is reported as not run.
- Results are reported whichever way they go.
