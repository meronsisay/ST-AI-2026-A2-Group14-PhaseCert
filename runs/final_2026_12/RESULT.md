# Result: final experiments before submission

Finished on 26 December 2026. Experiments 1, 2 and 3, the extra 1,600 MB scoring and the Linux test all ran in full. No visit or command failed. Llama-3.2-1B was not run. MB means 1,000,000 bytes. Overhead means peak memory minus file size.

## Summary

**Our block maps show no advantage over llama.cpp's Q5_K_M in a fair comparison.** With the same importance matrix, the same embedding and output formats and almost the same size, our exact maps have 0.07% higher perplexity on WikiText-2 and 0.15% higher on C4. Neither difference is significant. This does not prove that they are equal, but the 95% intervals leave little room for a difference above about 0.5%. Our maps also show no gain over uniform Q5_K, which is 25 MB smaller.

**Without the matrix, our 1,500 MB models clearly lose to Q5_K_M.** On the full panel their perplexity is 1.8% higher on WikiText-2 and 1.2% higher on C4, and both are significant. Rebuilding the same maps with the matrix removes much of that loss. Our models do beat the best uniform file at that cap, Q4_K, by 2.4% and 1.2%.

**With larger files the results are closer.** At 1,700 MB our models have the lowest perplexity on C4 and are level with like-for-like Q5_K_M on WikiText-2. Their lead over uniform Q5_K is small and only suggestive. At 1,600 MB, our maps with the matrix beat Q5_K_M on WikiText-2 by 0.6%, but are 97 MB larger and not significantly better than uniform Q5_K.

**On Windows, the extra memory follows the thread count.** Q5_K needs 1.6, 3.6 and 7.1 MB more than Q4_K at 4, 8 and 16 threads. All three predictions held, which supports a workspace for each thread as the cause. With 16 threads, uniform Q5_K no longer fits under 1,600 MB.

**On Linux, the memory predictions failed.** Q5_K and Q6_K needed only about 1.0 MB more than Q4_K, not 3.3 MB, and Q8_0 needed 1.5 MB less. The Windows overhead values should not be applied to other systems.

## Predictions against results

| Experiment | Quantity | Predicted (MB) | Measured (MB) | Tolerance (MB) | Held |
|---|---|---|---|---|---|
| 1 | Overhead of each of 15 files | 194.0 | 194.05 to 194.52 | 1.5 | Yes, all 15 |
| 2 | Q5_K minus Q4_K, 4 threads | 1.7 | 1.64 | 0.8 | Yes |
| 2 | Q5_K minus Q4_K, 8 threads | 3.3 | 3.59 | 0.8 | Yes |
| 2 | Q5_K minus Q4_K, 16 threads | 6.6 | 7.10 | 0.8 | Yes |
| 2 | Committed-memory gap, 4 / 8 / 16 threads | 2.1 / 4.2 / 8.4 | 2.35 / 4.36 / 8.79 | 0.8 | Yes, all 3 |
| 4 | Linux: Q8_0 minus Q4_K | 0 | -1.51 | 1.5 | **No**, narrowly |
| 4 | Linux: Q5_K minus Q4_K | 3.3 | 0.98 | 1.5 | **No** |
| 4 | Linux: Q6_K minus Q4_K | 3.3 | 1.00 | 1.5 | **No** |

No direction was predicted for the quality tests. The 8-thread row of Experiment 2 repeats a known result and cannot separate the two explanations.

## Experiment 1: a fair comparison with Q5_K_M

**Main result: no difference was detected between our maps and Q5_K_M.** With the same matrix, the same embedding and output formats and almost the same size, our exact maps (group B) have slightly higher perplexity than llama.cpp's own Q5_K_M: +0.07% on WikiText-2 and +0.15% on C4. Neither difference is significant, by windows or by spans. This does not show that they are equal. The 95% intervals allow our maps to be up to 0.29% better or 0.45% worse on WikiText-2, and 0.11% better or 0.41% worse on C4.

**Choosing blocks by KL gave no measurable gain over uniform Q5_K either.** Group B is 24.9 MB larger than group C, and its perplexity is 0.06% (WikiText-2) and 0.01% (C4) higher. The KL tables had suggested it would be about 0.2% lower. That is near or below what this panel can detect, so a gain of that size is not ruled out.

**Our original 1,500 MB maps, rebuilt with the matrix (group A), show no advantage over Q5_K_M.** They are 18.3 MB larger, their perplexity is 0.26% and 0.44% higher, and two of three accuracy scores are lower. No difference is significant after correction.

### Quality and memory

| Group | File (MB) | Mean peak (MB) | Decode, short / long (tok/s) | WikiText-2 PPL | C4 PPL | PIQA | HellaSwag | ARC-Easy |
|---|---|---|---|---|---|---|---|---|
| A: our 1,500 MB maps, with matrix | 1,303.8 | 1,498.1 | 19.0 / 17.8 | 10.148 | 22.599 | 73.7 | 67.0 | 74.5 |
| B: exact maps at the size of Q5_K_M | 1,284.0 | 1,478.3 | 18.6 / 17.2 | 10.129 | 22.535 | 74.8 | 69.0 | 76.1 |
| C: uniform Q5_K, same formats | 1,259.2 | 1,453.2 | 18.8 / 17.5 | 10.123 | 22.533 | 75.4 | 68.0 | 76.6 |
| **Q5_K_M, matrix** | 1,285.5 | 1,479.7 | 18.5 / 17.2 | 10.121 | 22.501 | 73.0 | 69.5 | 76.2 |

A and B are means over seven draws. Scores use the expanded validation panel: 32 windows per corpus and 256 items per task. Q5_K_M's quality scores are the saved ones from 24 December; its memory and speed are from this session. Values for each draw are in `quality_by_draw.csv`.

### Paired differences

Perplexity differences are in percent, and negative favours the first file. Accuracy differences are in points, and positive favours the first file.

| Comparison | Endpoint | Difference | 95% interval | p | Holm p |
|---|---|---|---|---|---|
| **Main, windows: B against Q5_K_M** | WikiText-2 | +0.07% | -0.29 to +0.45 | 0.69 | 0.69 |
| | C4 | +0.15% | -0.11 to +0.41 | 0.25 | 0.50 |
| **Main, spans of four: B against Q5_K_M** | WikiText-2 | +0.07% | -0.24 to +0.38 | 0.63 | 0.63 |
| | C4 | +0.15% | -0.03 to +0.41 | 0.12 | 0.25 |
| B against Q5_K_M, accuracy | PIQA | +1.79 | +0.17 to +3.68 | 0.032 | 0.095 |
| | HellaSwag | -0.56 | -2.23 to +0.95 | 0.50 | 1.00 |
| | ARC-Easy | -0.11 | -1.67 to +1.34 | 0.93 | 1.00 |
| A against Q5_K_M | WikiText-2 | +0.26% | -0.39 to +0.92 | 0.43 | 0.86 |
| | C4 | +0.44% | -0.27 to +1.17 | 0.22 | 0.67 |
| | PIQA | +0.67 | -1.45 to +2.90 | 0.56 | 0.86 |
| | HellaSwag | -2.57 | -5.25 to -0.11 | 0.042 | 0.21 |
| | ARC-Easy | -1.67 | -3.96 to +0.50 | 0.15 | 0.59 |
| B against C | WikiText-2 | +0.06% | -0.21 to +0.33 | 0.67 | 1.00 |
| | C4 | +0.01% | -0.43 to +0.40 | 0.90 | 1.00 |
| | PIQA | -0.56 | -1.90 to +0.78 | 0.42 | 1.00 |
| | HellaSwag | +1.00 | -0.56 to +2.73 | 0.24 | 1.00 |
| | ARC-Easy | -0.50 | -2.35 to +1.34 | 0.63 | 1.00 |
| Q5_K_M against C | WikiText-2 | -0.02% | -0.34 to +0.32 | 0.91 | 1.00 |
| | C4 | -0.14% | -0.48 to +0.17 | 0.40 | 1.00 |
| | PIQA | -2.34 | -4.30 to -0.78 | 0.007 | **0.036** |
| | HellaSwag | +1.56 | 0.00 to +3.52 | 0.14 | 0.54 |
| | ARC-Easy | -0.39 | -1.95 to +1.17 | 0.85 | 1.00 |

One difference is significant after correction: Q5_K_M scores 2.3 points lower than uniform Q5_K on PIQA. It is a single result among many secondary tests, and the perplexities show no difference, so it should not carry much weight.

### Memory prediction

The prediction held for all 15 files. Mean overheads were 194.05 to 194.52 MB, against a predicted 194.0 MB within 1.5 MB. All 30 visits stayed below 1,500 MB.

### Limits

- The KL tables were measured without a matrix and with Q8_0 embedding and output, so they may not fit the group B and C files perfectly.
- All group B maps have the same mix, 24 Q5_K and 4 Q6_K blocks. Only the position of the Q6_K blocks differs.
- Group A is compared with the same maps without a matrix under Experiment 3.

## Experiment 2: does the extra memory follow the thread count?

**Yes. All three predictions held.** The gap between Q5_K and Q4_K grows with the number of threads, as expected if each thread has its own workspace. The 4-thread and 16-thread results both fit this explanation and rule out a fixed gap of 3.3 MB.

| Threads | Q4_K overhead (MB) | Q5_K overhead (MB) | Gap (MB) | Predicted if per thread | Predicted if not | Held | Committed-memory gap (MB) | Predicted | Held |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 190.60 | 192.24 | **1.64** | 1.7 | 3.3 | Yes | 2.35 | 2.1 | Yes |
| 8 | 190.64 | 194.23 | **3.59** | 3.3 | 3.3 | Yes | 4.36 | 4.2 | Yes |
| 16 | 191.12 | 198.22 | **7.10** | 6.6 | 3.3 | Yes | 8.79 | 8.4 | Yes |

- Each value is a mean of three visits. All 18 visits were valid on the first attempt, and the server log confirmed the thread count each time. A prediction held if it was within 0.8 MB.
- The growth is in Q5_K. Its overhead rises by 5.98 MB from 4 to 16 threads, while that of Q4_K rises by 0.52 MB.
- **The thread count can decide whether a file fits.** Uniform Q5_K peaked at 1,597.2 to 1,597.6 MB with eight threads, but at 1,601.1 to 1,601.6 MB with 16. All three 16-thread visits exceeded the 1,600 MB cap. The overhead values in the paper therefore apply to eight threads only.
- The test covers one model, one build and one computer. It compares Q4_K and Q5_K only.
- At 16 threads decoding was slower than at eight for both files.

## Experiment 3: the missing scores

All 13 saved mixed files were rebuilt with the recorded SHA-256 and scored on the added half of the panel (143 commands). Every mixed model now has scores on the full expanded panel.

- **1,500 MB, against the best uniform file:** our mixed models beat uniform Q4_K on both texts, by 2.4% and 1.2%. Both results hold by windows and by spans.
- **1,500 MB, against llama.cpp:** ours beat Q3_K_L (with the matrix) and like-for-like Q4_K_M on both texts. They beat Q4_K_M and IQ4_XS with the matrix on C4 only. They lose clearly to Q5_K_M with the matrix, on WikiText-2 (+1.8%) and now also on C4 (+1.2%). On the original half of the panel, the C4 loss was not significant.
- **1,700 MB, against the best uniform file:** ours are 0.2% and 0.4% lower than uniform Q5_K. The C4 result is significant by spans (Holm p = 0.008) but not by windows (p = 0.11), so it is only suggestive. WikiText-2 shows no significant difference.
- **1,700 MB, against llama.cpp:** ours beat Q5_K_M with the matrix by about 0.7% on both texts, but are 186 MB larger. Against the like-for-like Q5_K_M there is no significant difference, and ours are 42 MB larger.
- **The matrix explains much of the 1,500 MB loss.** The same maps rebuilt with the matrix (group A) improve by 1.5% on WikiText-2 (Holm p = 0.001) and 0.7% on C4 (p = 0.040). The matrix was made from WikiText-2 training text, which may be why the gain is larger there.

### Perplexity differences

Negative favours our mixed models. Accuracy results for every pair are in `exp3_tests.csv`.

| Our models | Against | WikiText-2 | 95% interval | Holm p | C4 | 95% interval | Holm p |
|---|---|---|---|---|---|---|---|
| 1,500 MB | Uniform Q4_K | -2.36% | -2.89 to -1.84 | 0.001 | -1.24% | -1.90 to -0.59 | 0.001 |
| 1,700 MB | Uniform Q5_K | -0.24% | -0.59 to +0.10 | 0.50 | -0.39% | -0.74 to -0.06 | 0.11 |
| 1,500 MB | Uniform Q4_K (by spans) | -2.36% | -2.75 to -1.96 | <0.001 | -1.24% | -1.68 to -0.77 | <0.001 |
| 1,700 MB | Uniform Q5_K (by spans) | -0.24% | -0.69 to +0.14 | 0.23 | -0.39% | -0.67 to -0.12 | 0.008 |
| 1,500 MB | Q4_K_M, matrix | -0.16% | -0.93 to +0.65 | 1.00 | -1.18% | -2.00 to -0.37 | 0.030 |
| 1,500 MB | Q5_K_M, matrix | +1.77% | +1.07 to +2.47 | 0.001 | +1.16% | +0.48 to +1.84 | 0.004 |
| 1,500 MB | Q3_K_L, matrix | -5.23% | -6.23 to -4.23 | 0.001 | -4.86% | -6.25 to -3.54 | 0.001 |
| 1,500 MB | IQ4_XS, matrix | -0.15% | -0.94 to +0.61 | 1.00 | -1.41% | -2.27 to -0.64 | 0.002 |
| 1,500 MB | Q4_K_M, like-for-like | -1.50% | -1.97 to -1.02 | 0.001 | -0.83% | -1.40 to -0.28 | 0.005 |
| 1,500 MB | Q5_K_M, like-for-like (over 1,500 MB cap) | +2.55% | +1.99 to +3.11 | 0.001 | +1.56% | +0.92 to +2.22 | 0.001 |
| 1,700 MB | Q4_K_M, matrix | -2.62% | -3.44 to -1.86 | 0.001 | -2.97% | -4.06 to -2.00 | 0.001 |
| 1,700 MB | Q5_K_M, matrix | -0.75% | -1.21 to -0.29 | 0.005 | -0.67% | -1.07 to -0.26 | 0.005 |
| 1,700 MB | Q3_K_L, matrix | -7.57% | -8.49 to -6.71 | 0.001 | -6.58% | -8.37 to -5.02 | 0.001 |
| 1,700 MB | IQ4_XS, matrix | -2.62% | -3.42 to -1.86 | 0.001 | -3.19% | -4.17 to -2.30 | 0.001 |
| 1,700 MB | Q4_K_M, like-for-like | -3.93% | -4.61 to -3.28 | 0.001 | -2.63% | -3.66 to -1.67 | 0.001 |
| 1,700 MB | Q5_K_M, like-for-like | +0.02% | -0.26 to +0.29 | 1.00 | -0.27% | -0.51 to -0.04 | 0.10 |

Two accuracy differences against these files are significant after correction, both for our 1,700 MB models on ARC-Easy: +5.5 points against Q4_K_M with the matrix and +3.5 against IQ4_XS.

### Lowest perplexity under each cap, expanded panel

Four lowest files. The full ranking is in `caps_expanded.csv`. Mixed and group values are means over seven draws.

| Cap | Text | 1st | 2nd | 3rd | 4th |
|---|---|---|---|---|---|
| 1,500 MB | WikiText-2 | Q5_K_M matrix (10.121) | C (10.123) | B (10.129) | A (10.148) |
| 1,500 MB | C4 | Q5_K_M matrix (22.501) | C (22.533) | B (22.535) | A (22.599) |
| 1,600 MB | WikiText-2 | uniform Q5_K (10.070) | ours 1,600 (10.108) | Q5_K_M matrix (10.121) | C (10.123) |
| 1,600 MB | C4 | uniform Q5_K (22.438) | ours 1,600 (22.482) | Q5_K_M matrix (22.501) | C (22.533) |
| 1,700 MB | WikiText-2 | Q5_K_M like-for-like (10.044) | ours 1,700 (10.046) | uniform Q5_K (10.070) | Q5_K_M matrix (10.121) |
| 1,700 MB | C4 | ours 1,700 (22.350) | Q5_K_M like-for-like (22.412) | uniform Q5_K (22.438) | Q5_K_M matrix (22.501) |

At 1,500 MB, the order of the top files is the same on both texts: Q5_K_M, C, B, then A. None of the perplexity gaps tested among them in Experiment 1 is significant (A was not tested against B or C). Our original 1,500 MB models come next, in fifth place.

### Mixed models on the expanded panel

| Our models | WikiText-2 PPL | C4 PPL | PIQA | HellaSwag | ARC-Easy |
|---|---|---|---|---|---|
| 1,500 MB | 10.300 ± 0.022 | 22.762 ± 0.040 | 73.2 ± 0.6 | 68.4 ± 0.2 | 74.9 ± 0.7 |
| 1,600 MB | 10.108 ± 0.022 | 22.482 ± 0.039 | 74.4 ± 0.2 | 69.3 ± 0.9 | 76.5 ± 0.7 |
| 1,700 MB | 10.046 ± 0.009 | 22.350 ± 0.017 | 74.6 ± 0.4 | 70.4 ± 0.4 | 77.0 ± 0.7 |

Values are means and standard deviations over seven draws.

## Extra: our 1,600 MB maps with the matrix

Experiments 1 to 3 finished before 10:00 without a gap, so the rule in the plan allowed this step. The seven saved 1,600 MB maps were rebuilt with the matrix and Q8_0 embedding and output, and scored on the expanded panel (154 commands). They had no memory visits.

**They have lower perplexity than Q5_K_M on WikiText-2, but they are 97 MB larger.** On C4 the difference points the same way and just misses significance. They show no significant difference from uniform Q5_K, which was built without a matrix.

| Files | File (MB) | WikiText-2 PPL | C4 PPL | PIQA | HellaSwag | ARC-Easy |
|---|---|---|---|---|---|---|
| Our 1,600 MB maps, with matrix | 1,382.5 | 10.056 | 22.386 | 73.9 | 68.0 | 76.6 |
| Same maps, no matrix (saved) | 1,382.5 | 10.108 | 22.482 | 74.4 | 69.3 | 76.5 |
| Uniform Q5_K, no matrix (saved) | 1,403.2 | 10.070 | 22.438 | 75.0 | 69.9 | 75.4 |
| Q5_K_M, matrix (saved) | 1,285.5 | 10.121 | 22.501 | 73.0 | 69.5 | 76.2 |

| Our 1,600 MB maps with matrix, against | Endpoint | Difference | 95% interval | p | Holm p |
|---|---|---|---|---|---|
| Q5_K_M | WikiText-2 | -0.64% | -1.09 to -0.20 | 0.006 | **0.030** |
| | C4 | -0.51% | -0.90 to -0.11 | 0.013 | 0.052 |
| The same maps without a matrix | WikiText-2 | -0.52% | -1.00 to -0.03 | 0.037 | 0.11 |
| | C4 | -0.43% | -0.82 to -0.07 | 0.016 | 0.074 |
| Uniform Q5_K | WikiText-2 | -0.14% | -0.64 to +0.35 | 0.58 | 0.83 |
| | C4 | -0.23% | -0.67 to +0.19 | 0.28 | 0.83 |

No accuracy difference is significant after correction, but HellaSwag is lower in all three comparisons (-1.3 to -2.0 points). These files are not in the table of lowest perplexity under each cap, because their memory was not measured in this check. Files with the same maps and the same size peaked at 1,577 MB on average in earlier sessions. If these did too, they would have the lowest perplexity under 1,600 MB on both texts, but without a significant lead over uniform Q5_K.

## Experiment 4: Linux

**The predicted pattern did not appear.** The test used the official Linux build of the same source commit, with the same files, requests and 8 threads.

| File | Overhead, mean (MB) | Range (MB) | Gap to Q4_K (MB) | Predicted gap (MB) | Held |
|---|---|---|---|---|---|
| Q4_K | 184.71 | 184.13 to 185.81 | | | |
| Q5_K | 185.70 | 185.63 to 185.76 | +0.98 | +3.3 | No |
| Q6_K | 185.72 | 185.61 to 185.93 | +1.00 | +3.3 | No |
| Q8_0 | 183.20 | 183.18 to 183.23 | -1.51 | 0 | No |

- All 12 visits were valid on the first attempt. `VmHWM` and `ru_maxrss` agreed exactly in every visit.
- Q5_K and Q6_K still have the same overhead as each other, and it is higher on average than that of Q4_K and Q8_0. The gap to Q4_K is much smaller than on Windows, and one Q4_K visit (185.81 MB) was as high as the Q5_K visits.
- The CPU path was `libggml-cpu-zen4.so`, with AVX-512, VNNI, BF16 and repacking on. The log lists the same CPU features as on Windows.
- **The reason for the smaller gap is not known.** No follow-up was planned or run. This result neither confirms nor rules out the per-thread workspace on Linux.
- WSL is set to 4 virtual processors here, so 8 threads shared 4 processors. This may affect memory use as well as speed. Decoding ran at about 6 to 8 tok/s, which should not be compared with Windows.
- It is a virtual machine on the same processor, not a second computer.

## What went wrong

- **The disk ran low during Experiment 3.** The runner paused at 22:32 on 25 December, when less than 4 GB was free, and resumed at 22:43. One file's scoring was split by the pause. Its finished commands were kept. The plan had left too little room, and another 2 to 3 GB was used by something that was not identified.
- **The 14 Experiment 1 model files were deleted to free space,** with the author's approval, after their hashes, settings, visits, scores and logs were checked. They are listed in `deleted_models.csv` and can be rebuilt from the settings in `files/`.
- **Free RAM was tight in the Linux test.** The runner waited three times for enough free memory. No visit started below the limit.
- **Not run:** Llama-3.2-1B-Instruct, because its 2.48 GB file would have taken about 6 hours at the speed measured on 25 December, against a limit of one hour. The extra 1,600 MB files had no memory visits, as planned.
- No existing result, manifest or evidence file was changed, and the reserved test data was not opened.

## Files

`exp1_maps.csv`, `exp1_overhead.csv`, `exp1_tests.csv` (also holds the extra 1,600 MB tests), `exp2_threads.csv`, `exp3_tests.csv`, `exp4_linux.csv`, `exp4_linux_visits.csv`, `quality_and_memory.csv`, `quality_by_draw.csv`, `caps_expanded.csv`, `visits.csv`, `buffers.csv`, `tensor_formats.csv` and `deleted_models.csv`. Raw logs are in `raw/`.
