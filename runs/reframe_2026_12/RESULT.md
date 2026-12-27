# Result: the memory finding, and llama.cpp's own mixed formats

Finished on 25 December 2026. All 60 planned visits ran, and all were valid on the first attempt. MB means 1,000,000 bytes. Overhead means peak working set minus file size.

## Summary

**The memory finding holds on both models.** On Qwen2.5-1.5B, files made only of Q4_K and Q8_0 blocks need about 190.4 to 190.8 MB on top of their size. Files with any Q5_K or Q6_K block need about 193.7 to 194.2 MB. A single Q5_K or Q6_K block out of 28 is enough to add the full amount, and mixing Q4_K with Q8_0 adds nothing. All seven A1 predictions held. At a context of 4,096 the gap is 3.46 MB, against a prediction of 3.6 MB, although the overhead itself rises by about 81 MB. On Qwen2.5-3B the base overhead is higher (219.0 to 219.6 MB), but Q5_K, Q6_K and a Q4_K/Q5_K mixture again add about the same amount: 3.2 to 3.3 MB over Q4_K.

**The cause is confirmed for this build and computer.** llama.cpp's tiled matrix-multiply code gives each thread a workspace for these formats. With that code switched off, Q5_K drops to the Q4_K level (190.68 against 190.73 MB) and Q4_K does not change. The switch was tested on the 1.5B model only. The effect is small: about 3 to 4 MB, or 0.1 to 0.3% of the peak.

**A per-format overhead predicts peaks better than one constant**, with errors of 0.0 to 0.7 MB. The single Q4_K constant is 3.2 to 3.4 MB too low when a Q5_K or Q6_K block is present. This rests on four mixed files. Each model needs its own values, because the base overhead differs by about 29 MB.

**llama.cpp's own formats are strong competitors, and the results are mixed for us.**

- **1,500 MB:** Q5_K_M with an importance matrix has the lowest perplexity, and is smaller than our mixed models. It beats them on WikiText-2 (-1.4%, Holm p = 0.008). On C4 it is 1.2% lower, but not significantly after correction (p = 0.12). Without the matrix, Q5_K_M does not fit. The like-for-like file that fits, Q4_K_M, is worse than ours on WikiText-2 (+1.3%, p = 0.013), with no significant difference on C4.
- **1,600 MB:** uniform Q5_K has the lowest perplexity, ahead of our mixed models. Q5_K_M with the matrix shows no significant difference from ours on any endpoint, while its peak is 97 MB lower.
- **1,700 MB:** on the half of the panel where ours were scored, our mixed models have the lowest perplexity. Their lead over plain Q5_K_M (0.2%) is not significant, and their files are 42 MB larger.

The four importance-matrix files have an advantage our models did not have. "Not significant" does not show that two files are equal.

## Part A: predictions against results

| Test | File or comparison | Predicted (MB) | Mean (MB) | Range (MB) | Held |
|---|---|---|---|---|---|
| A1 | Uniform Q4_K | 190.4 | 190.73 | 190.60 to 190.80 | Yes |
| A1 | Uniform Q8_0 | 190.4 | 190.35 | 190.27 to 190.43 | Yes |
| A1 | Alternating Q4_K/Q8_0 | 190.4 | 190.76 | 190.63 to 190.82 | Yes |
| A1 | Uniform Q5_K | 194.0 | 193.70 | 193.37 to 194.02 | Yes |
| A1 | Uniform Q6_K | 194.0 | 193.99 | 193.68 to 194.26 | Yes |
| A1 | 27 Q4_K + 1 Q5_K | 194.0 | 194.03 | 193.91 to 194.20 | Yes |
| A1 | 27 Q8_0 + 1 Q6_K | 194.0 | 194.16 | 194.06 to 194.24 | Yes |
| A2 | Q5_K minus Q4_K, context 4,096 | 3.6 | 3.46 | | Yes |
| A3 | 3B: Q8_0 minus Q4_K | 0 | -0.54 | | Yes |
| A3 | 3B: Q5_K minus Q4_K | 3.6 | 3.22 | | Yes |
| A3 | 3B: Q6_K minus Q4_K | 3.6 | 3.20 | | Yes |
| A3 | 3B: alternating Q4_K/Q5_K minus Q4_K | 3.6 | 3.31 | | Yes |
| Switch-off | Q5_K minus Q4_K | 0 | -0.05 | | Yes |
| Switch-off | Q4_K overhead, against 190.73 in A1 | unchanged | 190.73 | 190.56 to 190.83 | Yes |

Each file had three visits, and every visit was valid. A prediction held if the mean was within 1.5 MB. The uniform Q4_K, Q5_K and Q8_0 predictions repeat values already known from the audit. The Q5_K minus Q4_K gap in A1 was 2.96 MB, a little below the 3.6 MB expected.

**A2.** The logged KV buffer was 112 MiB for both files, against 35 MiB at a context of 1,280. Overhead was 271.72 MB for Q4_K and 275.17 MB for Q5_K.

**A3.** Overhead of the 3B files, three visits each. The absolute values were not predicted.

| 3B file | File (MB) | Mean (MB) | Range (MB) |
|---|---|---|---|
| Uniform Q4_K | 2,228.8 | 219.55 | 219.40 to 219.66 |
| Uniform Q8_0 | 3,616.1 | 219.01 | 218.91 to 219.09 |
| Uniform Q5_K | 2,575.6 | 222.77 | 222.53 to 222.94 |
| Uniform Q6_K | 2,944.1 | 222.75 | 222.48 to 223.02 |
| Alternating Q4_K/Q5_K | 2,402.2 | 222.86 | 222.74 to 222.94 |

The two groups do not overlap. All measured gaps are a little below the predicted 3.6 MB. The visit records say "over cap" because the 1,600 MB cap was set for the 1.5B model. It has no meaning here.

**A4.** Error is predicted minus measured mean peak, so a negative error is an underestimate.

| Mixed file | Measured peak (MB) | Error, per-format values (MB) | Error, Q4_K constant (MB) |
|---|---|---|---|
| Alternating Q4_K/Q8_0 | 1,757.74 | +0.05 | +0.05 |
| 27 Q4_K + 1 Q5_K | 1,439.31 | -0.66 | -3.22 |
| 27 Q8_0 + 1 Q6_K | 2,077.36 | -0.15 | -3.36 |
| 3B, alternating Q4_K/Q5_K | 2,625.09 | +0.08 | -3.27 |

**A5.** The logged KV (35 MiB), compute (68.77 MiB) and output (0.58 MiB) buffers are identical across all 1.5B files at a context of 1,280. They are also identical across the five 3B files (45, 85.77 and 0.58 MiB), so the logs do not show the extra memory. The source does: `ggml/src/ggml-cpu/tiled/tiled.cpp` reserves 512 KiB per thread for K-quants, or 4.19 MB with eight threads, of which about 3.56 MB holds data. Q8_0 never uses it. Q4_K normally does not, because `repack.cpp` converts it first. The switch `GGML_CPU_TILED_MM=0` turns off the whole tiled path, not the workspace alone. The link to the workspace itself rests on the source and the matching size. Other builds, processors and thread counts were not tested.

## Part B: llama.cpp's own mixed formats

Perplexity (PPL) and accuracy (%) use the expanded validation panel of Table 4. The reserved test data was not opened.

| File | File (MB) | Peak (MB) | Decode, short / long (tok/s) | WikiText-2 PPL | C4 PPL | PIQA | HellaSwag | ARC-Easy |
|---|---|---|---|---|---|---|---|---|
| Q3_K_L, matrix | 980.4 | 1,174.5 | 19.7 / 18.3 | 10.869 | 23.925 | 73.4 | 68.0 | 75.8 |
| IQ4_XS, matrix | 1,019.7 | 1,213.7 | 19.5 / 18.2 | 10.316 | 23.086 | 75.0 | 69.1 | 73.4 |
| Q4_K_M, matrix | 1,117.3 | 1,311.6 | 19.7 / 18.3 | 10.316 | 23.034 | 73.4 | 67.6 | 71.5 |
| Q5_K_M, matrix | 1,285.5 | 1,479.7 | 18.6 / 17.4 | 10.121 | 22.501 | 73.0 | 69.5 | 76.2 |
| Q4_K_M, like-for-like | 1,290.5 | 1,484.8 | 19.4 / 18.1 | 10.457 | 22.953 | 73.4 | 69.1 | 73.4 |
| Q5_K_M, like-for-like | 1,429.5 | 1,623.7 | 18.1 / 17.0 | 10.044 | 22.412 | 75.0 | 70.7 | 76.2 |
| Uniform Q4_K (saved) | 1,239.4 | 1,429.9 | 19.6 / 18.2 | 10.550 | 23.047 | 74.6 | 68.0 | 72.7 |
| Uniform Q5_K (saved) | 1,403.2 | 1,597.3 | 17.1 / 16.4 | 10.070 | 22.438 | 75.0 | 69.9 | 75.4 |
| Uniform Q8_0 (saved) | 1,894.5 | 2,085.0 | 15.3 / 14.7 | 9.985 | 22.245 | 75.4 | 69.9 | 76.6 |
| Our mixed, 1,500 MB (saved) | 1,303.8 | 1,497.9 | 18.8 / 17.5 | not scored | not scored | | | |
| Our mixed, 1,600 MB (saved) | 1,382.5 | 1,576.6 | 18.1 / 16.9 | 10.108 | 22.482 | 74.4 | 69.3 | 76.5 |
| Our mixed, 1,700 MB (saved) | 1,471.6 | 1,665.7 | 18.0 / 16.6 | not scored | not scored | | | |
| Our matched DE (saved) | 1,368.1 | not listed | | 10.139 | 22.537 | 74.0 | 68.6 | 76.3 |

- "Matrix" means an importance matrix and llama.cpp's default embedding and output formats. "Like-for-like" means no matrix, and Q8_0 embedding and output, as in our models.
- "Our" rows are means over seven models. Our 1,500 and 1,700 MB models were scored only on the original half of the panel. Those scores are in `part_b.csv`.
- Saved speeds come from other days. In A1, uniform Q5_K ran at 18.3 / 17.1 tok/s, about 4 to 7% faster than its saved value, so small speed differences mean little.
- All six llama.cpp files contain Q5_K, Q6_K, Q3_K or IQ4_XS, and all six have the higher overhead (194.0 to 194.3 MB).

### Which file has the lowest perplexity under each cap?

The same file comes first on WikiText-2 and C4 in every row.

| Cap (MB) | Panel | Fits | Lowest perplexity | Next |
|---|---|---|---|---|
| 1,500 | Original half | All llama.cpp files except like-for-like Q5_K_M; uniform Q4_K; ours | Q5_K_M, matrix | IQ4_XS on WikiText-2, ours on C4 |
| 1,500 | Expanded (ours not scored) | As above | Q5_K_M, matrix | IQ4_XS on WikiText-2, like-for-like Q4_K_M on C4 |
| 1,600 | Both panels | As above, plus uniform Q5_K | Uniform Q5_K | Ours |
| 1,700 | Original half | Everything except uniform Q6_K and Q8_0 | Ours | Q5_K_M, like-for-like |
| 1,700 | Expanded (ours not scored) | As above | Q5_K_M, like-for-like | Uniform Q5_K |

These ranks use means only. The full lists are in `part_b_caps.csv`.

### Paired differences against our mixed models

Relative perplexity difference with a 95% bootstrap interval. Negative favours the llama.cpp file. p is Holm-adjusted, and bold means p < 0.05.

| llama.cpp file | Against | Panel | WikiText-2 | C4 |
|---|---|---|---|---|
| Q5_K_M, matrix | Ours, 1,500 | Original half | **-1.38% [-2.30, -0.56], p = 0.008** | -1.20% [-2.30, -0.13], p = 0.116 |
| Q4_K_M, matrix | Ours, 1,500 | Original half | +0.32% [-0.71, +1.38], p = 1.000 | **+1.38% [+0.39, +2.37], p = 0.027** |
| Q4_K_M, like-for-like | Ours, 1,500 | Original half | **+1.27% [+0.47, +2.07], p = 0.013** | +0.56% [+0.02, +1.15], p = 0.170 |
| Q5_K_M, matrix | Ours, 1,600 | Expanded | +0.13% [-0.36, +0.63], p = 1.000 | +0.08% [-0.35, +0.52], p = 1.000 |
| Q5_K_M, like-for-like (over this cap) | Ours, 1,600 | Expanded | **-0.64% [-0.94, -0.33], p = 0.001** | -0.31% [-0.59, -0.05], p = 0.078 |
| Q5_K_M, matrix | Ours, 1,700 | Original half | **+1.11% [+0.40, +1.83], p = 0.017** | +0.82% [+0.17, +1.47], p = 0.058 |
| Q5_K_M, like-for-like | Ours, 1,700 | Original half | +0.18% [-0.12, +0.49], p = 0.706 | +0.22% [-0.05, +0.54], p = 0.500 |

- **Accuracy:** the only significant differences are on ARC-Easy, where Q4_K_M with the matrix scores about 5 points below our 1,500 and 1,600 MB models and our matched DE models.
- **Other comparisons:** all 300 are in `part_b_bootstrap.csv`, including those against uniform Q4_K, uniform Q5_K and our DE models. Neither Q5_K_M file differs significantly from uniform Q5_K.
- **Limits:** windows come in spans of four neighbours, so intervals may be somewhat too narrow. The many comparisons are exploratory.

## What went wrong

- **Four Part B builds failed at first.** The four importance-matrix files were built, but could not be renamed because my check kept each file open. No visit or score of those files had run. The code was fixed and committed (`b53a61f`), and the files were rebuilt. The first failures stay in `problems.json`.
- **The planned order changed because of this.** The visits of the two like-for-like files ran first, and those of the other four ran after the switch-off visits, instead of all six being interleaved. The four were then run forward and reversed as planned. Visit counts did not change.
- **A2 ran before A3**, because the 3B download dropped to about 40 to 75 KB/s. The plan has A3 first.
- **An analysis label was corrected after the results were seen.** The switch-off table compared Q5_K with 3.6 MB instead of the planned 0 MB. Only that label changed.
- **A3 started late.** The 3B download finished at 11:08 on 25 December, but the charger was unplugged. The run waited for mains power until 16:58. No visit was running during that time.
