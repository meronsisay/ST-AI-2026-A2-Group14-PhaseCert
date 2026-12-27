# Last gaps, 27 December 2026

## Summary

1. **A, Llama-3.2-1B on the full test split (564 windows, one calibration draw):** our map cannot be told apart from Q5_K_M (+0.01%, 95% interval -0.06 to +0.08) and is 0.28% better than uniform Q5_K (0.20 to 0.36). There is still no gain over the standard Q5_K_M recipe.
2. **B, real memory limit on Linux (104 runs, 95 of 96 predictions right):** with mapping off, a file runs at normal speed or is killed. Our 1,500 MB file runs within 1,500 MB, where uniform Q5_K is killed; our 1,700 MB file needs 1,700 MB.
3. **B, against us:** with mapping on, nothing is killed. Uniform Q4_K still runs at 1,200 MB and Q5_K at 1,400 MB. Below its need, a file falls to about 5% of its speed or less. This is Linux in WSL on one laptop, not Windows.
4. **C, memory mapping on two more models (Windows):** all eight peaks were predicted within 1 MB. **Q4_K again has the highest peak for both models**, although it is the smallest file: 1,596 MB for Llama-3.2-1B and 3,679 MB for Qwen2.5-3B.
5. **C:** Llama shares its embedding with the output matrix, so mapping saves nothing there. Qwen 3B saves 331 MB.
6. **D, accuracy on 1,838 PIQA, 570 ARC-Easy and 1,500 HellaSwag items:** no significant difference in any of nine tests. Our map, Q5_K_M and uniform Q5_K are within 0.4 points of each other on every task.
7. **D:** our 1,500 MB file scores 2.3 points above uniform Q4_K on ARC-Easy, but this does not survive the correction (p = 0.013, Holm 0.115). The old 256 items are part of the new set, so this is not an independent repeat.
8. **Changes to the plan:** the user extended two stop times and approved a second try of the Llama visits of part C, which had failed because of our script.
9. **Not run:** nothing. All planned files, runs and tests are finished.

## Part A. Llama-3.2-1B on the full test split

All 564 complete 512-token windows of the WikiText-2 test split (288,937 tokens). All four files were rebuilt and match their recorded SHA-256. **It is still one calibration draw.**

| File | Perplexity |
|---|---|
| Q5_K_M with the matrix | 13.8501 |
| Our exact matched map | 13.8509 |
| Uniform Q5_K with the matrix and the formats of Q5_K_M | 13.8899 |
| Uniform Q4_K | 14.3638 |

Difference in perplexity of our map, blocks of 16 windows, 10,000 resamples. Negative means our map is better.

| Our map against | Predicted | Measured | 95% interval | p (Holm) | Prediction |
|---|---|---|---|---|---|
| Q5_K_M (main) | higher by 0.0 to 0.4%, significant | +0.005% | -0.064 to +0.076 | 0.90 | **wrong**: not significant |
| Uniform Q5_K (main) | lower by 0.0 to 0.4%, significant | -0.281% | -0.363 to -0.199 | 0.0004 | right |
| Uniform Q4_K (secondary) | lower by 3 to 5%, significant | -3.571% | -3.812 to -3.341 | 0.0002 | right |

- Blocks of 4 and 64 windows give the same conclusions (`part_a_tests.csv`).
- **For us:** on Llama the phase-aware map beats spending the same formats uniformly, and the earlier 32-window panel was too small to show it.
- **Against us:** it does not beat the standard Q5_K_M recipe. On Qwen it was slightly worse (+0.17%); here the two cannot be told apart. The interval rules out a difference larger than about 0.08% either way.
- **What went wrong:** nothing. Every file was scored at the first attempt.

## Part B. A real memory limit (Linux)

Qwen2.5-1.5B, build b12900 for Linux, 8 threads, ten requests. The limit is a cgroup v2 `memory.max` with swap off. 104 valid runs: 8 without a limit, and 2 for each of the 48 combinations of file, mode and limit. Before the runs, a test program that allocated more than its limit was killed, and one that mapped a larger file was not.

Both runs of every combination gave the same class of result. "Normal" is at least 90% of the speed without a limit.

| File | Mode | 1,700 | 1,600 | 1,500 | 1,400 | 1,300 | 1,200 MB |
|---|---|---|---|---|---|---|---|
| Uniform Q4_K | none | normal | normal | normal | killed | killed | killed |
| Our 1,500 MB file | none | normal | normal | normal | killed | killed | killed |
| Uniform Q5_K | none | normal | normal | killed | killed | killed | killed |
| Our 1,700 MB file | none | normal | killed | killed | killed | killed | killed |
| Uniform Q4_K | mmap | normal | normal | normal | normal | normal | normal* |
| Our 1,500 MB file | mmap | normal | normal | normal | normal | normal | very slow |
| Uniform Q5_K | mmap | normal | normal | normal | normal | very slow | very slow |
| Our 1,700 MB file | mmap | normal | normal | normal | very slow | very slow | very slow |

\* One of the two runs stood still for about 110 seconds in one request, without extra page faults. Its mean speed was 86%, so it missed the prediction of normal speed. The other run was normal (99%). The cause is not known.

- **Predictions: 95 of 96 runs right.** The predictions came from the frozen formula and the file headers, before any run.
- **Mapping off:** the file either runs at normal speed or is killed, almost always before the first answer. Our 1,500 MB file runs at 1,500 MB, where uniform Q5_K is killed.
- **Mapping on:** nothing was killed. Below the size that the program needs, it reads the model from the disk again and again: 1.3 to 1.8 million major page faults instead of a few thousand, and roughly 5% of normal speed where a speed could be measured. Ten of these 12 runs were stopped after 6 minutes; two finished just before.
- **Tokens:** every request that finished gave the same tokens as the run without a limit.
- **Against us:** with mapping on, uniform Q4_K still works at 1,200 MB, where our 1,500 MB file does not. Uniform Q5_K works at 1,400 MB with mapping, 200 MB less than without it. Mapping therefore removes much of the need for a special file, unless mapping is switched off or cannot be used.
- **The high Windows peak of Q4_K with mapping is not a need.** Without a limit it reaches 2,152 MB here too, but it runs at normal speed within 1,200 MB, because Linux can drop the original pages after they are repacked.
- **Limits of this test:** the overhead of the program is lower on Linux than on Windows, so these limits must not be compared directly with the Windows caps. It is Linux in WSL on one laptop. It does not show what Windows does when memory runs short.
- **What went wrong:** Windows reported a loss of mains power at 13:57, and the runner paused between two runs. It then stopped at the planned 14:30 with 80 runs done. The user had decided to finish all runs, so the other 24 followed (see the end of `PLAN.md`). No run was invalid.

## Part C. Memory mapping on two more models

Windows, `--load-mode mmap`, two visits per file.

| File | File size (MB) | Predicted peak (MB) | Measured peak (MB) | Error (MB) | Within 12 MB |
|---|---|---|---|---|---|
| Llama 1B Q4_K | 834.5 | 1,596.1 | **1,595.7** | +0.4 | yes |
| Llama 1B Q5_K | 956.2 | 1,174.0 | 1,173.5 | +0.5 | yes |
| Llama 1B Q6_K | 1,085.4 | 1,303.2 | 1,302.7 | +0.6 | yes |
| Llama 1B Q8_0 | 1,321.1 | 1,535.3 | 1,534.6 | +0.7 | yes |
| Qwen 3B Q4_K | 2,228.8 | 3,678.0 | **3,678.7** | -0.8 | yes |
| Qwen 3B Q5_K | 2,575.6 | 2,467.8 | 2,468.6 | -0.9 | yes |
| Qwen 3B Q6_K | 2,944.1 | 2,836.3 | 2,837.2 | -1.0 | yes |
| Qwen 3B Q8_0 | 3,616.1 | 3,504.6 | 3,505.2 | -0.7 | yes |

- **Q4_K again has the highest peak, for both models.** It is 61 MB above Q8_0 for Llama and 174 MB above it for Qwen 3B. The cause is the repacked copy of its blocks (547.4 and 1,560.7 MB).
- **Is the embedding also the output matrix?** Yes in Llama, so it is read in full, and the peak with mapping equals the predicted peak without it. No in Qwen 3B, where 330.6 MB are not read.
- **Against a simple reading of the rule:** "mapping lowers the peak" is true only if the embedding is separate and the blocks are not repacked.
- **Limits:** the peak counts file pages in the program's working set. Part B shows on Linux that Q4_K does not need that much. The peak without mapping is the prediction of the formula here, not a new measurement.
- **What went wrong:** in the first try, all 8 Llama visits and their 8 retries failed before a server was started. Our script pointed the runner at this task's folder, and the runner then looked there for the saved record of the Llama files. The one allowed retry was used up, so the user was asked and approved one more try. It ran between two files of part D. The failures are kept in `visits-part-c.json`, the new visits in `visits-part-c-rerun.json`.
- During the first Llama visit (Q8_0), a check of the running programs took a few seconds. It cannot change the peak, but it may have slowed that visit slightly.

## Part D. Accuracy on more items

Qwen2.5-1.5B, all five files, no failures. Percent of items right:

| File | PIQA (1,838) | ARC-Easy (570) | HellaSwag (1,500) |
|---|---|---|---|
| Q5_K_M with the matrix | 76.12 | 75.26 | 68.13 |
| Our matched map, draw 2026121603 | 75.95 | 75.44 | 68.07 |
| Uniform Q5_K with the matrix and the formats of Q5_K_M | 76.22 | 75.09 | 67.87 |
| Uniform Q4_K, no matrix | 76.28 | 72.63 | 67.07 |
| Our 1,500 MB file, draw 2026121603 | 75.73 | 74.91 | 67.47 |

Differences in points (positive favours the first file). Paired bootstrap over items, Holm over all nine tests. The last column is the difference that this test would find with 80% power at 5%, without the correction.

| Test | Task | Difference | 95% interval | p | p (Holm) | Smallest detectable |
|---|---|---|---|---|---|---|
| Our map - Q5_K_M | PIQA | -0.16 | -0.98 to +0.65 | 0.74 | 1.00 | 1.2 |
| | ARC-Easy | +0.18 | -1.23 to +1.58 | 0.92 | 1.00 | 2.0 |
| | HellaSwag | -0.07 | -0.67 to +0.53 | 0.92 | 1.00 | 0.9 |
| Our map - uniform Q5_K | PIQA | -0.27 | -0.98 to +0.49 | 0.52 | 1.00 | 1.0 |
| | ARC-Easy | +0.35 | -1.05 to +1.75 | 0.75 | 1.00 | 2.1 |
| | HellaSwag | +0.20 | -0.47 to +0.87 | 0.63 | 1.00 | 1.0 |
| Our 1,500 MB file - uniform Q4_K | PIQA | -0.54 | -1.41 to +0.33 | 0.25 | 1.00 | 1.3 |
| | ARC-Easy | **+2.28** | +0.53 to +4.04 | 0.013 | 0.115 | 2.5 |
| | HellaSwag | +0.40 | -0.27 to +1.07 | 0.26 | 1.00 | 0.9 |

- **Predictions:** right. No difference is significant.
- **"Not significant" does not mean "equal".** With the correction, these tests would find differences of about 1.2 to 1.6 points on PIQA and HellaSwag and 2.6 to 3.3 on ARC-Easy.
- **Against us:** the lower perplexity of our 1,500 MB file does not show as a proven gain in accuracy. On PIQA it scores slightly lower than uniform Q4_K. The ARC-Easy gain is a hint only. That file also uses the importance matrix and uniform Q4_K does not, so the comparison would not show the effect of the map alone.
- **This is not an independent repeat:** the old 256 items per task are part of the new set. `part_d_scores.csv` shows the old and new items separately. One calibration draw per map.
- **What went wrong:** nothing in the scoring. It was paused once, between the second and third file, for the Llama visits of part C.

## Notes on the files

- The username was replaced by `USER` in the raw logs of this folder after all runs had ended. All tables were made again from the changed logs.
- `part_a_windows.csv` has every window of part A, and `part_d_items.csv` every item of part D.
