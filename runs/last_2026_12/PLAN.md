# Plan: closing the last gaps on 27 December 2026

Each part is written and committed before its first run. MB means 1,000,000 bytes. **All runs stop at 18:00 on 27 December 2026 (UTC+3).** Nothing starts that cannot finish by then. Memory and speed runs (parts B and C) never overlap with scoring (A and D), a build or a download. Every failure is kept, and an invalid run is retried once.

## Part A. Llama-3.2-1B on the full WikiText-2 test split

Code: `tools/last_llama.py`, `tools/last_llama_analysis.py`, `tools/last_common.py`. The author approved scoring this split with these files.

- **Files:** the four files of Part 3 of the review task, all with the importance matrix. They were rebuilt and match their recorded SHA-256 (`part_a_files.json`). Order: Q5_K_M, our exact map, uniform Q5_K, uniform Q4_K.
- **Text:** all 564 complete 512-token windows of `data/wiki.test.raw`, tokenised for Llama (`part_a_windows.json`). No Llama file has been scored on this split before.
- **Scoring:** the same as for Qwen in Part 2 of the review task: last 255 tokens of each window, `--ppl-output-type 1`, 8 threads.
- **Main tests:** our map against Q5_K_M, and against uniform Q5_K. Mean loss per window, circular blocks of 16 neighbouring windows, 10,000 resamples, seed 20261227, two-sided, Holm over the two tests. The same with blocks of 4 and 64.
- **Secondary:** our map against uniform Q4_K, as its own family.
- **Limit:** one calibration draw, so one map. The test says nothing about differences between draws.

**Predictions** (the Qwen result was +0.17% and -0.15%; the 32-window panel for Llama gave +0.21% and -0.20%, not significant):

| Our map against | Predicted direction of our perplexity | Predicted size | Predicted significant? |
|---|---|---|---|
| Q5_K_M | higher (worse) | 0.0 to 0.4% | yes |
| Uniform Q5_K | lower (better) | 0.0 to 0.4% | yes |
| Uniform Q4_K | lower (better) | 3 to 5% | yes |

## Part B. Files under a real memory limit

Code: `tools/last_limit.py`, `tools/last_limit_client.py` (runs in Linux), `tools/last_limit_analysis.py`.

**Question.** Does a file whose peak is above its cap really fail, or does it run, perhaps more slowly?

- **Method:** a new Linux cgroup (version 2) for every run, in Ubuntu inside WSL, with `memory.max` = the limit and `memory.swap.max` = 0. The page cache is dropped before every run, so file pages are charged to that run. The model files are copied to WSL's own disk and checked by SHA-256. Only the server is inside the cgroup, and it runs as the normal user. Root is used to make the cgroup and drop the cache.
- **Check before the first run:** a program that allocates 400 MB under a 200 MB limit must be killed, and a program that reads a mapped 500 MB file under 200 MB must not. The result is saved in `part_b_check.json`. If this does not work within 30 minutes, part B is dropped.
- **Settings:** Linux build b12900, 8 threads on 8 processors, context 1,280, one slot, the usual ten requests. `.wslconfig` is changed from 4 to 8 processors for this part and put back afterwards.
- **Files:** uniform Q4_K, uniform Q5_K, B-2026121603 (17 Q4_K, 11 Q5_K blocks), A-2026121603 (11 Q5_K, 17 Q6_K blocks), each with `--load-mode none` and `mmap`.
- **Runs:** first the 8 runs without a limit, in mixed order. Then round 1: all 48 combinations with limits of 1,700, 1,600, 1,500, 1,400, 1,300 and 1,200 MB, in a fixed random order. Then round 2 in another order, as far as time allows. No run of part B starts after 14:30, to leave time for parts C and D.
- **Outcome:** *killed* (`oom_kill` in `memory.events`), *finished*, *refused to load* (the server ends by itself while loading), or *too slow* (stopped 6 minutes after the start). A kill or a slow run is a result, not an invalid run.
- **Recorded:** peak cgroup memory, peak program memory, short and long tokens per second, major page faults, and whether the generated tokens equal those of the run without a limit in the same mode. The peak cgroup memory includes file pages, so it reaches almost any limit.
- **Normal speed** means at least 90% of the run without a limit (mean of the short and long ratios).

**What the source and earlier Linux visits say.** Program memory with mapping off is the file size plus 164.6 MB (only Q4_K blocks) or 166.8 MB (with Q5_K or Q6_K blocks). It cannot be dropped without swap. With mapping on, only the repacked copy of the Q4_K blocks and the same 164.6 or 166.8 MB are program memory. Of the file, the output matrix and all blocks that are not Q4_K are read for every token. The original pages of the Q4_K blocks and the token embedding can be dropped. About 19.5 MB of program files is added in both modes.

| File | Mapping | Program memory (MB) | File pages in use (MB) | Needed for normal speed (MB) | Predicted: killed at | Predicted: slower or too slow at | Predicted: normal speed from |
|---|---|---|---|---|---|---|---|
| Uniform Q4_K | off | 1,404.0 | 19.5 | 1,423.5 | 1,400 and below | | 1,500 |
| Uniform Q5_K | off | 1,570.0 | 19.5 | 1,589.5 | 1,500 and below | | 1,600 |
| B-2026121603 | off | 1,470.6 | 19.5 | 1,490.1 | 1,400 and below | | 1,500 |
| A-2026121603 | off | 1,675.7 | 19.5 | 1,695.2 | 1,600 and below | | 1,700 |
| Uniform Q4_K | on | 901.6 | 268.0 | 1,169.6 | never | never | 1,200 |
| Uniform Q5_K | on | 166.8 | 1,168.8 | 1,335.6 | never | 1,300 and below | 1,400 |
| B-2026121603 | on | 614.3 | 621.9 | 1,236.2 | never | 1,200 | 1,300 |
| A-2026121603 | on | 166.8 | 1,274.4 | 1,441.3 | never | 1,400 and below | 1,500 |

One prediction per file, mode and limit is in `part_b_predictions.csv`. Three are close calls: Q4_K off at 1,400 (4 MB short), A off at 1,700 (5 MB to spare) and B off at 1,500 (10 MB to spare). All finished runs are expected to give the same tokens as the run without a limit.

**Limits to state:** the overhead is lower on Linux than on Windows, so these limits must not be compared directly with our Windows caps. This is Linux inside WSL on one laptop. It does not show what Windows does when memory runs short.

## Part C. Memory mapping on two more models

Code: `tools/last_mapping.py`. Windows, build b12900, `--load-mode mmap`, 8 threads, context 1,280, one slot, the usual ten requests. Uniform Q4_K, Q5_K, Q6_K and Q8_0 of Llama-3.2-1B-Instruct and Qwen2.5-3B-Instruct, the files already on disk. Two visits each, in two rounds with different fixed random orders.

- **Is the embedding also the output matrix?** Read from the files: **yes for Llama** (no `output.weight`), **no for Qwen 3B**. So the Llama embedding is read in full for every token, and mapping should not save its 279.1 MB. For Qwen 3B, 330.6 MB should not be read.
- **Rule:** peak = peak without mapping - embedding, if it is separate + repacked copy of the Q4_K blocks. The peak without mapping comes from the frozen formula, with the base of 100.41 MB for Llama.
- **A prediction holds** if the mean of the two visits is within 12 MB.
- **Free RAM needed to start:** the predicted peak plus 1.25 GB. The usual rule of 1.6 file sizes asks for more than any of these files needs.

| File | Peak without mapping, formula (MB) | Embedding not read (MB) | Repacked copy (MB) | Predicted peak (MB) |
|---|---|---|---|---|
| Llama Q4_K | 1,048.7 | 0 | 547.4 | **1,596.1** |
| Llama Q5_K | 1,174.0 | 0 | 0 | 1,174.0 |
| Llama Q6_K | 1,303.2 | 0 | 0 | 1,303.2 |
| Llama Q8_0 | 1,535.3 | 0 | 0 | 1,535.3 |
| Qwen 3B Q4_K | 2,447.9 | 330.6 | 1,560.7 | **3,678.0** |
| Qwen 3B Q5_K | 2,798.4 | 330.6 | 0 | 2,467.8 |
| Qwen 3B Q6_K | 3,166.9 | 330.6 | 0 | 2,836.3 |
| Qwen 3B Q8_0 | 3,835.2 | 330.6 | 0 | 3,504.6 |

**Q4_K is expected to have the highest peak of the four for both models**, although it is the smallest file.

## Part D. Accuracy on more items

Code: `tools/last_items.py` (lists all items and counts tokens), `tools/last_accuracy.py`. Items, hashes and rows are in `part_d_items.json`.

- **Items:** all 1,838 of PIQA validation, all 570 of ARC-Easy validation (the split used before), and 1,500 of HellaSwag validation: the 256 used before and 1,244 drawn at random from the other 9,786 (seed 20261227). No item had to be left out: all fit the scorer's window of 512 tokens.
- **Why 1,500:** earlier runs took about 0.26 s per PIQA item, 0.24 s per ARC-Easy item and 0.78 s per HellaSwag item. That gives about 30 minutes per file and 2.5 hours for five files. The number was fixed before any score was read.
- **Prompts and scoring** are the same as before (`cpu_quality.item`, `llama-perplexity --multiple-choice`, five parallel sequences for ARC-Easy). The items are scored in pieces of at most 500. The scorer puts several items into one batch, so a few old items may be scored in other company than before.
- **Files, in this order, stopping only between files:** Q5_K_M with the matrix; our exact matched map of draw 2026121603; uniform Q5_K with the matrix and the formats of Q5_K_M; uniform Q4_K without a matrix; our 1,500 MB file of draw 2026121603. Missing files are rebuilt with their recorded command and must match their SHA-256.
- **Tests:** our map against Q5_K_M, our map against uniform Q5_K, and our 1,500 MB file against uniform Q4_K, on all three tasks. Paired bootstrap over items, 10,000 resamples, seed 20261227, two-sided, Holm over all finished tests.
- **Smallest detectable difference:** 2.80 standard errors of the paired difference (80% power at 5%), and 3.62 standard errors for the first step of Holm over nine tests.

**Predictions:** no significant difference between Q5_K_M, our map and uniform Q5_K on any task. Our 1,500 MB file against uniform Q4_K: no significant difference either, although its perplexity is clearly lower. **This is not an independent repeat**, because the old 256 items per task are part of the new set.

## Changes to the timing, 27 December, 14:32

Decided by the user while Part B was running, after interim results of its first round had been shown. **Only stop times change. Files, limits, items, run counts, analysis and predictions stay as committed.**

- **Part B (about 13:10):** finish all 104 planned runs. The script stopped at 14:30 after 80 valid runs, because Windows reported a loss of mains power at 13:57 and the runner waited for it. The other 24 planned runs follow now, in the committed order.
- **Part D (shortly after):** finish all five files, even after 18:00. The code now uses 06:00 on 28 December as a technical limit.
- **Part C** still starts nothing after 17:49.

## Rerun of the Llama visits of Part C, 27 December, after the first try failed

All 8 Llama visits and their 8 retries failed before a server was started, because the runner looked in this folder for the saved record of the files. The rule of one retry was used up. **The user approved one more try** after being told this. Only the lookup is fixed. Files, settings, order, predictions and the limit of 12 MB stay as committed. The failures are kept in `visits-part-c.json`, and the new visits go to `visits-part-c-rerun.json`. They run between two files of Part D, so that nothing overlaps.
