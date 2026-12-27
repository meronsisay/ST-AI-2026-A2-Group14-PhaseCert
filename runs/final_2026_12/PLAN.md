# Plan: final experiments before submission

Written on 25 December 2026, before any scoring or visit in this check. MB means 1,000,000 bytes. "Overhead" means peak working set minus file size. All measurements stop at 12:00 local time (UTC+3) on 26 December. Anything unfinished then is reported as not run.

## Known before this plan

- All results in `runs/reframe_2026_12/RESULT.md` and `audit_2026_12/followup/RESULT.md`. In particular, Q5_K_M with an importance matrix beat our 1,500 MB models on WikiText-2, and the Q5_K minus Q4_K overhead gap at eight threads was 2.96 to 3.46 MB.
- The group B maps and the DE results below. They use saved tables and no model, and were computed before this plan.
- One file each of groups A, B and C was built, checked, renamed and deleted as a rehearsal. None was scored or measured.

## Fixed conditions

- Build (llama.cpp b12900), workload, server settings, peak reading, retry rule and scoring are those of `runs/reframe_2026_12/`. `tools/final_runs.py` calls the functions in `tools/reframe.py`. Only Experiment 2 changes the thread count.
- One fresh process per visit, on AC power, with at least 3 GB of free RAM.
- Every step runs alone, so nothing is built, scored or downloaded during a visit.
- The importance matrix is the one used for the existing Q5_K_M file: `draw-activation.gguf`, SHA-256 `019c5163cafd1ee7e4762860edd766c913394fcfac846d8475640708f10715e4`, from 20 WikiText-2 TRAIN windows of draw 2026121603. Its hash is checked before every build.
- No validation text is used for a matrix, a map or a choice. The reserved test data stays sealed.
- The runner refuses to start unless this plan, `maps.json`, `final_runs.py`, `final_maps.py` and `reframe.py` are committed unchanged.
- Every run is kept, including failures. Nothing is added or dropped after results are seen.

## Experiment 1. A fair comparison with Q5_K_M

| Group | Files | Block formats | Embedding / output | File size (bytes) |
|---|---|---|---|---|
| A | 6 for seven draws (2026121606 and 2026121609 share one) | Our saved 1,500 MB maps | Q8_0 / Q8_0 | 1,303,774,464 |
| B | 7, one per draw, all different | 24 Q5_K and 4 Q6_K, placed by the exact solver | Q5_K / Q6_K | 1,284,032,256 |
| C | 1 | All Q5_K | Q5_K / Q6_K | 1,259,173,632 |
| Q5_K_M | 1, existing | llama.cpp's own mixture | Q5_K / Q6_K, read from the file | 1,285,494,528 |

All use the same FP16 source and the same matrix. Sizes come from the rehearsal. Every file of a group has the same size.

**Group B.** The limit is the exact size of the Q5_K_M file. The fixed bytes (358,414,080) are that file minus its 196 block matrices, so they include its metadata. Each draw's saved KL table was solved by dynamic programming and confirmed by MILP with the same map and a zero gap. No map is uniform. Each is 1,462,272 bytes below the limit, which is less than the cost of one more upgrade. The existing DE found the exact optimum in 30 of 30 seeds for all seven draws. Details are in `maps.json`.

**Limit of group B.** The KL tables were measured without a matrix and with Q8_0 embedding and output, so they may not fit these files perfectly.

**What to expect.** The tables put group B only 0.0015 to 0.0022 below uniform Q5_K in KL, roughly 0.2% in perplexity. Earlier comparisons could reliably detect about 0.3 to 0.75%. The main test may therefore be unable to detect a difference of the size the tables suggest. No direction is predicted, and all tests are two-sided.

**Runs.** 14 new files are built. Each is scored on the full expanded panel: 22 commands per file, 308 in total. The 14 files and Q5_K_M each get two visits, 30 in total, in the order Q5_K_M, A, B, C and then reversed. All visits come before scoring.

**Memory prediction.** All 15 files contain Q5_K or Q6_K, so each overhead should average 194.0 MB, within 1.5 MB.

**Analysis**

- **Main test:** B against Q5_K_M on WikiText-2 and C4 perplexity, on the expanded panel. B is averaged over the seven draws within each window first. Paired bootstrap, 10,000 resamples, 95% percentile intervals, seed 20261225, Holm correction over these two tests.
- **The same test on spans:** whole spans of four neighbouring windows are resampled (8 per corpus), with its own Holm correction over two tests. Eight spans are few, so this version is rough. Both are reported. B is called better or worse only if both agree, with corrected p < 0.05 in each. If only one does, the result is called suggestive.
- **Secondary:** B against Q5_K_M on the three accuracy tasks; A against Q5_K_M; B against C; Q5_K_M against C; A against the same maps without a matrix (needs Experiment 3). Holm correction covers the endpoints within each comparison.
- A duplicate map counts once per draw. A difference that is not significant does not show that two files are equal, so the interval is always given.

**If time allows.** If Experiments 1 to 3 all finish without a gap by 10:00 on 26 December, the seven saved 1,600 MB maps are built with the matrix and Q8_0 embedding and output, and scored on the expanded panel. They get no visits. They are compared with Q5_K_M, with the same maps without a matrix, and with saved uniform Q5_K. The runner applies this rule by itself, once.

## Experiment 2. Does the extra memory follow the thread count?

**Source check.** `tiled.cpp` reserves 512 KiB per thread, and the work buffer grows with the thread count as described. The requested predictions are therefore kept. Two details matter:

- Only pages that are written count towards the working set. A simulation of the source gives written gaps of 1.5, 3.0 and 6.7 MB at 4, 8 and 16 threads. It gives 2.98 MB at eight threads, against 2.96 MB measured in A1. All are within 0.8 MB of the table below.
- Committed memory counts the whole reservation, so its gap should follow the thread count more exactly. This is a secondary prediction. At eight threads the saved commit gap was 4.47 MB, so that row is not blind.

| Threads | Working-set gap if this is the cause (main) | If it is not | Commit gap if this is the cause (secondary) |
|---|---|---|---|
| 4 | 1.7 MB | 3.3 MB | 2.1 MB |
| 8 | 3.3 MB | 3.3 MB | 4.2 MB |
| 16 | 6.6 MB | 3.3 MB | 8.4 MB |

- **Runs:** uniform Q4_K and Q5_K, three visits each at each thread count, 18 in total. Thread counts rotate between rounds, and the first format alternates.
- Generation and batch threads are equal. Both are read back from the server log, and a visit whose log disagrees is invalid.
- A prediction holds if the gap between the two means is within 0.8 MB. The cause is supported only if the 4-thread and 16-thread predictions both hold. The 8-thread row cannot separate the two explanations.
- The overhead of each file is also reported, because other buffers may change with the thread count.

## Experiment 3. Missing scores

- The 13 distinct saved mixed files at 1,500 MB (6) and 1,700 MB (7) are scored on the added half of the panel: the 143 commands in `audit_2026_12/followup/p1_missing_expanded_scores.csv`.
- Each file is rebuilt, checked against its recorded SHA-256, scored, and then deleted to save disk space.
- Expanded-panel tests, with the same bootstrap and Holm correction over five endpoints: mixed 1,500 against uniform Q4_K, mixed 1,700 against uniform Q5_K, and both against all six llama.cpp files. The first two are also repeated on spans.
- The table of lowest perplexity under each cap is recalculated.

## Experiment 4. Optional, 26 December, only after Experiments 1 to 3

- **Linux:** 12 visits in the installed WSL Ubuntu, with the Linux build of b12900: uniform Q4_K, Q5_K, Q6_K and Q8_0, three each, interleaved, reading `VmHWM`. Prediction: Q8_0 minus Q4_K is 0 MB, and Q5_K and Q6_K minus Q4_K are 3.3 MB, each within 1.5 MB. The CPU code path is recorded. The code and exact order will be committed before the first visit. It needs a download that the user must approve.
- **Llama-3.2-1B-Instruct: skipped.** Its FP16 file is 2.48 GB. At the 110 to 125 KB/s measured on 25 December it would take about 6 hours, and the limit is one hour.

## Not done, by decision

No Differential Evolution on measured KL, no other runtimes, and no 7B or 8B models.
