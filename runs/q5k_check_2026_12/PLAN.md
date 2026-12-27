# Plan: uniform Q5_K against the penalty files

Written on 24 December 2026, before any visit in this check.

**This is a post-hoc check prompted by the audit in `audit_2026_12/`. It is not a prespecified test.** The audit had already estimated the answer from saved peaks, so the direction and rough size of the result were known when this plan was written.

## Question

At the 1,600 MB cap, the "skip uniform maps" rule rejected uniform Q5_K in five of seven draws. How much headroom does the hard policy gain over the penalty policy if Q5_K is allowed, when both files are measured side by side?

MB means 1,000,000 bytes.

## Files compared

A is the file the hard policy would return with uniform maps allowed. B is that draw's penalty file. All maps are counts of Q4_K/Q5_K/Q6_K/Q8_0 blocks.

| Draw | A | B | Order |
|---|---|---|---|
| 2026121603 | Q5_K | penalty 6/16/6/0 | ABBA |
| 2026121604 | original mixed file 1/26/1/0 | penalty 8/14/5/1 | BAAB |
| 2026121605 | Q5_K | penalty 7/14/7/0 | ABBA |
| 2026121606 | Q5_K | penalty 6/17/4/1 | BAAB |
| 2026121607 | original mixed file 2/24/2/0 | penalty 8/14/5/1 | ABBA |
| 2026121609 | Q5_K | penalty 8/12/8/0 | BAAB |
| 2026121610 | Q5_K | penalty 7/15/5/1 | ABBA |

The five Q5_K entries are the same file. Every file must match its recorded SHA-256. `files.json` lists the ten hashes and where each file came from.

## Visits

- Two fresh-process visits per file per draw, 28 in total, in the order above.
- Same llama.cpp build (b12900), workload, server settings and peak reading (Windows `PeakWorkingSetSize` after exit) as the original final visits. The visits use the original `checked_visit` function.
- `tools/q5k_check.py` sets the order and the output folder. It refuses to start unless this plan, `files.json` and the script are committed unchanged.
- AC power is required. Each launch needs at least 3 GB of available RAM and 4 GB of free disk, as in the original runs.

## Results to report

**Main result.** For each draw, mean peak of B minus mean peak of A, in MB. A positive value means that A leaves more headroom. Report the seven values, their mean, SD and range, and whether the mean reaches the project's 5 MB practical threshold. Also report how many draws reach 5 MB.

**Secondary.** Number of visits and draws within 1,600,000,000 bytes for A and B (a draw counts only if both visits fit), and decode speed for short and long prompts.

**Overhead.** For each file, peak minus file size, compared with the assumed 190,827,488 bytes and the pilot's Q5_K value of 194,333,664 bytes.

The exact Wilcoxon p may be given. If so, the report must say that five of the seven draws use the same Q5_K file, so they are not seven independent models, and that a small p does not make a small gain useful.

## Rules fixed in advance

- An invalid visit is retried once under the existing rule. A visit that fails twice stays in the record as failed.
- No visit is added after results are seen, and no valid visit is dropped. This includes unusually low peaks, which the audit found in four earlier visits.
- Peak commit and available RAM at launch are recorded for every visit, to help interpret any such low peak.
- If a draw lacks two valid visits for either file, its difference is reported as missing.
- If the run pauses because of power or low RAM, it resumes at the next unfinished visit, and the pause is reported.
- The result is reported whichever way it goes.
