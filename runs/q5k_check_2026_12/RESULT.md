# Result: uniform Q5_K against the penalty files

## Summary

**The large headroom gain does not hold when uniform Q5_K is allowed.** Measured side by side, the hard policy leaves **3.592 MB** more headroom than the penalty policy (SD 2.923, range 0.791 to 8.036). The paper reports 24.591 MB. The new mean is below the project's 5 MB practical threshold, and only 2 of 7 draws reach 5 MB.

This agrees with the audit's estimate of 3.685 MB from saved peaks. Most of the published gain therefore comes from the rule that skipped uniform maps, which sent five draws to a file about 30 MB smaller.

One advantage remains. The policy files fit the 1,600 MB cap in all 14 visits (7 of 7 draws). The penalty files fit in 8 of 14 visits (4 of 7 draws). The misses were small, 0.4 to 5.4 MB over the cap. Q5_K was also bound to do well here, because the cap was originally rounded up from its own measured peak.

Decode speed was about the same: the policy files were 1.1% slower on short prompts and 0.5% slower on long ones, well under the project's 5% threshold.

The memory formula assumed 190.8 MB on top of the file size. Every file here needed about 194 MB, matching the pilot's Q5_K value of 194.3 MB.

This is a post-hoc check prompted by the audit, not a prespecified test. All 28 planned visits were valid, with no retries and no extra visits.

MB means 1,000,000 bytes. The plan is in `PLAN.md`, committed as `ae7f7f7` before the first visit.

## Peak memory by draw

The difference is the penalty file's mean peak minus the policy file's mean peak, so a positive value favours the policy file.

| Draw | Policy file | Policy mean peak (MB) | Penalty mean peak (MB) | New difference (MB) | Audit estimate (MB) | Paper's original (MB) | File-size difference (MB) |
|---|---|---|---|---|---|---|---|
| 2026121603 | Q5_K | 1597.401 | 1599.592 | **2.191** | 2.331 | 32.023 | 2.193 |
| 2026121604 | original mixed file | 1597.770 | 1599.316 | **1.546** | 1.640 | 1.640 | 1.462 |
| 2026121605 | Q5_K | 1597.430 | 1599.642 | **2.212** | 2.542 | 31.545 | 2.559 |
| 2026121606 | Q5_K | 1597.256 | 1604.735 | **7.479** | 7.842 | 36.993 | 7.311 |
| 2026121607 | original mixed file | 1598.355 | 1599.146 | **0.791** | 0.985 | 0.985 | 1.097 |
| 2026121609 | Q5_K | 1597.690 | 1600.578 | **2.888** | 3.117 | 32.365 | 2.925 |
| 2026121610 | Q5_K | 1597.180 | 1605.216 | **8.036** | 7.338 | 36.588 | 7.677 |
| **Mean ± SD** | | | | **3.592 ± 2.923** | 3.685 ± 2.756 | 24.591 ± 16.051 | 3.603 ± 2.731 |
| **Range** | | | | **0.791 to 8.036** | 0.985 to 7.842 | 0.985 to 36.993 | 1.097 to 7.677 |

The last column was added after seeing the results. It suggests that nearly all of the remaining gain is simply the difference in file size.

The exact two-sided Wilcoxon p is 0.015625, the smallest value possible with seven draws. **Five of the seven draws use the same Q5_K file, so they are not seven independent models.** The small p says that the direction was consistent. It does not make a 3.6 MB gain useful.

## Cap and speed

| | Policy files | Penalty files |
|---|---|---|
| Visits within 1,600 MB | 14 of 14 | 8 of 14 |
| Draws with both visits within 1,600 MB | 7 of 7 | 4 of 7 |
| Decode speed, short prompts (tokens/s) | 18.33 | 18.54 |
| Decode speed, long prompts (tokens/s) | 17.10 | 17.18 |

The draws that missed the cap were 2026121606, 2026121609 and 2026121610, the same three as in the original runs. Part of the short-prompt gap comes from the very first visit, which was the slowest (17.32 tokens/s).

## Peak minus file size

| File | Visits | File size (bytes) | Mean overhead (MB) | Range (MB) | Minus assumed 190.827 | Minus pilot 194.334 |
|---|---|---|---|---|---|---|
| q5_k | 10 | 1,403,208,736 | 194.183 | 193.863 to 194.604 | +3.355 | -0.151 |
| penalty-2026121603 | 2 | 1,405,402,144 | 194.190 | 193.979 to 194.401 | +3.363 | -0.143 |
| penalty-2026121604 | 2 | 1,405,036,576 | 194.279 | 194.263 to 194.296 | +3.452 | -0.054 |
| mixed-2026121604 | 2 | 1,403,574,304 | 194.195 | 194.165 to 194.226 | +3.368 | -0.138 |
| penalty-2026121605 | 2 | 1,405,767,712 | 193.874 | 193.802 to 193.946 | +3.046 | -0.460 |
| penalty-2026121606 | 2 | 1,410,520,096 | 194.215 | 194.039 to 194.391 | +3.387 | -0.119 |
| mixed-2026121607 | 2 | 1,403,939,872 | 194.416 | 194.348 to 194.483 | +3.588 | +0.082 |
| penalty-2026121607 | 2 | 1,405,036,576 | 194.109 | 194.042 to 194.177 | +3.282 | -0.224 |
| penalty-2026121609 | 2 | 1,406,133,280 | 194.444 | 194.313 to 194.575 | +3.617 | +0.111 |
| penalty-2026121610 | 2 | 1,410,885,664 | 194.331 | 194.169 to 194.492 | +3.503 | -0.003 |

Across all 28 visits the overhead ran from 193.802 to 194.604 MB. The assumed value was too low by about 3 to 3.6 MB for every file.

## Every visit

| No. | Draw | File | Peak (bytes) | Within cap | Peak commit (bytes) | Free RAM at launch (GB) | Short (tok/s) | Long (tok/s) |
|---|---|---|---|---|---|---|---|---|
| 1 | 2026121603 | policy | 1,597,542,400 | yes | 1,655,242,752 | 4.65 | 17.32 | 16.78 |
| 2 | 2026121603 | penalty | 1,599,381,504 | yes | 1,657,286,656 | 5.06 | 18.54 | 17.26 |
| 3 | 2026121603 | penalty | 1,599,803,392 | yes | 1,657,573,376 | 5.33 | 18.48 | 17.22 |
| 4 | 2026121603 | policy | 1,597,259,776 | yes | 1,654,947,840 | 5.55 | 18.48 | 17.10 |
| 5 | 2026121604 | penalty | 1,599,299,584 | yes | 1,657,139,200 | 5.59 | 18.62 | 17.07 |
| 6 | 2026121604 | policy | 1,597,800,448 | yes | 1,655,672,832 | 5.67 | 18.44 | 17.05 |
| 7 | 2026121604 | policy | 1,597,739,008 | yes | 1,655,640,064 | 5.64 | 18.48 | 17.22 |
| 8 | 2026121604 | penalty | 1,599,332,352 | yes | 1,657,147,392 | 6.37 | 18.50 | 17.07 |
| 9 | 2026121605 | policy | 1,597,669,376 | yes | 1,655,189,504 | 6.16 | 18.09 | 17.06 |
| 10 | 2026121605 | penalty | 1,599,713,280 | yes | 1,657,606,144 | 6.07 | 18.49 | 17.13 |
| 11 | 2026121605 | penalty | 1,599,569,920 | yes | 1,657,610,240 | 6.07 | 18.54 | 16.88 |
| 12 | 2026121605 | policy | 1,597,190,144 | yes | 1,655,185,408 | 6.01 | 18.29 | 17.13 |
| 13 | 2026121606 | penalty | 1,604,558,848 | **no** | 1,662,443,520 | 6.04 | 18.47 | 17.24 |
| 14 | 2026121606 | policy | 1,597,292,544 | yes | 1,654,808,576 | 6.09 | 18.31 | 17.12 |
| 15 | 2026121606 | policy | 1,597,218,816 | yes | 1,655,046,144 | 5.92 | 18.46 | 17.12 |
| 16 | 2026121606 | penalty | 1,604,911,104 | **no** | 1,662,652,416 | 5.87 | 18.54 | 17.18 |
| 17 | 2026121607 | policy | 1,598,287,872 | yes | 1,656,008,704 | 6.08 | 18.50 | 17.10 |
| 18 | 2026121607 | penalty | 1,599,213,568 | yes | 1,657,081,856 | 6.17 | 18.52 | 17.19 |
| 19 | 2026121607 | penalty | 1,599,078,400 | yes | 1,656,934,400 | 6.19 | 18.66 | 17.31 |
| 20 | 2026121607 | policy | 1,598,423,040 | yes | 1,655,980,032 | 6.18 | 18.52 | 17.13 |
| 21 | 2026121609 | penalty | 1,600,708,608 | **no** | 1,658,286,080 | 6.13 | 18.54 | 17.29 |
| 22 | 2026121609 | policy | 1,597,566,976 | yes | 1,655,123,968 | 6.09 | 18.38 | 17.16 |
| 23 | 2026121609 | policy | 1,597,812,736 | yes | 1,655,398,400 | 6.07 | 18.42 | 17.16 |
| 24 | 2026121609 | penalty | 1,600,446,464 | **no** | 1,658,269,696 | 6.06 | 18.70 | 17.30 |
| 25 | 2026121610 | policy | 1,597,071,360 | yes | 1,654,992,896 | 6.05 | 18.59 | 17.22 |
| 26 | 2026121610 | penalty | 1,605,378,048 | **no** | 1,663,045,632 | 5.98 | 18.54 | 17.22 |
| 27 | 2026121610 | penalty | 1,605,054,464 | **no** | 1,662,980,096 | 5.94 | 18.45 | 17.20 |
| 28 | 2026121610 | policy | 1,597,288,448 | yes | 1,655,107,584 | 5.80 | 18.32 | 17.07 |

`visits.csv` has the same rows with more columns. Raw receipts are in `raw/visits/`.

## What went wrong

- **During the visits:** nothing. There were no invalid visits, power losses or sleep events. No peak was unusually low.
- **Before the visits:** the first power check showed the charger offline. It then stayed online for 40 seconds of checks before the start. The battery was at about 17% and charging.
- **Preparation:** nine of the ten files no longer existed and were rebuilt. All matched their recorded SHA-256. The first attempt to hash `runs/raw/` stopped on a path longer than 260 characters, and the second covered all 26,469 files.

## Limits

- One laptop, one model and one session, with two visits per file per draw.
- The audit had already estimated the answer, so this confirms an estimate rather than testing a blind prediction.
- This check measured memory and speed only. It did not measure quality.
