# PhaseCert-DE audit

Audit date: 24 December 2026. Investigation only: no model was run, packed or downloaded, and no existing file was changed.

Evidence labels: **[code]** confirmed from code, **[data]** recomputed from saved data, **[new]** new exploratory run on saved sensitivity tables, **[inferred]** my reasoning from the evidence, **[unverified]** could not verify. MB means 1,000,000 bytes. Map counts are Q4_K/Q5_K/Q6_K/Q8_0. `M/` means `runs/manifests/` and `src/` means `src/phasecert/`.

## One-page summary

**The headline gain does not survive.** In 5 of 7 draws, the hard arm's first proposal was uniform Q5_K. A rule skipped it because it was not mixed, and the arm fell to a slot 33.6 MB smaller. If Q5_K had been allowed, the gain falls from 24.591 MB to **3.685 MB** (SD 2.756). That is below the project's own 5 MB threshold. The p-value stays at 0.015625, because all seven differences are still positive. This is a post-hoc calculation.

**What is solid**
- The bookkeeping is very good. The primary test, both kinds of McNemar test, and all four registered Holm families reproduce with zero mismatches.
- The DE is really written from scratch and matches Eq. 1 and 2. I found no algorithmic difference.
- The accepted files really did fit. All 63 repeat deployments passed.
- The additive KL prediction is decent: within -4% to +11% of measured KL. It ranked the DE map above the activation map correctly in 10 of 10 draws.

**What is weak**
- **DE is not needed for this objective.** All blocks have the same byte costs, so exact dynamic programming takes about 30 ms and MILP about 10 ms. One greedy pass from all-Q8_0 finds the optimum in 7/7 draws at the study cap, in about 2 ms.
- **The repair step does most of the work.** Without repair, DE found the optimum in 0 of 210 runs at every cap tested.
- **The penalty baseline is weak.** It has no repair and its mutation is stuck at 0.85. Its returned maps score 36-47% worse than the optimum of its own objective, and worse than plain Q5_K in all seven draws.
- **The memory check can be replaced by a better constant.** The formula uses 190.8 MB of overhead; every file containing Q5_K or Q6_K needs about 194 MB. The project had already measured 194.3 MB for Q5_K. Using that number would have rejected all seven failing 1,700 MB files without running them.
- **The 1,600 MB cap was rounded up from Q5_K's own measured peak.** So Q5_K was bound to fit, and the paper does not say this.

**What surprised me**
- DE does beat random search at two other caps with equal evaluations: 190 v 141 and 210 v 152 hits out of 210. The "all tie at 210/210" result is specific to the one cap in the paper. Greedy, DP and MILP still beat both.
- The skip effect was visible before the seven draws were collected. Historical draw 2026121202 already showed a 32.2 MB gap for the same reason.
- GPTQ's 7.7 GB is not a loading spike. Memory jumps at the first 1,024-token prompt and stays near 6.5 GB, so it probably reflects our test harness rather than GPTQ.
- **There are no git commits and no remote.** Nothing is backed up by git, and "registered" and "frozen" rest only on local timestamps.

**Recommendation.** Reframe around measured memory with exact allocation, and state the Q5_K result openly. Keep DE as the course's nature-inspired component in one small, fair experiment where the objective is *measured* KL, so MILP cannot solve it directly. Do not promise that DE will win. First commit the repository and make a backup.

## A. Map of the repository

### Modules
| Group | Modules in `src/` | Purpose |
|---|---|---|
| Search core | `allocation_objective`, `discrete_de`, `solver` | Integer objective; DE, random search and repair; HiGHS MILP |
| Packing and running | `pack`, `calibration_cache`, `runtime`, `m3_stream`, `m2_windows`, `config`, `manifest` | Quantize and verify GGUF; rebuild by byte ranges; launch tools; Windows peak memory; provenance |
| Calibration | `cpu_calibration*`, `calibration_cost`, `cpu_activation`, `quality`, `cpu_study_batch` | TRAIN draws, KL profiles, activation control |
| Main study | `cpu_prospective_plan`, `cpu_prospective`, `cpu_prospective_analysis`, `cpu_corrective*`, `cpu_calibration_finish` | Seven draws; penalty v hard; tests |
| Later studies | `cpu_budget_*`, `cpu_memory_robustness*`, `cpu_q5_*`, `cpu_extension*`, `cpu_final_extension*`, `cpu_gptq_completion*`, `cpu_night1_*` | Other caps, 63 repeats, Q5_K audits, Option A panel, GPTQ |
| Historical | `m1`, `m2*`, `m3*`, `block_*`, `p6_*`, `bench`, `certify`, `repair`, `finalize`, `ram_pilot`, `cpu_feasibility*`, `cpu_repair_smoke`, `cpu_de_*`, `cpu_study*` | Earlier milestones and pilots, several still imported |

`src/repair.py` is an old measured-latency repair. The DE's byte repair is `discrete_de.repair` ([code] `src/discrete_de.py:61`).

### Commands behind the paper's tables and figures
All run as `python -B -m phasecert.<module>`. Sources: `paper/publication-evidence.md` and the module entry points. Most of these write to `runs/`, so I did not run them.

| Output | Command | Saved source |
|---|---|---|
| Tables 4-5 | `cpu_gptq_completion` | `M/cpu-gptq-completion-v1-results.json` |
| Tables 6, 7, 8 | `cpu_prospective run --night N`, then `analyze` | `M/cpu-de-prospective-analysis.json` |
| Table 9 | `cpu_budget_study run`, then `report` | `M/cpu-de-budget-v1-results.json` |
| Robustness, S9 | `cpu_memory_robustness` | `M/cpu-de-memory-robustness-v1-results.json` |
| Table S11 | `cpu_q5_surrogate_audit` | `M/cpu-de-q5-surrogate-audit-v1-results.json` |
| Tables 1-2, Figure 1 | None: taken from the literature review | `paper/literature-comparison.md` |
| Figures 2-3 | **No generating script found** in `src/` or `tools/` | `paper/*.svg` |

The README does not mention the budget, robustness, Q5_K, extension or GPTQ-completion commands.

### Saved data
| Data | Status |
|---|---|
| 588 sensitivity profiles | Present: 84 x 7, `M/cpu-de-prospective-seed-*.json`, `draw_profiles`, `draw_losses` |
| 840 optimizer runs | Present: 840 traces, all reread, `runs/raw/cpu-de-prospective/*/optimizer/` |
| 7 exact references | Present: `milp.json` beside the traces |
| 28 final peaks at 1,600 MB | Present: `visits` in the seven draw manifests |
| PIQA, HellaSwag, ARC-Easy per-item results | Right/wrong per item, present in score receipts. Per-choice scores are not decoded. |
| WikiText-2 and C4 per-window losses | Only the *cumulative* PPL after each window, 4 decimals. Window losses can be derived approximately. |
| Competitive GGUF files | All 14 evicted to save disk. Recipes and hashes remain. |

### What a stranger could reproduce
- There is **no remote and no commit**; every project file is untracked [data: `git log`, `git status`]. A clean checkout today contains nothing.
- If committed as is, `.gitignore:7` excludes `runs/raw/`. Manifests (about 38 MB) and evidence would be included. A stranger could then redo B, most of C, D and the primary test.
- They would lack the 840 traces, server logs, per-item scores and GGUF files. `cpu-de-prospective` alone is 11 GB of raw data.
- Manifests contain absolute paths with a Windows username. Remove these before publishing.
- The git folder belongs to another local account, so plain `git` commands fail here. I used a one-off exception and did not change your settings.

## B. Where the 25 MB comes from

**Your hypothesis is confirmed.** [data] `audit_2026_12/b_headroom.py`; sources `M/cpu-de-prospective-seed-<draw>.json`, keys `proposals`, `competitive`, `visits`.

### Hard arm: every slot
| draw | slot | q4 q5 q6 q8 | file bytes | file cap | status | screened peak | returned |
|---|---|---|---|---|---|---|---|
| 2026121603 | 1 | 0/28/0/0 | 1,403,208,736 | 1,409,172,512 | skipped: uniform map |  | False |
| 2026121603 | 2 | 5/23/0/0 | 1,373,963,296 | 1,375,618,080 | screened: accepted | 1,568,174,080 | True |
| 2026121603 | 3 | 11/17/0/0 | 1,338,868,768 | 1,342,063,648 | not reached |  | False |
| 2026121604 | 1 | 1/26/1/0 | 1,403,574,304 | 1,409,172,512 | screened: accepted | 1,597,767,680 | True |
| 2026121604 | 2 | 5/23/0/0 | 1,373,963,296 | 1,375,618,080 | not reached |  | False |
| 2026121604 | 3 | 11/17/0/0 | 1,338,868,768 | 1,342,063,648 | not reached |  | False |
| 2026121605 | 1 | 0/28/0/0 | 1,403,208,736 | 1,409,172,512 | skipped: uniform map |  | False |
| 2026121605 | 2 | 5/23/0/0 | 1,373,963,296 | 1,375,618,080 | screened: accepted | 1,567,993,856 | True |
| 2026121605 | 3 | 11/17/0/0 | 1,338,868,768 | 1,342,063,648 | not reached |  | False |
| 2026121606 | 1 | 0/28/0/0 | 1,403,208,736 | 1,409,172,512 | skipped: uniform map |  | False |
| 2026121606 | 2 | 5/23/0/0 | 1,373,963,296 | 1,375,618,080 | screened: accepted | 1,568,153,600 | True |
| 2026121606 | 3 | 11/17/0/0 | 1,338,868,768 | 1,342,063,648 | not reached |  | False |
| 2026121607 | 1 | 2/24/2/0 | 1,403,939,872 | 1,409,172,512 | screened: accepted | 1,598,361,600 | True |
| 2026121607 | 2 | 5/23/0/0 | 1,373,963,296 | 1,375,618,080 | not reached |  | False |
| 2026121607 | 3 | 11/17/0/0 | 1,338,868,768 | 1,342,063,648 | not reached |  | False |
| 2026121609 | 1 | 0/28/0/0 | 1,403,208,736 | 1,409,172,512 | skipped: uniform map |  | False |
| 2026121609 | 2 | 5/23/0/0 | 1,373,963,296 | 1,375,618,080 | screened: accepted | 1,567,248,384 | True |
| 2026121609 | 3 | 11/17/0/0 | 1,338,868,768 | 1,342,063,648 | not reached |  | False |
| 2026121610 | 1 | 0/28/0/0 | 1,403,208,736 | 1,409,172,512 | skipped: uniform map |  | False |
| 2026121610 | 2 | 5/23/0/0 | 1,373,963,296 | 1,375,618,080 | screened: accepted | 1,567,686,656 | True |
| 2026121610 | 3 | 11/17/0/0 | 1,338,868,768 | 1,342,063,648 | not reached |  | False |

### Penalty arm: three proposals each
| draw | seed | q4 q5 q6 q8 | file bytes | penalised objective | returned |
|---|---|---|---|---|---|
| 2026121603 | 1 | 8/12/8/0 | 1,406,133,280 | 59,330,486 | False |
| 2026121603 | 2 | 6/16/6/0 | 1,405,402,144 | 52,385,160 | True |
| 2026121603 | 3 | 8/12/8/0 | 1,406,133,280 | 60,067,647 | False |
| 2026121604 | 1 | 8/13/6/1 | 1,411,251,232 | 44,735,601 | False |
| 2026121604 | 2 | 8/14/5/1 | 1,405,036,576 | 42,484,775 | True |
| 2026121604 | 3 | 9/11/8/0 | 1,400,284,192 | 45,025,787 | False |
| 2026121605 | 1 | 7/18/3/0 | 1,380,909,088 | 46,562,846 | False |
| 2026121605 | 2 | 10/9/9/0 | 1,400,649,760 | 47,682,800 | False |
| 2026121605 | 3 | 7/14/7/0 | 1,405,767,712 | 44,131,683 | True |
| 2026121606 | 1 | 10/10/7/1 | 1,405,767,712 | 47,839,623 | False |
| 2026121606 | 2 | 9/14/4/1 | 1,392,972,832 | 47,293,768 | False |
| 2026121606 | 3 | 6/17/4/1 | 1,410,520,096 | 44,200,878 | True |
| 2026121607 | 1 | 8/13/6/1 | 1,411,251,232 | 53,475,253 | False |
| 2026121607 | 2 | 8/14/5/1 | 1,405,036,576 | 51,880,115 | True |
| 2026121607 | 3 | 7/16/4/1 | 1,404,671,008 | 52,190,681 | False |
| 2026121609 | 1 | 8/12/8/0 | 1,406,133,280 | 41,951,561 | True |
| 2026121609 | 2 | 6/18/3/1 | 1,404,305,440 | 45,455,529 | False |
| 2026121609 | 3 | 8/15/4/1 | 1,398,821,920 | 43,629,808 | False |
| 2026121610 | 1 | 9/10/9/0 | 1,406,498,848 | 42,396,990 | False |
| 2026121610 | 2 | 8/14/5/1 | 1,405,036,576 | 42,124,045 | False |
| 2026121610 | 3 | 7/15/5/1 | 1,410,885,664 | 40,659,815 | True |

### Final peaks and the counterfactual
`diff_cf` replaces the hard arm's result with uniform Q5_K in the five skipped draws.

| draw | hard map | hard peak 1 | hard peak 2 | penalty map | penalty peak 1 | penalty peak 2 | diff reported MB | diff cf hard only MB |
|---|---|---|---|---|---|---|---|---|
| 2026121603 | 5/23/0/0 | 1,567,158,272 | 1,567,985,664 | 6/16/6/0 | 1,599,909,888 | 1,599,279,104 | 32.023 | 2.331 |
| 2026121604 | 1/26/1/0 | 1,597,837,312 | 1,597,485,056 | 8/14/5/1 | 1,599,078,400 | 1,599,524,864 | 1.64 | 1.64 |
| 2026121605 | 5/23/0/0 | 1,568,444,416 | 1,568,075,776 | 7/14/7/0 | 1,599,643,648 | 1,599,967,232 | 31.545 | 2.542 |
| 2026121606 | 5/23/0/0 | 1,568,055,296 | 1,568,169,984 | 6/17/4/1 | 1,605,353,472 | 1,604,857,856 | 36.993 | 7.842 |
| 2026121607 | 2/24/2/0 | 1,598,455,808 | 1,598,324,736 | 8/14/5/1 | 1,599,406,080 | 1,599,344,640 | 0.985 | 0.985 |
| 2026121609 | 5/23/0/0 | 1,568,428,032 | 1,567,604,736 | 8/12/8/0 | 1,600,299,008 | 1,600,462,848 | 32.365 | 3.117 |
| 2026121610 | 5/23/0/0 | 1,567,698,944 | 1,568,329,728 | 7/15/5/1 | 1,604,853,760 | 1,604,349,952 | 36.588 | 7.338 |

| | Mean MB | SD | 95% t interval | Wins | Exact Wilcoxon p |
|---|---|---|---|---|---|
| Reported | 24.591 | 16.051 | 9.747 to 39.436 | 7/7 | 0.015625 |
| Q5_K allowed (post hoc) | **3.685** | **2.756** | 1.137 to 6.233 | 7/7 | 0.015625 |

- **This is a post-hoc counterfactual.** It uses the mean of two saved Q5_K visits (1,597.235 and 1,597.293 MB; `M/cpu-de-corrective.json`, `fixed-4-q5_k`, `fixed-5-q5_k`). They were measured the same day the prospective plan was frozen, not interleaved with these draws.
- Using the lowest or highest of all eight saved Q5_K visits (1,596.998 to 1,597.673 MB) moves the mean only between about 3.4 and 3.9 MB.
- No penalty proposal was uniform, so allowing uniform maps in both arms gives the same answer.
- About 85% of the reported gain (20.9 of 24.6 MB) comes from the skip rule.
- The skipped Q5_K was also *better* on DE's own objective: 39.8M v 52.7M in draw 2026121603 (lower is better). The rule traded quality for headroom nobody asked for.

### The skip rule
- **Where:** `src/cpu_corrective.py:214` for this experiment; also `src/cpu_calibration_finish.py:90` and `src/cpu_budget_protocol.py:65-67` [code].
- **Why:** the earliest version says "The proposed mixed selection requires multiple formats" (`src/block_acceptance.py:291`). I found no scientific reason beyond wanting a mixed result.
- **Fixed before the data?** Yes, by local timestamps. The rule was used on 6 December. The corrective plan was frozen on 13 December at 08:14 UTC and the prospective plan at 13:18 UTC. The plan stores the hash of `cpu_corrective.py`, and today's file still matches it. No outside party can confirm this, because there is no git history.
- **But its effect was already known.** Draw 2026121202 had first slot 0/28/0/0, was skipped, and gave a 32.2 MB difference. The other two historical draws gave 1.3 and 2.1 MB (`M/cpu-de-corrective-results.json`).
- **Penalty arm?** Yes, `chosen_soft` drops uniform maps (`src/cpu_corrective.py:58-60`). It never triggered here, and that arm has no smaller fallback slot, so the rule only moved the hard arm.

### The penalty baseline is under-optimized
[new] `b_penalty_exact.py` solves the penalty arm's own objective exactly.

| draw | returned | returned obj | q5 obj | exact map | exact obj | exact bytes | returned excess pct |
|---|---|---|---|---|---|---|---|
| 2026121603 | 6/16/6/0 | 52,385,160 | 39,830,895 | 0/27/1/0 | 38,457,995 | 1,409,423,392 | 36.2 |
| 2026121604 | 8/14/5/1 | 42,484,775 | 31,144,542 | 0/27/1/0 | 29,668,140 | 1,409,423,392 | 43.2 |
| 2026121605 | 7/14/7/0 | 44,131,683 | 32,810,289 | 0/27/1/0 | 31,409,156 | 1,409,423,392 | 40.5 |
| 2026121606 | 6/17/4/1 | 44,200,878 | 32,314,643 | 0/27/1/0 | 31,010,776 | 1,409,423,392 | 42.5 |
| 2026121607 | 8/14/5/1 | 51,880,115 | 38,789,411 | 0/27/1/0 | 37,068,304 | 1,409,423,392 | 40.0 |
| 2026121609 | 8/12/8/0 | 41,951,561 | 30,005,811 | 0/27/1/0 | 28,861,931 | 1,409,423,392 | 45.4 |
| 2026121610 | 7/15/5/1 | 40,659,815 | 28,863,943 | 0/27/1/0 | 27,622,816 | 1,409,423,392 | 47.2 |

The cause is in the code. `PenaltyProblem` sets its byte cap to the largest possible file (`src/cpu_corrective.py:39-40`), so nothing is ever "over cap". Repair never runs and mutation stays at its 0.85 maximum. A solved penalty arm would pick 0/27/1/0, whose peak I predict at about 1,603.5 MB, over the cap [inferred; never measured]. So a fair comparison might still favour the hard arm on *compliance*, because the penalty is soft and the overhead is underestimated.

## C. Is measurement stronger than a better formula?

**On this evidence, no.** One corrected constant does almost as well.

### Overhead by map
[data] `c_overhead.py`; all visits by map, cap and visit are in `c_overhead_visits.csv` (314 visits). MB:

| map | files | visits | file MB | mean | sd | min | max |
|---|---|---|---|---|---|---|---|
| 28/0/0/0 | 1 | 2 | 1239.434 | 190.434 | 0.573 | 190.029 | 190.84 |
| 17/11/0/0 | 7 | 56 | 1303.774 | 194.057 | 1.082 | 186.219 | 194.657 |
| 16/12/0/0 | 2 | 4 | 1309.623 | 194.159 | 0.125 | 194.039 | 194.305 |
| 17/10/1/0 | 5 | 10 | 1309.989 | 194.077 | 0.185 | 193.743 | 194.324 |
| 6/22/0/0 | 10 | 59 | 1368.114 | 194.025 | 0.359 | 193.22 | 194.604 |
| 7/20/1/0 | 1 | 5 | 1368.48 | 193.935 | 0.267 | 193.685 | 194.304 |
| 5/23/0/0 | 6 | 33 | 1373.963 | 193.782 | 1.253 | 187.436 | 194.563 |
| 0/28/0/0 | 1 | 8 | 1403.209 | 194.041 | 0.222 | 193.789 | 194.465 |
| 1/26/1/0 | 2 | 14 | 1403.574 | 194.018 | 0.392 | 193.272 | 194.734 |
| 2/24/2/0 | 1 | 8 | 1403.94 | 194.131 | 0.383 | 193.283 | 194.516 |
| 5/18/5/0 | 1 | 2 | 1405.037 | 194.089 | 0.078 | 194.034 | 194.144 |
| 8/14/5/1 | 2 | 4 | 1405.037 | 194.302 | 0.189 | 194.042 | 194.488 |
| 6/16/6/0 | 1 | 2 | 1405.402 | 194.192 | 0.446 | 193.877 | 194.508 |
| 7/14/7/0 | 2 | 4 | 1405.768 | 194.059 | 0.321 | 193.724 | 194.437 |
| 8/12/8/0 | 2 | 4 | 1406.133 | 194.209 | 0.109 | 194.08 | 194.33 |
| 6/17/4/1 | 1 | 2 | 1410.52 | 194.586 | 0.35 | 194.338 | 194.833 |
| 7/15/5/1 | 1 | 2 | 1410.886 | 193.716 | 0.356 | 193.464 | 193.968 |
| 0/17/11/0 | 8 | 56 | 1471.57 | 194.075 | 0.3 | 193.27 | 194.539 |
| 2/15/8/3 | 1 | 2 | 1493.87 | 194.127 | 0.078 | 194.072 | 194.182 |
| 3/12/10/3 | 2 | 4 | 1500.45 | 194.396 | 0.103 | 194.262 | 194.512 |
| 2/15/7/4 | 1 | 2 | 1505.202 | 194.048 | 0.678 | 193.569 | 194.527 |
| 3/13/8/4 | 1 | 2 | 1505.568 | 194.213 | 0.032 | 194.19 | 194.235 |
| 3/11/11/3 | 1 | 2 | 1506.664 | 193.935 | 0.182 | 193.806 | 194.064 |
| 0/11/17/0 | 7 | 7 | 1508.858 | 194.027 | 0.195 | 193.817 | 194.378 |
| 1/16/7/4 | 1 | 2 | 1511.051 | 194.021 | 0.049 | 193.987 | 194.056 |
| 0/0/0/28 | 1 | 11 | 1894.532 | 146.13 | 146.062 | -294.262 | 190.586 |
| ? | 1 | 2 | 3560.416 | 186.254 | 0.495 | 185.904 | 186.605 |

"?" is FP16. Five pilot visits have no file size in that manifest. The Q8_0 row is distorted by one visit deliberately run under a Windows memory limit (`cpu-resident-ceiling-native.json`); without it Q8_0 is 189.6 to 190.6 MB.

- **Two groups, as you inferred.** Uniform Q4_K and Q8_0: about 190.4 MB. Any file containing Q5_K or Q6_K: about 194.0 MB, whatever the mix.
- **What it is not:** the KV, compute and output buffers are identical in all server logs. llama.cpp repacks Q4_K blocks, but maps with no Q4_K also sit at 194 MB. After removing every logged buffer, 3.5 MiB still separates the groups.
- **Likely cause [unverified]:** extra working memory in the Q5_K/Q6_K kernels. Confirming it needs the b12900 source or a memory profiler.
- **Peak working set can read low.** Four robustness visits came in 0.7 to 7.6 MB below their siblings while committed memory stayed the same. This suggests Windows trimmed pages under memory pressure [inferred]. A "pass" can therefore be partly luck.

### How 190,827,488 was chosen
It is the median of three pilot overheads: Q8_0 190,290,912, Q4_K 190,827,488 and **Q5_K 194,333,664** (`src/cpu_corrective.py:66-70`; `M/cpu-de-corrective-plan.json`, `training_proxy`). The median kept a value 3.5 MB too low for the maps the study actually proposes.

### The 1,700 MB failures
| draw | slot | map | map id | file bytes | outcome | peak |
|---|---|---|---|---|---|---|
| 2026121603 | 1 | 0/11/17/0 | fc10670101 | 1,508,857,888 | completed over cap | 1,702,916,096 |
| 2026121603 | 2 | 0/17/11/0 | 3a75901935 | 1,471,569,952 | completed within cap | 1,665,949,696 |
| 2026121604 | 1 | 0/11/17/0 | a0a6cc9792 | 1,508,857,888 | completed over cap | 1,702,674,432 |
| 2026121604 | 2 | 0/17/11/0 | 6ba11e6ae5 | 1,471,569,952 | completed within cap | 1,665,863,680 |
| 2026121605 | 1 | 0/11/17/0 | cc40987463 | 1,508,857,888 | completed over cap | 1,702,715,392 |
| 2026121605 | 2 | 0/17/11/0 | 8c9a876c74 | 1,471,569,952 | completed within cap | 1,665,675,264 |
| 2026121606 | 1 | 0/11/17/0 | bc264c7ee4 | 1,508,857,888 | completed over cap | 1,702,768,640 |
| 2026121606 | 2 | 0/17/11/0 | ecb93674c6 | 1,471,569,952 | completed within cap | 1,665,417,216 |
| 2026121607 | 1 | 0/11/17/0 | e1098ffb50 | 1,508,857,888 | completed over cap | 1,703,018,496 |
| 2026121607 | 2 | 0/17/11/0 | 736d0d9504 | 1,471,569,952 | completed within cap | 1,665,703,936 |
| 2026121609 | 1 | 0/11/17/0 | 6930d31af1 | 1,508,857,888 | completed over cap | 1,702,866,944 |
| 2026121609 | 2 | 0/17/11/0 | 9707beadff | 1,471,569,952 | completed within cap | 1,665,466,368 |
| 2026121610 | 1 | 0/11/17/0 | 4375ac2f2c | 1,508,857,888 | completed over cap | 1,703,235,584 |
| 2026121610 | 2 | 0/17/11/0 | 8c477cf64a | 1,471,569,952 | completed within cap | 1,665,654,784 |

- The seven first proposals were **seven distinct maps** with identical counts and bytes.
- Any overhead above 191,142,112 bytes rejects all seven. The old constant missed by 0.315 MB.

Each rule below is tested on 69 distinct file-and-cap cases:

| rule | cases | correct accept | correct reject | false accept | false reject | rejects 1700 first |
|---|---|---|---|---|---|---|
| paper constant 190.827 | 69 | 47 | 11 | 11 | 0 | False |
| pilot max 194.334 (Q5_K residual, saved in the frozen plan) | 69 | 46 | 22 | 0 | 1 | True |
| mean pre-prospective mixed/Q5 | 69 | 47 | 21 | 1 | 0 | True |
| max pre-prospective mixed/Q5 | 69 | 45 | 22 | 0 | 2 | True |
| paper constant + 5 MB | 69 | 40 | 22 | 0 | 7 | True |

- "Pre-prospective" uses only data from before the seven draws. The pilot Q5_K value was sitting in the frozen plan. It makes no unsafe choice and one over-cautious one.
- That case is a 7/14/7/0 file predicted 0.10 MB over, which peaked at 1,599.64 and 1,599.97 MB.
- A flat 5 MB margin is also safe but wrongly rejects seven files that fit.
- Measurement still has value as a final check, and it is what revealed the 194 MB figure. The data do not show it choosing better files than a corrected formula.

### The penalty coefficient 0.64
It is the first value in a doubling grid (0.01 to 1.28) whose chosen mixed map was *predicted* to fit on the development data (`src/cpu_corrective.py:33,73-83`). It uses the **same underestimated overhead** (line 45), so the arm aims about 3.2 MB too high. That explains most of its small overshoots.

## D. Does the optimizer do any work?

- **Additive objective:** `src/discrete_de.py:57-58` sums one cost per block. **Additive bytes:** line 54-55. [code]
- **Same bytes for every block:** Q4_K 26,320,896; Q5_K 32,169,984; Q6_K 38,384,640; Q8_0 49,717,248, for all 28 blocks (`M/p1-p5-blocks.json`, `encoded_block_bytes`). The constraint depends only on *how many* blocks use each format, leaving just 1,280 possible file sizes. [data]
- **Random search uses the same greedy repair as DE** (`evaluate` calls `repair` for every arm, lines 107-114). **No cached-optimizer arm runs without repair.** The penalty arm effectively does.

### New exploratory runs
[new] `d_optimizer.py`: 7 draws x 30 seeds x 3 caps, 3,232 evaluations per run. Times are from this machine with five parallel workers, so they run slower than the paper's. Without repair, infeasible candidates rank behind feasible ones by excess bytes. Gap percentages cover feasible results only. "Evals" is the number of evaluations by which that share of all runs had reached the optimum, in steps of 32.

| cap | arm | exact hits | mean gap pct | worst gap pct | infeasible | evals 50pct | evals 95pct | mean ms |
|---|---|---|---|---|---|---|---|---|
| study_cap | exact_dp | 7/7 | 0.0 | 0.0 | 0 |  |  | 28.033 |
| study_cap | milp_highs | 7/7 | 0.0 | 0.0 | 0 |  |  | 9.792 |
| study_cap | greedy_from_q8_plain | 7/7 | 0.0 | 0.0 | 0 |  |  | 1.792 |
| study_cap | greedy_from_q8_excess_aware | 7/7 | 0.0 | 0.0 | 0 |  |  | 2.174 |
| study_cap | one_random_start_repair | 0/210 | 20.218 | 58.134 | 0 |  |  | 0.475 |
| study_cap | DE_repair | 210/210 | 0.0 | 0.0 | 0 | 384 | 608 | 132.765 |
| study_cap | DE_fixed_mutation_repair | 210/210 | 0.0 | 0.0 | 0 | 544 | 800 | 140.277 |
| study_cap | random_repair | 210/210 | 0.0 | 0.0 | 0 | 480 | 1824 | 1479.639 |
| study_cap | DE_no_repair | 0/210 | 4.966 | 16.971 | 0 |  |  | 123.217 |
| study_cap | random_no_repair | 0/210 | 63.79 | 89.863 | 126 |  |  | 98.59 |
| q5_file_cap | exact_dp | 7/7 | 0.0 | 0.0 | 0 |  |  | 33.319 |
| q5_file_cap | milp_highs | 7/7 | 0.0 | 0.0 | 0 |  |  | 6.882 |
| q5_file_cap | greedy_from_q8_plain | 6/7 | 0.656 | 4.594 | 0 |  |  | 1.379 |
| q5_file_cap | greedy_from_q8_excess_aware | 6/7 | 0.626 | 4.383 | 0 |  |  | 1.917 |
| q5_file_cap | one_random_start_repair | 0/210 | 50.045 | 102.257 | 0 |  |  | 0.347 |
| q5_file_cap | DE_repair | 190/210 | 0.421 | 5.167 | 0 | 736 | not reached | 133.175 |
| q5_file_cap | DE_fixed_mutation_repair | 189/210 | 0.453 | 5.167 | 0 | 1088 | not reached | 146.802 |
| q5_file_cap | random_repair | 141/210 | 1.789 | 8.711 | 0 | 2656 | not reached | 1176.07 |
| q5_file_cap | DE_no_repair | 0/210 | 20.722 | 35.15 | 0 |  |  | 117.597 |
| q5_file_cap | random_no_repair | 0/210 | 75.763 | 104.15 | 0 |  |  | 94.737 |
| resident_derived_cap | exact_dp | 7/7 | 0.0 | 0.0 | 0 |  |  | 18.937 |
| resident_derived_cap | milp_highs | 7/7 | 0.0 | 0.0 | 0 |  |  | 14.303 |
| resident_derived_cap | greedy_from_q8_plain | 5/7 | 0.05 | 0.303 | 0 |  |  | 1.244 |
| resident_derived_cap | greedy_from_q8_excess_aware | 7/7 | 0.0 | 0.0 | 0 |  |  | 1.529 |
| resident_derived_cap | one_random_start_repair | 0/210 | 48.077 | 100.699 | 0 |  |  | 0.33 |
| resident_derived_cap | DE_repair | 210/210 | 0.0 | 0.0 | 0 | 672 | 992 | 129.31 |
| resident_derived_cap | DE_fixed_mutation_repair | 210/210 | 0.0 | 0.0 | 0 | 1120 | 1440 | 146.72 |
| resident_derived_cap | random_repair | 152/210 | 0.277 | 4.473 | 0 | 2592 | not reached | 1067.283 |
| resident_derived_cap | DE_no_repair | 0/210 | 16.577 | 30.337 | 0 |  |  | 113.521 |
| resident_derived_cap | random_no_repair | 0/210 | 68.56 | 88.352 | 0 |  |  | 92.316 |

- **You were partly wrong that random search always ties.** That holds only at the paper's cap. At the other two caps DE clearly beats it.
- **"Repair alone solves it" is also wrong.** One repaired random start hits 0/210. Repair started from all-Q8_0 is what works.
- In the 840 original traces, evaluations to reach 50% / 95% of runs are: DE 384/608, fixed mutation 544/800, plain repair 352/640, random 480/1,824 [data].
- A new user would sensibly choose DP or MILP. A greedy start would also give DE the answer immediately.

### How different are the maps?
At the study cap all seven maps are 6/22/0/0 but in different blocks. Two draws differ in 2 to 6 of 28 blocks. The Q4_K blocks concentrate in layers 6 to 18, and layers 12, 13 and 14 are chosen in all seven draws. The activation-sensitivity map is the same in all seven draws (layers 0, 11, 12, 13, 14, 17) and differs from the DE maps in 2 to 6 blocks. [data] `e_additivity.py`

## E. Could a non-additive objective make DE useful?

**Possibly, but the headroom looks small.**

### Predicted v measured KL
| draw | map kind | counts | predicted | measured | measured se | ratio | error |
|---|---|---|---|---|---|---|---|
| 2026121201 | allocator | 7/20/1/0 | 0.016098 | 0.017046 | 0.000377 | 1.0589 | 0.000948 |
| 2026121201 | activation | 6/22/0/0 | 0.017166 | 0.017333 | 0.000474 | 1.0097 | 0.000167 |
| 2026121202 | allocator | 6/22/0/0 | 0.015722 | 0.015377 | 0.000441 | 0.9781 | -0.000345 |
| 2026121202 | activation | 6/22/0/0 | 0.017059 | 0.016624 | 0.000681 | 0.9745 | -0.000435 |
| 2026121203 | allocator | 6/22/0/0 | 0.014391 | 0.015045 | 0.000311 | 1.0454 | 0.000654 |
| 2026121203 | activation | 6/22/0/0 | 0.01537 | 0.015352 | 0.000321 | 0.9988 | -1.8e-05 |
| 2026121603 | allocator | 6/22/0/0 | 0.019411 | 0.019451 | 0.000518 | 1.0021 | 4e-05 |
| 2026121603 | activation | 6/22/0/0 | 0.020445 | 0.019849 | 0.000451 | 0.9708 | -0.000596 |
| 2026121604 | allocator | 6/22/0/0 | 0.015288 | 0.01604 | 0.000356 | 1.0492 | 0.000752 |
| 2026121604 | activation | 6/22/0/0 | 0.016405 | 0.016975 | 0.0004 | 1.0347 | 0.00057 |
| 2026121605 | allocator | 6/22/0/0 | 0.016078 | 0.016603 | 0.000607 | 1.0327 | 0.000525 |
| 2026121605 | activation | 6/22/0/0 | 0.01711 | 0.016918 | 0.000421 | 0.9888 | -0.000192 |
| 2026121606 | allocator | 6/22/0/0 | 0.015864 | 0.015891 | 0.000384 | 1.0017 | 2.7e-05 |
| 2026121606 | activation | 6/22/0/0 | 0.016909 | 0.01627 | 0.000391 | 0.9622 | -0.000639 |
| 2026121607 | allocator | 6/22/0/0 | 0.018045 | 0.018408 | 0.000539 | 1.0201 | 0.000363 |
| 2026121607 | activation | 6/22/0/0 | 0.019934 | 0.020608 | 0.000744 | 1.0338 | 0.000674 |
| 2026121609 | allocator | 6/22/0/0 | 0.014843 | 0.015212 | 0.000432 | 1.0249 | 0.000369 |
| 2026121609 | activation | 6/22/0/0 | 0.015603 | 0.017274 | 0.000644 | 1.1071 | 0.001671 |
| 2026121610 | allocator | 6/22/0/0 | 0.014375 | 0.01488 | 0.000406 | 1.0351 | 0.000505 |
| 2026121610 | activation | 6/22/0/0 | 0.015372 | 0.016216 | 0.000469 | 1.0549 | 0.000844 |
| fixed-prefix | uniform Q5_K | 0/28/0/0 | 0.010793 | 0.011023 | 0.00032 | 1.0213 | 0.00023 |
| fixed-prefix | mixed | 6/22/0/0 | 0.014249 | 0.014996 | 0.000384 | 1.0524 | 0.000747 |
| fixed-prefix | mixed | 5/23/0/0 | 0.013652 | 0.014356 | 0.000375 | 1.0516 | 0.000704 |
| fixed-prefix | mixed | 5/22/1/0 | 0.013145 | 0.013952 | 0.00036 | 1.0614 | 0.000807 |
| fixed-prefix | mixed | 7/21/0/0 | 0.014908 | 0.015743 | 0.000378 | 1.056 | 0.000835 |

The project also measured a format-average control: predicted 0.015156, measured 0.015267 (`M/p1-p5-block-kl-ablation.json`). Three earlier M2 mixed maps had errors of -0.00004 to +0.00063 (`runs/evidence/m2-quality-additivity.csv`).

- **It is not a constant offset.** Across the ten draws the error averages +0.0003, with SD 0.0006 and range -0.0006 to +0.0017.
- **It does change gap sizes.** For the two placements you cite, the predicted gap was 0.000907 and the measured gap 0.000271. The ranking stayed the same.
- **It has not been seen to change a winner.** DE's map beat the activation map on measured TRAIN KL in 10 of 10 draws:

| draw | pred advantage allocator | measured advantage | same sign |
|---|---|---|---|
| 2026121201 | 0.001068 | 0.000287 | True |
| 2026121202 | 0.001337 | 0.001247 | True |
| 2026121203 | 0.000979 | 0.000307 | True |
| 2026121603 | 0.001034 | 0.000398 | True |
| 2026121604 | 0.001117 | 0.000935 | True |
| 2026121605 | 0.001032 | 0.000315 | True |
| 2026121606 | 0.001045 | 0.000379 | True |
| 2026121607 | 0.001889 | 0.0022 | True |
| 2026121609 | 0.00076 | 0.002062 | True |
| 2026121610 | 0.000997 | 0.001336 | True |

- **It is large enough to matter among near-ties.** The error on a *difference* between two maps has SD 0.00067. Between 1,688 and 30,860 maps per draw lie within 0.0006 of the additive optimum (`e_near_ties.csv`, approximate, counting maps with at most six Q6_K/Q8_0 blocks). The additive model cannot order these. This is the real opening for a measured search.
- **Caution:** the 10/10 win on TRAIN KL did not become better held-out results. No matched quality test survives Holm correction.

### Cost
A scoring job takes **83.3 s** (SD 2.3, n = 588), so 84 s was right. Rebuilding each file adds about 25 s. I use 108 s per evaluation.

| Plan | Jobs | Time per draw |
|---|---|---|
| (a) Pairwise, Q4_K v Q5_K, from a Q5_K base | 28 single + 378 pairs = 406 | about 12 h |
| (a) Pairwise, same formats, from the current Q8_0 base | 56 single + 1,512 pairs = 1,568 | about 47 h |
| (b) DE on measured KL, 100 to 300 evaluations | 100 to 300 | 3 to 9 h per run |
| (c) Measure only the 20 best additive maps | 20 | 36 min |

**Pairwise is a poor bet.** The total error is about 0.0003 spread over 378 pairs, or roughly 0.000001 per pair. That is the last printed digit of the KL score [inferred]. You would need higher-precision output first.

### Code changes needed
- `discrete_de.Problem.objective` and `Problem.from_tables`: accept pair terms, or a measuring callback with a cache.
- `discrete_de.repair`: it scores each move with single-block costs. Pairwise needs the full change in objective. For measured KL, keep the additive cost for repair only.
- `discrete_de.optimize`: count *unique measured* evaluations, allow seeded starting maps, and allow small populations and saved checkpoints.
- `cpu_calibration_eval.losses` and `kl_score`: pair profiles and higher precision. `calibration_cache.PackCache.obtain` can already rebuild files without a quantizer run, but it needs a known hash for each map.
- `solver._solve`: a pairwise objective is still solvable exactly by adding one linked variable per pair.

**Fair comparison:** give every method the same number of unique full-model measurements and the same starting maps. Compare DE, greedy local search, random search near the optimum, and exact additive top-K re-ranking. For pairwise costs, also include exact MILP. Choose maps on one set of windows and report on another. Fix the rules in a public commit first.

## F. Correctness and statistics

### DE against Eq. 1 and 2
| Item | Paper | Code (`src/discrete_de.py`) | Result |
|---|---|---|---|
| Objective scale and tie term | 3,137 x rounded KL + (j+1)x | `allocation_objective.py:4-8` | Match |
| Donors | Three distinct, not the target | Line 132 | Match |
| Mutation | 0.35 + 0.50(1 - p) from previous raw candidates | Lines 123-124 | Match |
| Crossover | U < 0.70 or forced coordinate | Lines 133-136 | Match |
| Rounding | Nearest, ties to even, clipped | Lines 137-139 | Match |
| Repair ratio and ties | Lowest cost per useful byte, first scanned wins | Lines 72-81 | Match |
| Selection | Lower (J, x), all updated together | Lines 142-143 | Match |

- **I found no difference.** The paper's worked example also reproduces with the real `repair` function.
- One missing detail: the paper does not say that these mechanisms are inactive in the penalty arm.
- **Libraries:** the DE imports only `dataclasses`, `random` and the objective file. SciPy/HiGHS is used in `src/solver.py:6,34`. `scipy.stats` is used for tests and intervals elsewhere.
- All 96 existing unit tests pass.

### Statistics
[data] `f_stats.py`, my own implementation:

| Result | Recomputed | Paper |
|---|---|---|
| Primary headroom | 24.591 MB, p = 0.015625 | Same |
| 1,600 MB success, 7 v 4 | McNemar p = 0.25 | Same |
| 1,500 MB success, 7 v 0 | p = 0.015625 | Same |
| 1,700 MB success, 7 v 5 | p = 0.5 | Same (supplement) |
| Lowest Holm p: matched quality (5 tests) | 0.078125 | Same |
| Lowest Holm p: matched deployment (7) | 0.546875 | Same |
| Lowest Holm p: adaptive v fixed (6) | 0.09375 | Same |
| Lowest Holm p: optimizer controls (12) | 0.1875 | Same |

I did not recompute the supplementary Holm families for the other caps and Option A.

**With seven draws, the smallest possible two-sided p is 0.015625.** So this p-value only says "all seven went the same way". It says nothing about size, which is why it does not move in B.

**Item-level tests need no new inference.** Per-item right/wrong supports McNemar and paired bootstrap. Per-window PPL supports a paired bootstrap by window, with some rounding error from the cumulative values.

### Why GPTQ peaks at 7.7 GB
**It is mostly held memory, not a loading spike.** [data] `M/cpu-gptq-completion-v1-results.json`, `vendor.repeats.*.phases`:

| Moment (deployment-1) | Working set MB | Peak so far MB |
|---|---|---|
| After the 196 layers compile and the first 128-token warm-up | 3,148 | 3,460 |
| After the first 1,024-token warm-up | 6,416 | 7,989 |
| End of run | 6,476 | 8,119 |

The second repeat shows the same pattern. The likely cause is that `tools/openvino_cpu_gptq.py:37-38` compiles 196 separate models with their own FP32 input and output buffers. At 1,024 tokens those buffers total up to about 4.7 GB [inferred]. The paper should not present this as GPTQ's normal memory cost.

## G. Extending to the reviewer's requests

### What is hard-coded
- **Model:** seven Qwen/Llama matrix names (`src/config.py:11`), pure Q4_K_M base packing (`src/config.py:68-71`), and 28 blocks in `cpu_night1_resume.py:16` and `cpu_q5_matched.py:43`. Prompt token IDs and all baselines are frozen for this model.
- **Memory:** `CAP` (`src/ram_pilot.py:30`) and `CAPS`, `OVERHEAD`, `PENALTY` (`src/cpu_budget_protocol.py:19-21`).
- **Windows:** `.exe` names (`src/runtime.py:69`, `src/m3_stream.py:145`), peak memory (`src/runtime.py:24`, `src/m2_windows.py:85`), and the sleep and AC-power checks.
- **Machine:** eight threads, and checks that the CPU, RAM and OS build match the original.

### What it would take
- **Qwen2.5-3B:** new config, catalog and caps, with 36 blocks. The easiest extra model by structure.
- **Llama-3.2-1B:** same, with 16 blocks. `pack.verify` may reject its extra `rope_freqs.weight` tensor (`src/pack.py:79`) [unverified].
- **Qwen2.5-0.5B:** risky. Its hidden width of 896 is not a multiple of 256, so llama.cpp would probably substitute other formats and verification would fail [unverified, from general knowledge].
- **Linux:** add an `os.wait4`/`VmHWM` reader, drop `.exe`, and replace the power guards. About a day of coding plus a Linux machine. Linux RSS is not identical to the Windows working set.
- **Q4_K_M and Q5_K_M with an importance matrix:** `runtime.run` already allows the `imatrix` tool. `pack.pack` forces `--pure` and `pack.verify` expects one format per block, so this needs a separate packing path. **This is the most useful missing baseline.**

### This machine
HP Envy x360 laptop; Ryzen 7 8840HS (8 cores, 16 threads); 16.4 GB RAM, with only about 2.2 GB free during the audit; integrated Radeon 780M graphics and no NVIDIA GPU; about 60 GB free disk. The runner needs at least 3 GB of free RAM.

## Mismatches between the paper and the code or data

1. **Abstract, line 463 and conclusion:** 24.591 MB is presented as the effect of the policy. About 85% comes from skipping a uniform map that fits. Line 483 mentions the skips but not their effect.
2. **1,600 MB cap:** the code says it was "rounded from the archived Q5_K peak" (`src/ram_pilot.py:38`). I found no such statement in the paper.
3. **Overhead, line 245:** the constant is given without its origin or the 194.3 MB Q5_K value that disagreed.
4. **Penalty arm, line 444:** "same evaluation allowance" is true. The paper does not say that arm has no repair, fixed mutation, or results 36-47% from its own optimum.
5. **"An encoded model-size estimate can be too optimistic":** true of this constant. The project's own Q5_K value would have been enough.
6. **"All four arms reached 210/210":** true at 1,369,654,304 bytes only. The paper gives DE's 190/210 at another cap but not random search's result.
7. **GPTQ memory, line 331:** describing the peak as including loading and conversion suggests the wrong cause.
8. **"Registered" and "prospective":** the freeze is local only, with no commit or outside timestamp.
9. **Small errors:** "Tables S10a?b" on line 438 is a broken dash; the README still says "Held-out P6 remains pending".

## Which route?

| | Keep DE, non-additive objective | Reframe: measured memory + exact allocation |
|---|---|---|
| Answers "optimizer not needed" | Only if DE beats greedy and top-K at equal cost | Yes, by agreeing |
| Evidence today | Additive model already ranks 10/10 correctly, but thousands of near-ties exist | Strong data: 314 visits and a clear 194 v 190 MB finding |
| Main risk | 3 to 9 h per run, noisy objective, DE may lose | A corrected constant nearly replaces measurement, so the novelty is modest |
| Course fit | Good | Weak alone |

**My view: reframe as the main story, and keep DE as a small, honest test.** The strongest claim the data support is: "file-size budgets misjudge peak memory by a format-dependent amount, and one calibration run per format fixes it". DE stays as the from-scratch, nature-inspired component, compared with exact solvers and then tested on measured KL. A negative DE result would still be a legitimate finding.

## What is feasible here

Machine time only, scaled from saved timings. Coding and checking are extra.

| Request | Machine time | Feasible? |
|---|---|---|
| Item-level McNemar and bootstrap | Minutes | Yes, no inference |
| Rewrite B, C and D honestly | None | Yes, data ready |
| Q5_K interleaved with the seven penalty files | 7 x 4 visits x 56 s plus rebuilds: about 45 min | Yes, **do this first** |
| Q4_K_M and Q5_K_M with importance matrix | About 15 to 20 min per file, including scoring and two visits | Yes |
| Measured top-20 re-ranking, 7 draws | About 4 h | Yes, overnight |
| Small DE v greedy v random on measured KL, 100 evaluations each, 1 draw | About 9 h | Yes, one or two nights |
| The same on 7 draws | About 63 h | Eight nights or so |
| Llama-3.2-1B, one draw | About 1 to 2 h (48 profiles) | Yes, after code changes |
| Qwen2.5-3B, one draw | About 6 h (108 profiles at roughly double the time) | Yes, if RAM is freed |
| Seven draws on 3B | About 40 h | Possible but long |
| Full pairwise study | 12 to 47 h per draw | Not worth it |
| Linux RSS | Needs another OS or machine | Not on this Windows setup; WSL would not be equivalent |

## Limits of this audit

- I checked per-draw peaks from manifests and did not re-hash every raw receipt or GGUF.
- I did not verify the literature review, or Tables 1 and 2.
- Only the counterfactual in B is a direct replacement of measured values. No Q5_K visit was interleaved with these seven draws.
- `d_optimizer.py` takes about four minutes; the other scripts take seconds. All of them write only to this folder.
