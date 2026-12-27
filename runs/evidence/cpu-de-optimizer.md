# PhaseCert-DE cached-profile optimizer experiment

The fixed WikiText-2 TRAIN draw 2026121201 supplies 84 isolated block profiles. The optimizer-only cap is 1,369,654,304 encoded bytes. Each stochastic arm uses 30 distinct seeds, 32 members, and 100 generations. Independent seed runs share the same objective, data and initial sampling scheme. Random search draws fresh uniform vectors using the same excess-aware byte repair and evaluation allowance as full DE. Results use archived profiles throughout.

CPU AMD Ryzen 7 8840HS w/ Radeon 780M Graphics, 8 cores, 16 hardware threads, Python 3.10.9, one Python optimizer thread. Verification of saved inputs took 3.572 s. The reused isolated KL commands occupied 7074.56 s, excluding profile assembly and reference preparation.

| Method | Runs | Gap to MILP mean ± SD (integer objective units) | Mean relative gap | Exact matches (95% CI) | Distinct maps | Optimization s mean ± SD | Fitness evaluations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SciPy/HiGHS exact reference | 1 | 0 | 0% | 1 (n/a) | 1 | 0.01338 | n/a |
| PhaseCert-DE | 30 | 0.0 ± 0.0 | 0.000000% | 30 (88.4%–100.0%) | 1 | 0.1255 ± 0.0169 | 96,960 |
| Random search | 30 | 314.5 ± 1,722.4 | 0.000693% | 29 (82.8%–99.9%) | 2 | 1.4129 ± 0.1351 | 96,960 |
| Fixed mutation | 30 | 0.0 ± 0.0 | 0.000000% | 30 (88.4%–100.0%) | 1 | 0.1281 ± 0.0142 | 96,960 |
| Plain repair | 30 | 0.0 ± 0.0 | 0.000000% | 30 (88.4%–100.0%) | 1 | 0.1171 ± 0.0123 | 96,960 |

MILP primal and dual agree at `45392714` with relative gap zero. The exact map is `948f3438d904` at 1,368,479,776 bytes. Predeclared deployment seed 1 took 0.1176 s, scored 3,232 candidates and proposed `948f3438d904` at 1,368,479,776 estimated file bytes, with integer objective gap 0. Full DE produced 30 distinct best-so-far objective trajectories.

| Full DE versus | Seed pairs | Nonzero | Win / tie / loss | Exact Wilcoxon p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random search | 30 | 1 | 1 / 29 / 0 | 1 | 1 |
| Fixed mutation | 30 | 0 | 0 / 30 / 0 | 1 | 1 |
| Plain repair | 30 | 0 | 0 / 30 / 0 | 1 | 1 |

Lower objective wins. An exact integer tie is reported as a tie and omitted from signed ranks. The two-sided sign-flip test uses midranks for tied absolute differences and assumes symmetric paired differences. Holm correction covers the three comparisons at α = .05. With all zero differences the exact null is degenerate, giving p = 1 with zero informative pairs. Exact-match intervals are binomial intervals conditional on this objective and profile. Surrogate gaps are in integer objective units and do not measure perplexity or memory.

The four stochastic arms return 2 distinct maps in aggregate. The predeclared seed is the primary hardware candidate. Compatibility check returned “verified matching archived artifact and measurement”. See the [archived deployment verification](cpu-de-archived-deployment.json) for provenance and scope.

[Manifest and traces](../manifests/cpu-de-optimizer.json) · [Editable vector plots](cpu-de-optimizer.svg)
