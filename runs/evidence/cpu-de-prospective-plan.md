# PhaseCert-DE prospective protocol

Preparation only. The three historical random calibration draws and the fixed TRAIN prefix remain separate. The design uses the 1,600,000,000-byte measured post-exit working-set gate. The measured 5 MB footprint rule is descriptive and Windows live-ceiling limits are retained in the corrective evidence.

| Fresh draws | Batch groups | Work h | With recovery h | Peak extra GB | Retained GB | Minimum exact p | Holm first-step lower bounds (5 / 6 / 7 / 12) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 6 | [2, 2, 2] | 17.24 | 19.22 | 22.18 | 10.26 | 0.031250 | 0.15625 / 0.18750 / 0.21875 / 0.37500 |
| 7 | [3, 2, 2] | 19.85 | 22.08 | 23.89 | 11.97 | 0.015625 | 0.07812 / 0.09375 / 0.10938 / 0.18750 |
| 8 | [3, 3, 2] | 22.45 | 24.94 | 25.60 | 13.68 | 0.007812 | 0.03906 / 0.04688 / 0.05469 / 0.09375 |
| 9 | [3, 3, 3] | 25.05 | 27.81 | 27.31 | 15.39 | 0.003906 | 0.01953 / 0.02344 / 0.02734 / 0.04688 |

The frozen design uses 7 draws. Eight draws fit only before the recorded recovery allowance. Each session closes admission 10 minutes before its eight-hour deadline. Work resumes in checkpoint order. A partly completed batch can span nights. Peak storage is additional use with one disposable profile spool or one draw's candidate GGUFs, whichever is larger. Allow another 4 GB of free space for operation. Archive a candidate only after its raw evidence and exact reassembly recipe are verified. Keep mismatching binaries and pause if disk becomes insufficient.

## Cost inputs

- reference preparation 191.38 s per draw.
- q8 baseline 92.85 s per draw.
- isolated profiles 7144.86 s per draw.
- phasecert selection train pack and screen 191.67 s per draw.
- activation train pack and scoring excluding unpaired visit 311.20 s per draw.
- competitive ablation pack screen and four visits 383.45 s per draw.
- four matched native visits 224.92 s per draw.
- validation two distinct artifacts 532.85 s per draw.
- nested optimizers and exact milp 53.52 s per draw.
- Shared pack materialization 1840.22 s per batch.
- Planning allowances add 240 s per draw and 120 s per batch, plus 10% recovery and 15 minutes fixed.
- Full 84-file cache would use 157.68 GB. Peak single-profile file is 1.883 GB and references are 1.550 GB per draw.

## Frozen batches and commands

Use the same run command to resume a stopped night before its recorded deadline. The next night continues any unfinished earlier batch before its own. A stopped launch is not a measured failure. Keep invalid attempts and follow the pinned standby recovery rule.

Set $env:PYTHONPATH = "src" in PowerShell.

- Night 1: seeds 2026121603, 2026121604, 2026121605. Batch work 8.35 h before carries and recovery. Run python -B -m phasecert.cpu_prospective run --night 1 using the project venv.
- Night 2: seeds 2026121606, 2026121607. Batch work 5.75 h before carries and recovery. Run python -B -m phasecert.cpu_prospective run --night 2 using the project venv.
- Night 3: seeds 2026121609, 2026121610. Batch work 5.75 h before carries and recovery. Run python -B -m phasecert.cpu_prospective run --night 3 using the project venv.

The eligible TRAIN row sampler and 20 x 512 token windows are unchanged. Advancing the candidate seed stream only rejects overlapping byte intervals before any outcomes. A tokenizer-only preflight verifies all fresh token windows against the prefix, earlier draws, the validation hashes, and each other before reference scoring.

## Statistical protocol

The primary endpoint is hard minus penalty mean resident-memory headroom, using the two independent final completed visits per returned artifact. Five MB is the smallest practically meaningful headroom change, consistent with the earlier measured footprint margin. The continuous endpoint reflects budget reliability without combining OOM, verifier rejection and missing outputs. Success requires both visits within cap. Report the paired binary success and confirmed-OOM outcomes with exact McNemar where both outcomes are classifiable.

Draws are the independent units. Exact two-sided signed-rank tests omit zeros and use tied midranks. Win/Tie/Loss follows the endpoint's favorable direction using exact ties. Report paired differences, mean, sample SD and descriptive paired t intervals. Report exact binomial intervals for rate estimates. Keep unmatched and over-cap draws in the common-budget descriptive results. Analyze the matched subset separately after applying the frozen margin. No missing outcome is replaced by a fabricated memory value.

All planned deployment and quality secondary metrics remain in their two Holm families of seven and five. For RQ C, use 30 seeds per optimizer arm and average the nested outcomes within each draw before comparing draws. The six adaptive-versus-fixed endpoints form a Holm family. The two other optimizer controls form a 12-test exploratory family. A miss ranks after the last generation. References are exact per fresh profile.

Useful effect scales are 1% relative PPL, 2 percentage points accuracy, 5% relative timing, 5 MB of resident memory or headroom, and five generations to the exact surrogate optimum. These scales do not change the exact tie rule. Fixed FP16, Q8_0, Q4_K, Q5_K and optimized GPTQ reuse pinned scores and receipts.

Power below is favorable rejection probability for the primary test at two-sided alpha 0.05 under normal paired headroom differences. The three earlier draws had 17.60 MB paired SD. The 10, 18, and 25 MB scenarios expose sensitivity around this imprecise estimate. Complete pairs, absence of ties and the modeled symmetry are assumptions. This calculation is not a promise of significance.

| Fresh draws | 5 MB power (SD 10 / 18 / 25 MB) | 10 MB power | 15 MB power |
| --- | --- | --- | --- |
| 6 | 11.2% / 5.5% / 3.9% | 35.7% / 13.1% / 8.1% | 66.4% / 26.1% / 15.0% |
| 7 | 19.0% / 8.7% / 6.1% | 57.0% / 22.1% / 13.6% | 88.1% / 43.0% / 25.3% |
| 8 | 19.5% / 8.2% / 5.7% | 61.4% / 23.0% / 13.6% | 91.7% / 46.3% / 26.4% |
| 9 | 21.4% / 8.7% / 6.0% | 67.9% / 25.5% / 14.7% | 95.5% / 52.1% / 29.3% |

Six and seven complete non-tied draws can reach alpha 0.05 for the primary endpoint only among the declared families. Eight can also reach it in the 5- and 6-test families. Nine can reach it in all families. Ties, unmatched draws and missing paired outcomes can raise these floors. The analysis stops at the frozen draw count or the time/resource limit, regardless of interim results.

[Frozen manifest](../manifests/cpu-de-prospective-plan.json) | [Original comparative evidence](cpu-de-corrective.md)
