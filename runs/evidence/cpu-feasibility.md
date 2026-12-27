# PhaseCert CPU benchmark feasibility

The original pilot is preserved. The exploratory cap is 1,600,000,000 working-set bytes. Commit is a separate Windows lifetime counter. Passing or exceeding the cap is classified after exit.
Each visit uses the pilot's CPU-only llama-server b12900 protocol, with eight threads and two 128-token and two 1,024-token prompts. Each prompt is measured twice after two full warm-ups per visit. Decode is 64 tokens.
Initial repeat order is Q5_K, PhaseCert, PhaseCert, Q5_K. Each listed command points to a raw JSON receipt under `runs/raw/cpu-feasibility/commands/`, with hashes and the full paths of argv, stdout, stderr and SSE data.

| Visit | Available RAM at launch (B) | Peak working set (B) | Peak commit (B) | Headroom (B) | 128 TTFT / TPOT / tok/s | 1,024 TTFT / TPOT / tok/s | Outcome | Command IDs | Server s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q5-repeat-1 | 3444068352 | 1,597,673,472 (1597.67 MB) | 1,655,152,640 | 2,326,528 | 413.03 / 57.80 / 17.32 | 2853.97 / 60.98 / 16.41 | completed within cap | 3 | 55.86 |
| phasecert-repeat-1 | 3605811200 | 1,562,558,464 (1562.56 MB) | 1,620,017,152 | 37,441,536 | 424.34 / 54.32 / 18.41 | 3057.97 / 58.76 / 17.02 | completed within cap | 4 | 54.79 |
| phasecert-repeat-2 | 3749011456 | 1,562,353,664 (1562.35 MB) | 1,619,931,136 | 37,646,336 | 418.59 / 54.59 / 18.32 | 3078.13 / 58.59 / 17.07 | completed within cap | 5 | 54.79 |
| q5-repeat-2 | 3759394816 | 1,597,358,080 (1597.36 MB) | 1,655,013,376 | 2,641,920 | 414.14 / 55.09 / 18.15 | 2793.05 / 59.34 / 16.85 | completed within cap | 6 | 54.38 |
| hard-screen-q8_0 | 5131915264 | 2,084,773,888 (2084.77 MB) | 2,142,687,232 | -484,773,888 | 984.52 / 65.24 / 15.33 | 7384.28 / 68.06 / 14.69 | completed over cap | 36 | 86.31 |
| hard-screen-phasecert | 5099499520 | 1,562,431,488 (1562.43 MB) | 1,620,320,256 | 37,568,512 | 435.42 / 54.19 / 18.46 | 3043.54 / 58.64 / 17.05 | completed within cap | 37 | 55.09 |
| deployment-penalty_only | 5163851776 | 2,084,122,624 (2084.12 MB) | 2,142,666,752 | -484,122,624 | 993.15 / 64.00 / 15.62 | 7410.20 / 67.30 / 14.86 | completed over cap | 38 | 85.45 |
| deployment-hard_verified | 5212856320 | 1,562,320,896 (1562.32 MB) | 1,620,119,552 | 37,679,104 | 416.11 / 54.57 / 18.33 | 3048.35 / 59.88 / 16.71 | completed within cap | 39 | 55.23 |
| activation-control | 2323591168 | 1,562,259,456 (1562.26 MB) | 1,620,119,552 | 37,740,544 | 422.06 / 54.59 / 18.32 | 3049.86 / 58.66 / 17.05 | completed within cap | 44 | 55.47 |

## Held-out feasibility subsets

WikiText-2 raw v1 validation and C4 English validation score four 512-token chunks each. Perplexity uses 255 targets per chunk. PIQA, HellaSwag and ARC-Easy use six validation items per task and zero examples. The native llama.cpp backend compares mean suffix-token likelihood and reports per-item correctness via cumulative accuracy. Expected IDs, revisions, files and task protocols are in `runs/raw/cpu-feasibility/heldout/inputs.json`.

| Task | Model | Subset result | Command ID | Scoring s |
| --- | --- | --- | --- | --- |
| wikitext2 | phasecert | 7.0883 PPL | 12 | 8.75 |
| wikitext2 | q5_k | 7.0383 PPL | 13 | 8.01 |
| c4 | phasecert | 19.3306 PPL | 15 | 9.38 |
| c4 | q5_k | 19.2574 PPL | 16 | 8.85 |
| piqa | phasecert | 5/6 correct | 17 | 3.62 |
| piqa | q5_k | 5/6 correct | 18 | 3.78 |
| hellaswag | phasecert | 4/6 correct | 24 | 3.83 |
| hellaswag | q5_k | 4/6 correct | 25 | 4.79 |
| arc_easy | phasecert | 6/6 correct | 26 | 4.32 |
| arc_easy | q5_k | 6/6 correct | 27 | 4.04 |

## Activation sensitivity

Map `d3167c35c1df` has six Q4_K and 22 Q5_K blocks. It changed 6 blocks and its file has 1,368,114,208 bytes (+0 bytes relative to PhaseCert). Activation scoring is diagonal, using verified TRAIN token IDs, and the GGUF pack uses data-free rounding.

## CPU GPTQ/AWQ smoke

torch-cpu setup failed; GPTQ and AWQ use this shared environment.
- torch-cpu (timed out at the 360 s limit)
- Ranged recovery (Could not verify HTTP range 0-8388607 for torch-2.6.0+cpu-cp310-cp310-win_amd64.whl)

## Memory-repair smoke

- **penalty_only** considered q8_0, phasecert, returned q8_0, and recorded independent deployment status completed over cap.
- **hard_verified** considered q8_0, phasecert, returned phasecert, and recorded independent deployment status completed within cap.

## Stage time

| Stage | Status | Wall s | Reason |
| --- | --- | --- | --- |
| repeat | complete | 246.08 |  |
| quality | blocked | 90.83 | Two invalid attempts for 6f5140012810427782832e69dc41571e4973fbcf98c15c21ada1865ee203a416: [{'command_id': 19, 'reason': 'Multiple-choice raw output is incomplete or reordered'}, {'command_id': 20, 'reason': 'Multiple-choice raw output is incomplete or reordered'}] |
| quality | complete | 45.20 |  |
| activation | blocked | 338.39 | Two invalid attempts for 4844b106c11c30ca8f21d16024faed25349091587648fa6c1b6fd5f5f07b7a2d: [{'command_id': 31, 'reason': 'Activation collector did not confirm the exact chunk protocol'}, {'command_id': 32, 'reason': 'Activation collector did not confirm the exact chunk protocol'}] |
| activation | complete | 207.11 |  |
| repair | complete | 338.90 |  |

## Seed-level study

Use the independent calibration draw as the paired unit. Build the calibration logits and score table for each draw. The pinned runtime, input definitions, encoded sizes, uniform packs, and identical data-free GGUFs can be reused. Key deterministic evaluation by exact artifact hash and identical task inputs. Run independent deployment checks on both arms' outputs in the same seed block.
Use paired Wilcoxon on fresh deployment headroom for pairs with both numeric measurements. Use signed headroom differences for Win/Tie/Loss with a declared practical tie band, and exact McNemar for pairs with classifiable OOM outcomes. Report exclusions and no-output outcomes over all seed pairs. The one smoke pair and the repeated requests are descriptive.
