# Result: our mixed files with memory mapping on

## Summary

- **Memory mapping reverses the result of all 14 cases.** MB means 1,000,000 bytes.
- **Group A (1,700 MB proposals): 0 of 7 fit with mapping off, 7 of 7 fit with mapping on.** Peak about 1,703 MB off, 1,455 to 1,456 MB on.
- **Group B (accepted 1,500 MB files): 7 of 7 fit with mapping off, 0 of 7 fit with mapping on.** Peak about 1,498 MB off, 1,698 MB on.
- All 14 peak predictions held. The limit was 12 MB and the largest error was 0.84 MB. All 14 fit predictions were right.
- The rule "file size + 190.8 MB" fails with mapping on: 244 MB too high for group A and 203 MB too low for group B.
- So our memory limits hold only with `--load-mode none`. llama.cpp's default is mapping on.
- Group B is seven draws but six different files: draws 2026121606 and 2026121609 have the same file.

## Every file

| Group and draw | Blocks Q4_K / Q5_K / Q6_K | Size (MB) | Peak without mapping (MB) | Predicted with mapping (MB) | Measured with mapping (MB) | Fits its limit | Committed (MB) | Short / long (tok/s) |
|---|---|---|---|---|---|---|---|---|
| A-2026121603 | 0 / 11 / 17 | 1,508.9 | 1,702.9 | 1,455.0 | **1,455.5** | yes | 258.0 | 17.9 / 16.6 |
| A-2026121604 | 0 / 11 / 17 | 1,508.9 | 1,702.7 | 1,454.7 | **1,455.5** | yes | 258.0 | 17.8 / 16.6 |
| A-2026121605 | 0 / 11 / 17 | 1,508.9 | 1,702.7 | 1,454.8 | **1,455.4** | yes | 258.0 | 17.5 / 16.4 |
| A-2026121606 | 0 / 11 / 17 | 1,508.9 | 1,702.8 | 1,454.8 | **1,455.7** | yes | 258.1 | 17.6 / 16.4 |
| A-2026121607 | 0 / 11 / 17 | 1,508.9 | 1,703.0 | 1,455.1 | **1,455.5** | yes | 258.0 | 17.8 / 16.5 |
| A-2026121609 | 0 / 11 / 17 | 1,508.9 | 1,702.9 | 1,454.9 | **1,455.5** | yes | 258.0 | 17.7 / 16.5 |
| A-2026121610 | 0 / 11 / 17 | 1,508.9 | 1,703.2 | 1,455.3 | **1,455.7** | yes | 258.3 | 17.8 / 16.4 |
| B-2026121603 | 17 / 11 / 0 | 1,303.8 | 1,497.9 | 1,697.4 | **1,698.1** | no | 706.2 | 18.4 / 17.9 |
| B-2026121604 | 17 / 11 / 0 | 1,303.8 | 1,497.8 | 1,697.3 | **1,697.9** | no | 706.1 | 19.2 / 17.8 |
| B-2026121605 | 17 / 11 / 0 | 1,303.8 | 1,497.9 | 1,697.4 | **1,698.0** | no | 706.4 | 19.3 / 18.0 |
| B-2026121606 | 17 / 11 / 0 | 1,303.8 | 1,497.6 | 1,697.1 | **1,697.9** | no | 706.2 | 19.2 / 17.8 |
| B-2026121607 | 17 / 11 / 0 | 1,303.8 | 1,498.1 | 1,697.6 | **1,697.6** | no | 706.1 | 19.2 / 17.9 |
| B-2026121609 | 17 / 11 / 0 | 1,303.8 | 1,497.9 | 1,697.4 | **1,698.2** | no | 706.2 | 19.3 / 18.0 |
| B-2026121610 | 17 / 11 / 0 | 1,303.8 | 1,498.3 | 1,697.8 | **1,698.3** | no | 706.2 | 19.3 / 18.0 |

Means of two visits, build b12900, 8 threads, context 1,280. The limit is 1,700 MB for group A and 1,500 MB for group B. A file fits if both visits stay within the limit. The peaks without mapping are the earlier saved ones (one visit per file in group A, two in group B). The two visits of a file differ by at most 0.9 MB.

**Why it reverses.** With mapping, about 248 MB of token embedding is hardly read, so it does not count. That is all that changes for group A. In group B, the 17 Q4_K blocks are copied into a second, repacked buffer (447.5 MB) while their original pages also count.

**Controls with mapping off, on the same morning:** A-2026121603 peaked at 1,702.7 MB (earlier 1,702.9) and does not fit 1,700 MB. B-2026121603 peaked at 1,498.2 MB (earlier 1,497.9) and fits 1,500 MB. So the reversal comes from the loading mode, not from a change in the computer. Their speeds, 17.8 / 16.6 and 19.3 / 17.9 tok/s, are the same as with mapping.

**Committed memory** is about 258 MB for group A and 706 MB for group B with mapping, against 1,761 and 1,556 MB in the two controls. All 14 predictions of it held (limit 10 MB, largest error 1.4 MB). It leaves out mapped file pages, so it does not show how much memory the model uses while it runs.

**How to read group B.** The original pages of the repacked blocks are not needed after loading, and Windows can drop them when memory is short. The peak working set therefore overstates what these files need. We did not test this under memory pressure. By our own rule, which uses the peak working set, they do not fit.

## The rule "file size + 190.8 MB" with mapping on

| Group | Rule gives (MB) | Mean measured peak (MB) | Rule minus measured, mean (range) |
|---|---|---|---|
| A | 1,699.7 | 1,455.5 | +244.1 MB (+243.9 to +244.3) |
| B | 1,494.6 | 1,698.0 | -203.4 MB (-203.7 to -203.1) |

No single constant can work with mapping on, because the two groups miss in opposite directions. The number of Q4_K blocks has to be in the rule.

## What went wrong or was not run

- **Nothing failed.** All 28 visits and both controls were valid on the first attempt, between 10:21 and 10:51.
- **Group A had been deleted.** All seven files were rebuilt with their recorded commands and match their recorded SHA-256.
- **Other programs were open.** Kilo, Edge, Telegram, WhatsApp and VS Code were running at the start (total processor load 5.6%, see `conditions.json`). One short progress check, which only read the log, ran at 10:28 during a visit. The peak is counted for the server process alone. The speeds agree between rounds within about 0.8 tok/s, except for one short-prompt value in B-2026121603 (17.6 against 19.3).
- **Limits:** one computer, Windows, one build and one model. Whether 1,500 MB files with fewer Q4_K blocks would fit with mapping on was not tested.

Tables: `results.csv`, `visits.csv`, `predictions.csv`.
