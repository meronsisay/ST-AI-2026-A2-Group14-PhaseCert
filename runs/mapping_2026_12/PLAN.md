# Plan: our mixed files with memory mapping on

Written and committed before the first visit. MB means 1,000,000 bytes. **No visit starts after 11:20 on 27 December 2026 (UTC+3).**

**Question.** All our memory limits were tested with mapping off, but llama.cpp turns it on by default. Do our mixed files still fit, or not fit, when it is on?

## Files

- **Group A:** the first proposal at 1,700 MB of each of the seven draws. All seven were rejected without mapping. The files had been deleted, so they were rebuilt in `models/mapping_2026_12/` with their recorded command. All seven match their recorded SHA-256.
- **Group B:** the accepted file at 1,500 MB of each of the seven draws, still on disk. **Draws 2026121606 and 2026121609 have the same file.** So group B has seven draws but six different files. Both draws keep their own visits.

The full hashes are in `files.json` and `predictions.csv`.

## Predictions

Peak with mapping = earlier peak without mapping - token embedding (247.96 MB, hardly read) + repacked copy of the Q4_K blocks (447.5 MB for 17 blocks). The block counts and sizes were read from the tensors of each file and agree with the recorded maps and with the expected values in the request.

| File | Blocks Q4_K / Q5_K / Q6_K | Size (MB) | Peak without mapping (MB) | Predicted peak (MB) | Predicted result | Predicted commit (MB) | SHA-256 |
|---|---|---|---|---|---|---|---|
| A-2026121603 | 0 / 11 / 17 | 1,508.9 | 1,702.9 | 1,455.0 | fits 1700 | 257.5 | `9d6cf3e18c41` |
| A-2026121604 | 0 / 11 / 17 | 1,508.9 | 1,702.7 | 1,454.7 | fits 1700 | 257.3 | `f9bdbffc6cae` |
| A-2026121605 | 0 / 11 / 17 | 1,508.9 | 1,702.7 | 1,454.8 | fits 1700 | 257.3 | `0eda6bf0bd76` |
| A-2026121606 | 0 / 11 / 17 | 1,508.9 | 1,702.8 | 1,454.8 | fits 1700 | 257.4 | `edacfcab2c63` |
| A-2026121607 | 0 / 11 / 17 | 1,508.9 | 1,703.0 | 1,455.1 | fits 1700 | 257.6 | `f72b7f280a29` |
| A-2026121609 | 0 / 11 / 17 | 1,508.9 | 1,702.9 | 1,454.9 | fits 1700 | 257.5 | `fde9a0671571` |
| A-2026121610 | 0 / 11 / 17 | 1,508.9 | 1,703.2 | 1,455.3 | fits 1700 | 257.8 | `f5b9e97a0bc8` |
| B-2026121603 | 17 / 11 / 0 | 1,303.8 | 1,497.9 | 1,697.4 | does not fit 1500 | 705.1 | `6c82e0e9c4e5` |
| B-2026121604 | 17 / 11 / 0 | 1,303.8 | 1,497.8 | 1,697.3 | does not fit 1500 | 704.9 | `be676b38b52b` |
| B-2026121605 | 17 / 11 / 0 | 1,303.8 | 1,497.9 | 1,697.4 | does not fit 1500 | 705.0 | `528078fc3aa2` |
| B-2026121606 | 17 / 11 / 0 | 1,303.8 | 1,497.6 | 1,697.1 | does not fit 1500 | 704.8 | `0a77b1a58702` |
| B-2026121607 | 17 / 11 / 0 | 1,303.8 | 1,498.1 | 1,697.6 | does not fit 1500 | 705.2 | `492b3b6dd71e` |
| B-2026121609 | 17 / 11 / 0 | 1,303.8 | 1,497.9 | 1,697.4 | does not fit 1500 | 705.1 | `0a77b1a58702` |
| B-2026121610 | 17 / 11 / 0 | 1,303.8 | 1,498.3 | 1,697.8 | does not fit 1500 | 705.4 | `cf9437b37a7e` |

- **A peak prediction holds** if the mean of the file's visits is within 12 MB. A commit prediction (the rule of Part 1 of the review task) holds within 10 MB.
- **The fit is judged separately:** a file fits if the peak of every visit is at most its limit. Expected: all of group A fit 1,700 MB, none of group B fits 1,500 MB.
- For each group we also report how far the simple rule "file size + 190.8 MB" is from the measured peak.

## Runs

Two visits per file with `--load-mode mmap`, then two controls with mapping off. Build b12900, 8 threads, context 1,280, one slot, the usual ten requests with the frozen token IDs. Peak = PeakWorkingSetSize of the server process. Code: `tools/mapping_visits.py`, which uses the unchanged `visit()` of `tools/review_visits.py`; analysis: `tools/mapping_analysis.py`. Names below leave out "2026121".

- **Round 1:** A-607, A-603, B-604, A-606, A-605, B-603, A-610, B-606, A-609, B-605, B-610, A-604, B-607, B-609
- **Round 2:** A-609, B-607, B-604, A-604, A-605, A-603, B-603, B-605, B-609, A-610, A-607, B-610, A-606, B-606
- **Controls, mapping off:** A-603, B-603

An invalid visit is retried once and kept. Nothing of ours runs during a visit. Predictions are not changed after the first visit.
