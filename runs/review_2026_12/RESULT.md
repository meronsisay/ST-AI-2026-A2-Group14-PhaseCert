# Result: closing the last gaps in the review

All five parts were run between the evening of 26 December and 05:32 on 27 December 2026. MB means 1,000,000 bytes. Every plan was committed before its first run, and all 44 memory visits and processes were valid on the first attempt.

## Summary

1. **Memory mapping reverses the ranking.** With llama.cpp's default mapping, Q4_K has the smallest file but the highest peak (1,919 MB), and Q5_K has the lowest (1,350 MB). Our memory limits therefore hold only with mapping off. Filling the context adds 8.2 MB, inside the predictor's limit.
2. **On the test split, our exact maps lose slightly to Q5_K_M.** Perplexity is 0.17% higher (95% interval 0.10 to 0.24). They beat uniform Q5_K by 0.15% (0.08 to 0.22). We had predicted no difference in either case. A gain of 0.2% over uniform Q5_K is not ruled out, but only just.
3. **On Llama-3.2-1B, no significant difference** between our map and Q5_K_M or uniform Q5_K. The test is too coarse to exclude differences of 0.2%, and it uses one calibration draw.
4. **OpenVINO's default pipeline does not fit any of our memory limits.** Its 4-bit model is a 910 MB file but peaks at 2,157 MB, and its perplexity is about 7% higher than uniform Q4_K, whose file is larger. No mixed model was built, as the plan required.
5. **The frozen memory formula works on a fourth model.** For Qwen3-0.6B its mean error is 1.2 MB and its largest 1.5 MB, with nothing refitted.

**Two points for the paper.** The claim "no difference from Q5_K_M" does not hold on the test split. And the FP16 file from Qwen that all our 1.5B files start from is not the plain model: its weights are rescaled and partly cut off, in the way AWQ preparation does it. Comparisons between our files stay fair, but the source must be described correctly.

## Part 1. Memory mapping and filled contexts

**All predictions held.** All 16 visits were valid on the first attempt.

### Memory mapping

**Turning on memory mapping, llama.cpp's default, reverses the ranking.** Q4_K has the smallest file but the highest peak of the four, 1,919 MB, because its original pages and its repacked copy both count. The other three formats need about 248 MB less than without mapping, because most of the token embedding is never read.

| File | File size (MB) | Peak without mapping (MB) | Predicted peak with mapping (MB) | Measured peak (MB) | Predicted commit (MB) | Measured commit (MB) |
|---|---|---|---|---|---|---|
| Q4_K | 1,239.4 | 1,430.2 | 1,920.3 | **1,919.1** | 991.2 | 991.9 |
| Q5_K | 1,403.2 | 1,597.6 | 1,350.7 | **1,349.9** | 257.9 | 257.9 |
| Q6_K | 1,577.2 | 1,771.6 | 1,524.7 | **1,523.7** | 257.9 | 258.2 |
| Q8_0 | 1,894.5 | 2,085.3 | 1,838.4 | **1,837.1** | 254.2 | 254.2 |

Means of three visits, 8 threads, context 1,280. The peaks without mapping are the formula's values, which match the earlier visits within 0.8 MB.

**Which figure should a user with a memory limit look at? The peak working set.** It counts all the memory the process touches, including mapped pages of the model file.

- **The commit alone is misleading here.** It leaves out mapped file pages. It shows 258 MB for Q5_K, but the other 1,092 MB or so of the peak is mostly weights that are read for every token. If they do not fit, Windows has to read them from disk again and again.
- **For Q4_K, the peak working set overstates what is needed.** After loading, the 737 MB of original pages that were repacked are not used again. Windows can drop them when memory is short. By subtraction, about 1,182 MB is needed while running. We did not test this under memory pressure.
- **The commit matters for limits on committed memory**, such as some job or container limits. It cannot be dropped.
- **Our memory limits apply only with mapping off.** With mapping on, uniform Q4_K does not fit 1,500, 1,600 or 1,700 MB by peak working set, while uniform Q5_K fits all three.

### Filled context

| File | Peak with short prompts (MB) | Predicted (MB) | Measured (MB) | Increase (MB) | Largest increase allowed (MB) |
|---|---|---|---|---|---|
| Q4_K | 1,628.8 | 1,635.8 | 1,637.0 | +8.2 | 8.4 |
| Q5_K | 1,795.9 | 1,803.0 | 1,804.1 | +8.2 | 8.4 |

Means of two visits, one prompt of 7,900 tokens, context 8,192, no mapping. The increase stayed within the predictor's limit of 1 KB per token of context. The point prediction (+7.0 MB) was 1.1 MB too low.

Tables: `part1_results.csv`, `part1_visits.csv`, `part1_predictions.csv`.

## Part 2. The main quality claim on the WikiText-2 test split

**Both main predictions were wrong. We had predicted no difference in either comparison.** On all 583 test windows:

- **Our exact maps are slightly worse than Q5_K_M:** perplexity is 0.17% higher (95% interval 0.10 to 0.24, Holm p = 0.0004). This goes against us.
- **Our exact maps are slightly better than uniform Q5_K** with the same matrix and the same embedding and output formats: 0.15% lower (interval -0.22 to -0.08, Holm p = 0.0004).
- **The interval does not rule out a gain of 0.2%**, because its lower end is -0.217%. It does rule out any gain clearly larger than that.

| Model | Perplexity | Prediction |
|---|---|---|
| Q5_K_M with the matrix | **10.2998** | |
| Our exact maps, mean of seven | 10.3172 (single maps 10.3080 to 10.3270) | no difference from Q5_K_M or uniform Q5_K: **both wrong** |
| Uniform Q5_K with the matrix | 10.3325 | |
| Our 1,500 MB file, no matrix | 10.4967 | between Q5_K_M and uniform Q4_K: held |
| Uniform Q4_K, no matrix | 10.7457 | |

**Every one of the seven maps is worse than Q5_K_M and better than uniform Q5_K.** So the ranking is clear, but the whole range from uniform Q5_K to Q5_K_M is only 0.32%. The practical conclusion stays the same: at this size, the choice of block map changes perplexity by a few tenths of a percent, and the ready-made Q5_K_M is the best of the three.

**Secondary tests.** Our 1,500 MB file is 2.32% better than uniform Q4_K (interval 2.11 to 2.52) and 1.91% worse than Q5_K_M (1.71 to 2.12), both with Holm p = 0.0004. This compares our file without a matrix to a larger file with one.

**Checks.** Blocks of 4 and 64 windows, and leaving out the first 20 windows, give the same conclusions. The differences change by at most 0.04 percentage points, and every one of them stays significant.

**Limits.** One model and one text source. The first 20 test windows had been seen by the full-precision model on 1 December, but by no compressed file. The C4 half was not run, because no reserved C4 test data exists here. The resampling covers the choice of windows. It treats the seven maps as fixed.

Tables: `part2_scores.csv`, `part2_tests.csv`, `part2_windows.csv`.

## A finding along the way: our "FP16" source is not the plain model

**The FP16 GGUF file from Qwen, which all our 1.5B files are built from, does not hold the same weights as the FP16 model that OpenVINO published.** This came up while preparing Part 4.

- **Identical:** the token embedding (first eight rows compared here, and the first 245 MB in an earlier check) and all 84 bias vectors.
- **Rescaled:** the layer norms differ in all 28 blocks. In the two blocks we sampled, the query, key, value and gate matrices are rescaled by column, and the norm before them cancels this to within about 0.02%. The other two feed-forward matrices differ as well.
- **Cut off:** in the two sampled attention output matrices, about 2% of the values are smaller in our file, and the rest are identical. This part does change the model's behaviour. We did not measure by how much.

This pattern is what AWQ-style scaling and clipping before quantization produces. That is our reading. We have not found a statement from Qwen.

**What it means for the paper.** All our 1.5B files start from this same source, so comparisons between them stay fair. But the reference should be called Qwen's FP16 GGUF, not the original weights. The phrase "data-free" also needs care, because this kind of preparation normally uses calibration text. We did not check the Qwen 3B files.

Evidence: `part4_source.json`, `part4_weights.csv`.

## Part 3. The same question on Llama-3.2-1B-Instruct

**No significant difference in quality, as predicted.** The memory prediction held for three of the four files. All 8 visits were valid on the first attempt.

**The exact map is not uniform:** 14 blocks in Q5_K, and blocks 1 and 15 in Q6_K. Block 1 is by far the most sensitive: moving it alone to Q5_K costs 0.0077 in KL, against 0.0006 to 0.0014 for the others. The map's summed KL is 0.0130, against 0.0198 for uniform Q5_K, but this 34% improvement did not become a significant gain in perplexity.

| File (all with the matrix) | Size (MB) | Overhead predicted (MB) | Overhead measured (MB) | Peak (MB) | WikiText-2 | C4 |
|---|---|---|---|---|---|---|
| Q5_K_M | 911.5 | 217.8 | 216.9 | 1,128.4 | 13.244 | 28.254 |
| Our exact map | 908.7 | 217.8 | 217.1 | 1,125.8 | 13.272 | 28.225 |
| Uniform Q5_K | 892.6 | 217.8 | 217.1 | 1,109.7 | 13.299 | 28.266 |
| Uniform Q4_K | 770.9 | 217.8 | **214.2 (missed)** | 985.1 | 13.769 | 28.823 |

| Our map against | Text | Predicted | Difference in perplexity | 95% interval | Holm p |
|---|---|---|---|---|---|
| Q5_K_M | WikiText-2 | none | +0.21% | -0.02 to +0.47 | 0.31 |
| Q5_K_M | C4 | none | -0.10% | -0.42 to +0.20 | 0.99 |
| Uniform Q5_K | WikiText-2 | none | -0.20% | -0.51 to +0.10 | 0.61 |
| Uniform Q5_K | C4 | none | -0.15% | -0.60 to +0.28 | 0.99 |

Negative favours our map. None of the six accuracy tests is significant either (smallest Holm p = 0.60).

- **This is not proof that the files are equal.** With 32 windows per text, the intervals are too wide to exclude differences of 0.2%, the size found on the Qwen test split in Part 2. The WikiText-2 differences even have the same signs as there.
- **The Q4_K memory miss.** The overhead was 3.6 MB below the prediction, which allowed 1.5 MB. The miss equals the 3.63 MB that the formula adds for the workspace of eight threads. We assumed the shared Q6_K embedding would use that workspace. It appears not to when it is the only such matrix in the file. We did not trace this in the code, and the formula was not changed.
- **Limits:** one calibration draw, so nothing can be said about differences between draws, and one small Llama model.

Tables: `part3_kl.csv`, `part3_files.csv`, `part3_tests.csv`.

## Part 4. OpenVINO and NNCF

**Both predictions held. OpenVINO needs far more memory than its file size suggests, and no model fits 1,500, 1,600 or 1,700 MB.** OpenVINO and GenAI 2026.4.1, the normal `LLMPipeline` with default settings, 8 threads, the same requests as for llama.cpp, three processes each.

| Model | File (MB) | Peak predicted | Peak (MB) | Peak commit (MB) | WikiText-2 | C4 | Short / long (tok/s) |
|---|---|---|---|---|---|---|---|
| 4-bit, ready-made | 909.9 | at least 1,210 | **2,156.6** | 1,833.2 | 11.319 | 24.604 | 21.9 / 19.4 |
| The same, mapping off | 909.9 | | 2,161.6 | 2,730.5 | | | 22.1 / 20.1 |
| 4-bit, from our weights | 909.7 | as ready-made | **2,169.4** | 1,840.1 | 10.904 | 24.319 | 20.8 / 18.9 |
| 8-bit, from our weights | 1,546.3 | | **3,402.8** | 2,422.7 | 9.989 | 22.341 | 15.1 / 14.1 |
| llama.cpp uniform Q4_K, no mapping | 1,239.4 | | 1,430.2 | | 10.550 | 23.047 | |

- **The memory stays in use.** It is almost the same at the end as at the peak, so it is not a short spike while loading. The Python process itself takes 47 MB before the model is loaded.
- **Perplexity against uniform Q4_K, predicted higher:** ready-made 4-bit +7.3% on WikiText-2 (interval 5.4 to 9.3) and +6.8% on C4 (4.8 to 8.8); from our weights +3.4% (1.9 to 4.8) and +5.5% (4.2 to 7.0). All four have Holm p = 0.0008.
- **This compares tools, not allocation methods.** The OpenVINO files are 27% smaller, use groups of 128 weights instead of 32, and the ready-made one starts from the plain weights.
- **Scoring check: passed.** Our weights in 8 bits score within 0.11% (WikiText-2) and 0.47% (C4) of the known uniform Q8_0 values. The limit was 1%.
- **Mixed 4/8-bit model: not built.** The 4-bit model alone is above the 1,490 MB target, so the rule in the plan applied.
- **Limit:** default settings only. We did not look for OpenVINO settings that use less memory, so this does not show that it cannot use less.

Tables: `part4_models.csv`, `part4_visits.csv`, `part4_tests.csv`.

## Part 5. Memory of a fourth model, Qwen3-0.6B

**The frozen formula met its target on a model family it had not seen.** The expectation that it would fit better than on Llama also held.

| File | Size (MB) | Peak predicted, frozen (MB) | Peak measured (MB) | Error, frozen (MB) | Error after one Q4_K visit (MB) |
|---|---|---|---|---|---|
| Q4_K | 584.6 | 844.0 | 842.6 | +1.4 | -0.1 |
| Q5_K | 639.6 | 902.7 | 901.8 | +0.9 | -0.6 |
| Q6_K | 698.1 | 961.2 | 960.3 | +0.9 | -0.5 |
| Q8_0 | 804.8 | 1,064.2 | 1,062.8 | +1.5 | +0.0 |
| **Mean / largest absolute error** | | | | **1.17 / 1.48** | **0.32 / 0.65** |

The target was a mean of at most 2 MB and no error above 5 MB. Two visits per file. The calibration visit is not counted in the last column.

**Limit:** Qwen3 uses the same vocabulary size and tokenizer family as Qwen2.5. Together with the Llama result (a base 18 MB higher), this fits the idea that the base depends on the tokenizer, but we did not test that directly.

Tables: `part5_results.csv`, `part5_visits.csv`, `part5_predictions.csv`.

## What went wrong

- **Predictions that failed:** both main quality predictions in Part 2, and the memory of Llama uniform Q4_K in Part 3 (3.6 MB too high).
- **The deadline had passed.** The request arrived at 23:28, after its 18:00 stop. The author set a new stop at 09:00.
- **Slow Wi-Fi.** The FP16 OpenVINO model (3.1 GB) could not be downloaded. The attempt to rebuild it from our own file led to the finding about the FP16 source. The Part 4 plan was changed and committed before any Part 4 run.
- **A wrong check for usage reporting** in our Part 4 code stopped the first rehearsal. The package that sends reports was never installed there. The check was corrected before the real run.
- **Scoring was slower for two files** in Part 2 (20 to 22 minutes instead of 14), because models for later parts were being built at the same time. This does not affect the scores, and no speed was measured then.

## What was not run

- **The C4 half of Part 2:** no reserved C4 test data exists on this computer.
- **The mixed OpenVINO model:** excluded by the plan's rule, see Part 4.
- **More Llama draws:** one draw was planned.
- **Not checked:** whether the Qwen 3B files also start from rescaled weights, and memory mapping under real memory pressure.
