# Plan: close the last gaps in the review

Each part is written and committed before its first run. MB means 1,000,000 bytes. **All runs stop at 09:00 on Sunday 27 December 2026 (UTC+3)**, and nothing starts after 08:49. The request said 18:00 on Saturday, but it arrived at 23:28 that evening, so the author set a new time. The author also approved scoring the WikiText-2 test split, the downloads for parts 4 and 5, and deleting ten rebuildable model files if space runs out.

## Part 1. Memory mapping and filled contexts

Build b12900, Windows, 8 threads, one slot. The code is `tools/review_visits.py`, which follows `tools/predictor_runs.py`. Every prediction is in `part1_predictions.csv`. An invalid visit is retried once.

**Rehearsal.** One run of each kind checks the code. No peak is read.

### Memory mapping: 12 visits

Uniform 1.5B Q4_K, Q5_K, Q6_K and Q8_0 with `--load-mode mmap`, three visits each in three mixed rounds, context 1,280, the usual ten requests. The default mode, `auto`, also uses mapping on this computer.

What the source says (`llama-mmap.cpp`, `llama-model-loader.cpp`):

- The whole file is mapped and Windows is asked to prefetch it. Prefetching should fill the file cache, not the working set. A page counts for the process once the process touches it.
- Q5_K, Q6_K and Q8_0 matrices are used directly from the mapped file. Of the token embedding (248 MB), only the rows of the tokens used are read. So the peak should be **lower** than without mapping, by about the size of the embedding.
- Q4_K matrices are read from the mapped file and copied into a separate repacked buffer (737 MB). On Windows, the part of the file that is no longer needed is not unmapped (`unmap_fragment` is empty). So both copies should count.

| File | Peak without mapping (MB) | Predicted peak with mapping (MB) | Predicted peak commit (MB) |
|---|---|---|---|
| Q4_K | 1,430 | 1,920 | 991 |
| Q5_K | 1,598 | 1,351 | 258 |
| Q6_K | 1,772 | 1,525 | 258 |
| Q8_0 | 2,085 | 1,838 | 254 |

A peak holds if the mean is within 12 MB, and a commit value if it is within 10 MB. **If the prefetched pages do count for the process, each peak will be about 247 MB higher.** The ranking would change either way: with mapping, Q4_K should need the most memory of the four, although its file is the smallest.

The measured working set and commit then decide which figure a user with a memory limit should look at. The expected answer: the commit is memory that cannot be dropped, while mapped file pages can be dropped and read again, at a cost in speed.

### Filled context: 4 visits

Q4_K and Q5_K, no mapping, context 8,192, one request with a prompt of 7,900 tokens and 64 generated tokens, two visits each. The comparison is with the mean peaks of the same setting with short prompts, measured earlier today: 1,628.80 MB (Q4_K) and 1,795.92 MB (Q5_K).

- **Prediction:** the attention mask adds 1,024 bytes for each token beyond the 1,088 that the normal prompts fill: **+7.0 MB, within 2 MB**. That gives 1,635.8 and 1,803.0 MB.
- The predictor's stated maximum is 1 KB per token of context, so the increase should not exceed 8.4 MB.

## Part 2. The main quality claim on the WikiText-2 test split

Code: `tools/review_quality.py` and `tools/review_quality_analysis.py`. All 583 complete 512-token windows of `data/wiki.test.raw` (SHA-256 `bbf94c53…`), the last 255 tokens of each scored, as before. The window count is in `test_windows.json`.

**The split is almost untouched, not fully.** On 1 December, its first 20 windows were run once with the full-precision model to save a reference. No compressed file was scored on it, and no choice used it. Every test is therefore also shown without those 20 windows. **C4:** no reserved C4 test data exists here, only the validation text, so the C4 half is not run.

**Files, in this order:** (1) Q5_K_M with the matrix; (2) uniform Q5_K with the matrix and the formats of Q5_K_M (group C); (3) our exact maps of draws 2026121603, 2026121604 and 2026121605 (group B); (4) uniform Q4_K without a matrix, then our 1,500 MB file without a matrix of draw 2026121603; (5) the exact maps of draws 2026121606, 2026121607, 2026121609 and 2026121610. Deleted files are rebuilt with their recorded command, must match their recorded SHA-256, and are deleted again after scoring. A failed file is retried once. No file starts with less than 35 minutes left.

**One change from the earlier scorer settings:** `--ppl-output-type 1`, which prints the running mean loss with six decimals. With the default output, rounding errors would grow to about 0.002 per window at the end of a text this long. A check on four validation windows gave the same perplexity as the saved score (7.0489).

**Analysis**

- **Main tests:** group B against Q5_K_M, and group B against group C, on the mean loss per window. The finished B maps (at least three) are averaged window by window.
- Circular blocks of 16 neighbouring windows, 10,000 resamples, seed 20261227, two-sided, Holm over the two main tests. The same is shown for blocks of 4 and 64.
- **The 0.2% question:** the gain of B over C is ruled out if the lower end of the 95% interval (blocks of 16) is above -0.2%.
- **Secondary:** our 1,500 MB file against uniform Q4_K and against Q5_K_M, with their own Holm correction. Extra, without a claim: Q5_K_M against group C.

**Predictions:** no difference between B and Q5_K_M, or between B and C, after correction. Our 1,500 MB file has lower perplexity than uniform Q4_K and higher than Q5_K_M.

## Part 3. The same question on Llama-3.2-1B-Instruct

Code: `tools/review_llama.py` and `tools/review_llama_analysis.py`. Source: the FP16 file already on this computer. **One calibration draw only**, so the result says nothing about differences between draws.

1. **Importance matrix** from the 20 windows of WikiText-2 training text of draw 2026121603, tokenised for this model, with the settings used for Qwen.
2. **KL table:** 48 single-block changes from Q8_0 (16 blocks, to Q4_K, Q5_K and Q6_K), on the same 20 windows against the FP16 model. As for Qwen, these files are built without the matrix, with a Q8_0 embedding, and the KL of the all-Q8_0 file is subtracted.
3. **Four files, all with the matrix:** llama.cpp's Q5_K_M; uniform Q5_K; our exact map; uniform Q4_K. The last three use the embedding format that llama.cpp picks for Q5_K_M (the embedding is shared with the output). Our map may be no larger than the Q5_K_M file. It is found by dynamic programming over the KL table in whole units of 0.000001 and must match a MILP solution. A uniform result is kept and reported.
4. **Scores** on the expanded panel: the same texts and items, tokenised for this model (32 windows per corpus, 256 items per task).
5. **Two deployment visits per file:** context 1,280, 8 threads, no mapping.

**Tests:** our map against Q5_K_M and against uniform Q5_K, with the earlier bootstrap (10,000 resamples of windows or items). The main family is perplexity on both corpora for both comparisons (four tests, Holm). The three accuracy tasks form a second family (six tests, Holm).

**Predictions:** no significant difference in perplexity in either comparison. The peak overhead of all four files is **217.8 MB, within 1.5 MB**: the frozen formula with the base from the single Llama calibration visit in the predictor test (100.41 MB). This includes Q4_K, because its shared embedding should be stored in Q6_K, which uses the tiled path.

## Part 4. OpenVINO and NNCF

Code: `tools/review_openvino.py`, `review_openvino_child.py` and `review_openvino_analysis.py`. OpenVINO and GenAI 2026.4.1 and NNCF 3.4.0, in a separate environment. The usage-reporting package `openvino-telemetry` is removed, and NNCF must report that it is off.

- **Models:** the ready-made `OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov` (INT4_SYM, ratio 1, groups of 128); an 8-bit model made here with NNCF (INT8_ASYM) from `OpenVINO/Qwen2.5-1.5B-Instruct-fp16-ov`; and a mixed 4/8-bit model made here (INT4_SYM, groups of 128). Without the original weights on disk, the FP16 OpenVINO model is the source.
- **Memory:** the whole model in OpenVINO GenAI's normal `LLMPipeline`, with default settings and 8 threads, and the same token IDs, order and 64 generated tokens as the llama.cpp visits. Three fresh processes each. The INT4 model is also measured with mapping off. The process is Python, so its size before loading is reported too.
- **Ratio of the mixed model:** read off the straight line between the measured peaks of the 4-bit and 8-bit models, aiming at 1,490 MB. If the measured peak is more than 25 MB away, the ratio is corrected once. Both tries are reported. If the 4-bit model already peaks above 1,490 MB, no mixed model is built.
- **Scores:** WikiText-2 and C4, the 32 windows each of the expanded panel with the saved token IDs, last 255 tokens scored, through the full model.
- **Check of the scoring:** the 8-bit model in 32-bit arithmetic must be within 1% of the known perplexity of our uniform Q8_0 file on both corpora. If not, only memory is reported.
- **Tests:** INT4 against uniform Q4_K, and the last mixed model against our 1,500 MB files (mean of seven draws). Paired bootstrap over windows, Holm over all tests. The formats differ in more than the bit map, so these compare tools, not allocation methods.

**Predictions:** OpenVINO converts weights to its own layout while loading, so its peak will be well above its file size: at least 300 MB above for INT4. The INT4 model has higher perplexity than uniform Q4_K, because its groups are larger (128 against 32).

**Change on 27 December, 02:00, before any Part 4 run.** The FP16 OpenVINO model would not have arrived in time over the slow Wi-Fi. While trying to rebuild it from our FP16 GGUF file, we found that the two do not hold the same weights (`part4_source.json`, `part4_weights.csv`; code `tools/review_openvino_source.py`). Qwen's FP16 GGUF file, the source of all our 1.5B files, has rescaled and partly clipped matrices. So:

- The source for the 8-bit and mixed models is now the published OpenVINO graph filled with **our** FP16 GGUF weights. This makes the comparison with our files fairer, because both start from the same weights. The check against uniform Q8_0 stays as it was.
- One model is added: `int4-own`, 4-bit with the same settings as the ready-made model, but from our weights. Three memory processes, the same scores, and a test against uniform Q4_K. The ready-made INT4 model comes from the plain weights, so its score differs in two ways from ours.
- Holm now covers up to six tests instead of four. The predictions do not change, and `int4-own` is expected to use the same memory as the ready-made INT4 model.

## Part 5. Memory of a fourth model, Qwen3-0.6B

Code: `tools/review_model4.py`. Source: `Qwen3-0.6B-f16.gguf` from `ggml-org/Qwen3-0.6B-GGUF`. Its rows (1,024 and 3,072 wide) are divisible by 256. Uniform Q4_K, Q5_K, Q6_K and Q8_0 with Q8_0 embedding and output, two visits each, Q4_K first, context 1,280, 8 threads.

- **Frozen formula:** the values in `part5_predictions.csv`, written after the files are built and before the first visit.
- **After one Q4_K visit:** the same formula with the base shifted so that the first Q4_K visit is exact. That visit is not counted in the calibrated errors. The overheads are then predicted to be: Q5_K and Q6_K 3.63 MB above that visit, Q8_0 equal to it.
- The limits are those of the predictor test: mean error at most 2 MB and none above 5 MB. Nothing is refitted.
- **Expectation:** the vocabulary is the same as for Qwen2.5, so the frozen base should fit better than it did for Llama.
