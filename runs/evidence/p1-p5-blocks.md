# PhaseCert P1–P5 block-wise acceptance

Run status: **complete**. P6 remains pending.

[Manifest](../manifests/p1-p5-blocks.json) and [comparison CSV](p1-p5-blocks-comparison.csv)

## Quantitative development comparison

| Model | Method | ΔPPL | Avg bits / compression | Calib. set | Inference latency / throughput | Source |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | Uniform Q5_K reference | 13.069110 → 13.237423 (+0.168313, derived), WikiText-2 TRAIN | 5.00 nominal block-average bits (q4_k 0, q5_k 28, q6_k 0, q8_0 0). 5.500 effective bits/eligible weight. 2.537× smaller GGUF vs FP16 | WikiText-2 raw v1 TRAIN, 20 × 512 tokens for evaluation only. Data-free quantization. | 128 tokens: 413.5 ms TTFT, 56.10 ms/token TPOT; 1024 tokens: 2807.2 ms TTFT, 58.80 ms/token TPOT | [CSV](p1-p5-blocks-comparison.csv) `8eb7203912b4` |
| Qwen2.5-1.5B-Instruct | PhaseCert block-wise, memory-verified | 13.069110 → 13.274590 (+0.205480, derived), WikiText-2 TRAIN | 4.79 nominal block-average bits (q4_k 6, q5_k 22, q6_k 0, q8_0 0). 5.286 effective bits/eligible weight. 2.602× smaller GGUF vs FP16 | WikiText-2 raw v1 TRAIN, 20 × 512 tokens for allocation scoring and in-sample evaluation. Data-free quantization. | 128 tokens: 437.9 ms TTFT, 54.68 ms/token TPOT; 1024 tokens: 3066.8 ms TTFT, 58.18 ms/token TPOT | [CSV](p1-p5-blocks-comparison.csv) `df72bbc3baa4` |

| Map | Packed bytes | Packed cap bytes | Peak commit bytes | Commit cap bytes | Commit headroom bytes |
| --- | --- | --- | --- | --- | --- |
| Uniform Q5_K reference | 1403208736 | 1403208736 | 1655205888 | 1722191872 | 66985984 |
| PhaseCert block-wise, memory-verified | 1368114208 | 1403208736 | 1620172800 | 1722191872 | 102019072 |

Nominal bits average the format labels equally over the 28 blocks. Effective bits equal eight times the sum of encoded bytes of the 196 eligible weight tensors divided by their original scalar count. Their encoded bytes include quantization block metadata such as scales. Fixed tensors, GGUF headers and file alignment are excluded from that numerator. The file ratio divides complete FP16 GGUF bytes by complete quantized GGUF bytes, including metadata, fixed tensors and alignment. Peak commit is a separate process measurement.

Each verified pack has 196 eligible matrices. Fixed tensor inventory is F32 141, Q8_0 2, totaling 496,498,688 bytes. Q8_0 covers embedding and output weights, and F32 covers norms and the remaining fixed tensors. Non-tensor GGUF bytes total 5,950,496.

A separate synthetic-objective readback check assigned blk.0 Q4_K, blk.1 Q5_K, blk.2 Q6_K, blk.3 Q8_0. These blocks shared one former depth group. GGUF readback verified all 196 eligible tensors. This check has no timing or quality result.

ΔPPL uses the printed FP16 reference and method means at evaluator precision. KL is recorded separately in the CSV. FP16 request timing and throughput are n/r.

## Frozen protocol and selection

The Windows laptop ran llama.cpp b12900 on the AMD Ryzen 7 8840HS with eight CPU threads, no GPU offload, no mmap, one slot and concurrency one. The batch and microbatch were 2048 and 512. Each model used two fresh server processes. Each visit ran two warm-ups and measured each of two fixed prompts per length twice. The table averages eight requests per length across the visits. The server reset the slot before each request. Greedy generation returned 64 tokens with fixed seed and cache reuse disabled. TTFT runs from the client POST boundary to its first observed token. TPOT divides first-to-last token time by 63 intervals. Peak commit is the maximum post-exit lifetime PeakPagefileUsage, checked against the live peak after the last response. It includes model loading.

The memory-only winner is the first mixed map whose exact GGUF and both visits pass the frozen file and commit caps. The solver had at most four attempts, with predeclared packed-budget reductions of 0, 32, 64 and 96 MiB. Uniform Q5_K applies to the 196 eligible matrices. The M3 numeric caps and development request settings were reused. Peak commit was checked through process exit for this test. Latency and TRAIN quality are measured comparisons. The historical M3 latency result remains unchanged.

| Allocation attempt | Solver packed budget | Map ID prefix | Outcome |
| --- | --- | --- | --- |
| candidate-0 | 1403208736 | 8eb7203912b4 | The allocated map is uniform. The proposed mixed selection requires multiple formats. |
| candidate-1 | 1369654304 | df72bbc3baa4 | Measured |

## Numerical cost

| Operation | Attempts or calls | Recorded seconds |
| --- | --- | --- |
| Packing subprocesses | 87 | 1105.10 |
| TRAIN scoring subprocesses | 86 | 7043.02 |
| Timing and commit subprocesses | 4 | 218.23 |
| Successful packing with immediate readback | 87 | 2689.65 |
| Allocation MILP calls | 2 | 0.0431 |
| Diagnostic MILP call | 1 | 0.0295 |

| Stage | Active wall seconds | Logged sleep/resume events |
| --- | --- | --- |
| block_profiles | 10565.35 | 0 |
| uniform_requests | 111.21 | 0 |
| candidate-0 | 58.05 | 0 |
| candidate-1 | 222.37 | 0 |
| four_format_readback | 72.51 | 0 |

One-time profiling completed 84 isolated TRAIN measurements. Uniform Q8_0 and Q5_K TRAIN evaluations were reused from M2 and M3. Request measurements are new. Active stage windows exclude pauses between resumes. Subprocess durations are components of those windows. The successful packing total already includes its subprocesses. The profiling is an offline expense on this eight-thread laptop. The bounded allocation reuses those costs.

The wakefulness log recorded 1 AC loss event(s). The raw receipts retain 1 invalid measurement attempt(s). Completed verified profiles were reused on resume.

## Provenance and limits

The CSV identifies map and GGUF hashes, visit labels, exact packed bytes, TRAIN metrics, and memory decisions. The manifest maps visits and TRAIN records to commands and immutable raw output under `runs/raw/p1-p5-blocks/`. M1–M3 evidence hashes are recorded under `historical_sha256`. The block-mode paired repair and probe ordering were checked with fixtures. The hardware run evaluates block allocation and memory selection. Held-out TEST quality and prompts remain sealed.
