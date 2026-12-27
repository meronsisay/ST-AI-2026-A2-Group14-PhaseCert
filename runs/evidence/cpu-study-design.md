# PhaseCert CPU study design

The current optimizer is deterministic at the tested pins. It rounds profile costs to integer micro-KL units, uses a fixed rank-based tie term, and submits the binary allocation to SciPy/HiGHS with zero requested relative MIP gap. PhaseCert supplies no varying solver seed. HiGHS documents a default seed of zero. The search and ablation sort by fixed scores and labels. Calibration sampling uses separate seeds. The frozen server requests use temperature zero and a fixed generation seed. Request timing and RAM can vary across processes. [MILP wrapper](../../src/phasecert/solver.py:17) · [Objective and tie-break](../../src/phasecert/m3_search.py:32) · [Ablation rules](../../src/phasecert/cpu_calibration_finish.py:111) · [HiGHS options](https://ergo-code.github.io/HiGHS/dev/options/definitions/#random_seed)

## Measured feasibility

| Saved calibration case | Median single MILP | Median to mixed proposal | Proposal repeats | Unique maps |
| --- | ---: | ---: | ---: | ---: |
| Fixed first 20 TRAIN windows | 3.43 ms | 6.95 ms | 15 | 1 |
| Random TRAIN draw 2026121201 | 5.79 ms | 9.76 ms | 15 | 1 |

Each proposal timing includes the full-budget solve and the first tighter mixed-budget solve for these cases. The 30 timed proposals took 286.74 ms in total after loading and verifying the saved profiles. The recorded maps were `df72bbc3baa4` and `948f3438d904`. Packing, inference, memory verification, and artifact evaluation were outside those timers. The 30 measurements are technical repeats of two cases. [Timing observations](cpu-study-feasibility.json)

The original fixed TRAIN prefix and the randomized draw are distinct verified calibration cases. Reuse the first as a descriptive reference, and count seed 2026121201 as one random draw under the frozen protocol. Its seed selection preceded scoring, and its result was available when this storage and runtime plan was drafted. Disclose that reuse and show a future-only sensitivity summary if the analysis depends on choices made after inspecting it. The original prefix was selected by position and contributes no random draw. The predeclared random seeds are 2026121201 through 2026121206. They reproduce the same selection rule and have disjoint input byte ranges before inference. Each draw uses its own FP16 reference and 84 scores on 20 windows of 512 tokens. Scoring stays scoped to the sample and reference hashes. [Previous draw evidence](cpu-calibration-draw.md) · [Frozen seed and row plan](cpu-study-feasibility.json)

## Time and choice of design

The earlier measured estimate is 3.057 h per draw with separate profile materialization. The proposed schedule materializes one verified GGUF at a time, scores it on every pending draw, then evicts it. It preserves the search space, calibration length, Qwen checkpoint and four formats, packed file budgets, deployment workload, 1,600 MB exploratory working-set cap, and original baselines. The shared part is around 0.563 h per batch based on saved materialization timings. The remainder is around 2.494 h for each new draw. Inference still runs on each draw. The projected savings have not been timed on a whole batch. [Shared profile runner](../../src/phasecert/cpu_study_batch.py:52) · [Cost evidence](cpu-study-feasibility.json)

| Design | Existing data counted | New draws | Effective random pairs | Minimum exact two-sided p-value with all nonzero differences | Additional calibration and deployment | Including 12 GGUF-equivalent validation scores |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Five cases under the three-new-draw limit | One fixed case and one random draw | 3 | 4 | 0.12500 | 8.05 h | 9.11 h |
| Five independent draws | One random draw | 4 | 5 | 0.06250 | 10.54 h | 11.60 h |
| Six independent draws | One random draw | 5 | 6 | 0.03125 | 13.03 h | 14.10 h |

Six draws add about 2.49 h of calibration and deployment plus validation for any new distinct outputs. The estimates use the prior draw's observed costs and cover the native GGUF path. Novel backend setup, slow artifacts such as FP16, and extra candidates can add time. The study has run one byte-equivalence check and a model-free scheduling test. The batch runner has not launched a multi-draw sweep. For a strict three-new-draw limit, use the five-case descriptive design with four random pairs. For five independent pairs within the preferred compute budget, use four new draws and retain the fixed prefix outside the paired inference. [Single-pack cache check](../manifests/cpu-study-cache-check.json) · [Recorded projection](cpu-study-feasibility.json)

The available Detailed Guideline §4.2 asks for quantitative results, controlled ablations, and statistical uncertainty. The proposed reporting meets those requirements through paired differences, raw deployment outcomes, and explicit limits on inference. A requirement for 30 independent stochastic optimizer trials would require a different algorithm. A requirement for two-sided exact p < 0.05 cannot be met with five pairs regardless of effect size. Six eligible pairs make that threshold possible. They provide limited power and no guarantee of significance.

## Paired analysis and reuse

- The calibration draw is the unit for pairing. Keep all arms on the same draw. Summarize repeated timing or RAM visits within an arm and draw before comparing draws. Run fixed deterministic proposals once per draw for selection. Repeated solves can quantify execution-time variation.
- Record the paired headroom differences in bytes and show each draw's W/T/L direction, median difference, and range. Freeze any practical tie margin before evaluation. Use an exact two-sided signed-rank test for a single planned endpoint if the draw-level differences can be treated as independent and symmetric under the null. For exact sign flips over tied absolute ranks, use midranks and enumerate the sign assignments. Under a zero-omitting rule, the minimum possible p-value is $2^{1-m}$ for $m$ nonzero pairs. Report $m$ and all zeros. Fewer eligible pairs or multiple-testing adjustment can remove the possibility of significance even at six draws. Treat other endpoints and cases descriptively. [SciPy signed-rank documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html)
- Report actual confirmed OOM, hard verifier rejection, completed over cap, completed within cap, unrelated failure, and no eligible output individually. Keep screening and independent deployment denominators. Use exact McNemar for paired OOM indicators on classifiable returned artifacts and disclose missing outputs. A pair with no discordant event supplies no directional evidence for that binary test.
- Cache exact deterministic quality results by artifact SHA256, evaluation input SHA256, runtime identity, and scoring options. A repeated hash can yield the same deterministic outcome for different independently sampled calibration inputs. Count each cached result once as an artifact evaluation; it can supply its value to multiple draw-level records without creating extra observations. Keep fresh process measurements for the paired deployment outcomes. The two verified activation artifacts had the same hash, and all five saved validation scores matched exactly. [Cache-equivalence receipts](cpu-study-feasibility.json)

## Held-out validation subsets

The saved input manifest freezes four separate spans per PPL dataset and 128 items per multiple-choice dataset. WikiText-2 uses the pinned validation parquet. C4 English uses the first 512 documents in the locally verified prefix of its first validation shard. One contiguous text span was selected within each of four disjoint row strata per corpus. The tokenizer verified four 512-token windows per span, giving 4,080 scored next-token targets per corpus. The fixed PIQA, HellaSwag, and ARC-Easy item lists were sampled without replacement from the pinned validation parquets. The scoring path retains the existing native suffix-likelihood evaluator. Perplexity aggregates the equal-target-count spans by averaging their log PPLs and exponentiating. The native reported precision limits that aggregation. The reserved WikiText-2 TEST input is outside this plan. [Frozen subsets](../raw/cpu-study/validation/inputs.json)

Only tokenization and input validation ran on the larger subset. An estimate of 319 s per distinct quantized GGUF scales the observed wall times of the original small validation jobs, including startup. Long item lengths, FP16, and the eventual vendor baseline can change that estimate. The PPL samples describe the defined validation strata, and C4 in particular has no sample support beyond the checked local prefix. The subset results are not a full-corpus evaluation.

## Penalty-only and hard verification

The arms share the Q8_0 starting proposal, the first mixed allocation that satisfies its realized file bound, the two-candidate allowance, and TRAIN KL plus the same file-size penalty. The penalty-only arm returns the best score. The hard arm measures working set and advances to the next ranked candidate when verification rejects one. Returned artifacts receive fresh independent deployments. The separate PhaseCert allocator tries up to four predeclared file budgets as needed. That outer budget schedule and the ablation's fixed candidate list are separate parts of the implementation. [Allocation and ablation](../../src/phasecert/cpu_calibration_finish.py:46) · [Editable flowchart](../../paper/phasecert-allocation.svg)

| Existing calibration cases combined | Penalty-only | Hard verification |
| --- | ---: | ---: |
| Independent deployments within cap | 0 | 2 |
| Independent deployments completed over cap | 2 | 0 |
| Confirmed deployment OOM | 0 | 0 |
| Verifier rejections during screening | 0 | 2 |
| No eligible output | 0 | 0 |

The existing records include one fixed reference case and one random draw. Report these counts descriptively. The Windows process commit counter stays a separate diagnostic. [Fixed-case evidence](cpu-feasibility.md) · [Random-draw evidence](cpu-calibration-draw.md)

## Complexity

Let $B$ be the number of blocks, $F$ the formats per block, $P=B(F-1)$ the isolated profiles, $D$ the calibration draws, $K$ the calibration windows per draw, $L$ the tokens per window, $V$ the vocabulary size, and $G$ the bytes per profile GGUF. Let $C(L)$ be one model forward pass on an $L$-token window, including attention and output projection.

| Stage | Time | Space |
| --- | --- | --- |
| Profile artifact assembly and SHA256 | $O(PG)$ bytes processed in one shared pass. A draw-by-draw schedule processes $O(DPG)$. Runtime readers can still perform their own checksum scans. | $O(G)$ profile spool on disk plus the existing uniform tensor sources and small recipes. Flat retention uses $O(PG)$ extra disk. |
| FP16 reference and isolated scoring | $O(D(P+2)K[C(L)+LV])$, including one reference, one uniform baseline, and the isolated profiles per draw. The $LV$ term bounds the per-token vocabulary work for scoring and reference I/O. | $O(DKLV)$ persisted reference logits with a fixed-width encoding, $O(DBF)$ saved score values, and one runtime's working buffers at a time. Sequential runs reuse the process memory. |
| Allocation | $O(B^2F+B\log B)$ to build the dense constraint matrix and fixed tie terms per solve. Mixed-integer search can take exponential time in the worst case. There are $F^B$ assignments before the budget. The implementation permits up to four outer file-budget attempts for the PhaseCert selection. | $O(B^2F)$ wrapper matrix, plus solver search state. Branch-and-bound can use exponential storage in the worst case. |
| Allocation repair and deployment | Up to the bounded number of outer proposals, plus a shared ablation list of at most two candidates. Per attempt, include up to $O(G)$ artifact traversal plus the frozen server workload's inference cost. | One server process's model, KV cache, and native compute buffers plus streamed receipts. Measured peak working set is the cap endpoint. |

For standard dense attention, $C(L)=O(LW+B L^2 h+LhV)$ where $W$ is the transformer-core weight count and $h$ is the hidden width. This describes arithmetic growth. CPU kernels, threads, quantization, batching and I/O determine wall time. The HiGHS wrapper requests zero relative MIP gap. The code supplies no explicit solver time or node limit. The four-try limit applies to the outer allocation. [Solver implementation](../../src/phasecert/solver.py:17) · [Profile assembly](../../src/phasecert/calibration_cache.py:87)

## Storage and CPU GPTQ

The local free space was **43.03 GB** and the 84 fully materialized GGUFs would occupy **157.68 GB**. Retaining every file needs at least **114.65 GB** more before scratch space. The shared schedule retains one approximately 1.9 GB profile at a time plus the separate per-draw reference logits and accepted GGUFs. Earlier verification matched all 84 full SHA256 values. This pass rebuilt and reopened one exact 1,871,135,776-byte artifact in 18.99 s with zero inference calls. [Storage arithmetic](cpu-study-feasibility.json) · [Byte proof](../manifests/cpu-study-cache-check.json)

The prioritized manual route uses the pinned Qwen GPTQ weights and CPU Torch reference loader. The Windows x64 CPython 3.10 `2.6.0+cpu` wheel is 206,536,400 bytes with SHA256 `6e22f0b13db8d53e55bcb3b46c9dd4b6676d1c44051b56753e745cec3075b333`. The local check found partial ranged files and no complete wheel or vendor snapshot. The manual installer verifies those exact bytes and records its own receipts. CPU generation, matched outputs, and memory measurement remain to be demonstrated for the vendor baseline. The fallback uses genuine GPTQ weights with Torch CPU unpacking and dense matrix multiplication. Benchmark interpretation must identify that backend. [Official CPU wheel](https://download-r2.pytorch.org/whl/cpu/torch-2.6.0%2Bcpu-cp310-cp310-win_amd64.whl) · [Pinned vendor checkpoint](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4/tree/4f5a0e31008e2966e8f787964bcc4e1105e03dc3) · [Manual loader](../../tools/run_cpu_quant_smoke.py:17)

Future CPU smoke test after the wheel is present locally

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -B tools/run_cpu_quant_smoke.py --manual-wheel 'C:\path\torch-2.6.0+cpu-cp310-cp310-win_amd64.whl'
```
