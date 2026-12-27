# Literature supplement. Quantitative comparison of 25 studies

Transcribed from Table 3 of the Group 14 December 2026 review, Group-14_Related_Work_and_Quantitative_Comparison.docx. Study numbers refer to the [paper bibliography](draft.md#references). Each pair compares the proposed method with the closest baseline identified by the review. These results span different models, hardware and protocols. The representative literature results appear in Table 2 of the paper. PhaseCert-DE's controlled measurements appear in Tables 4–6.

PPL denotes perplexity. ΔPPL is relative to the corresponding FP16 model when available. The review uses n/r for a quantity it did not find, ≈ for a figure-derived value, and square brackets to identify a second baseline or uniform reference. Nominal ratios use 16 divided by nominal bit width. Measured ratios use reported model sizes. The source values and missing-data labels are retained.

## [1] CoopQ  ·  Llama-3.2-3B

Calibration: C4 train; sample count n/r

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · CoopQ (GPTQ) | PPL 33.90, WikiText-2; FP16 and ΔPPL n/r | 3.0–3.5-bit bin; ≈4.57–5.33× nominal | n/r |
| Closest baseline · ZD + GPTQ | PPL 55.64, WikiText-2 | Same bin; ≈4.57–5.33× nominal | n/r |

## [2] UDP  ·  Llama-2-7B

Calibration: WikiText-2 validation; 128 sequences

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · UDP + AWQ (W3A16, 10% of layers at W4A16) | ΔPPL +0.57 (5.47→6.04), WikiText-2 | Avg bits n/r (10% of layers promoted); compression n/r | n/r for this policy |
| Closest baseline · QFeM + AWQ (+10% W4 budget) [uniform AWQ W3A16] | ΔPPL +0.59 (→6.06) [W3A16 +0.76 (→6.23)] | Avg bits n/r [W3A16: 5.33× nominal] | n/r |

## [3] HALO  ·  LLaMA-3-8B

Calibration: 256 samples, ≤2,048 tokens

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · HALO, 20% setting | ΔPPL +1.04 (6.14→7.18), WikiText-2 | Model size 20% of original (reported); avg bits n/r | n/r (no inference timing) |
| Closest baseline · SVD-LLMV2, 20% setting | ΔPPL +1.87 (6.14→8.01) | Same 20% setting; avg bits n/r | n/r |

## [4] QR-Adaptor  ·  LLaMA-3-8B

Calibration: C4; 1,024 samples

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · QR-Adaptor-4 | ΔPPL +0.10 (7.42→7.52), WikiText-2 | 3.5 bits; 4.57× nominal | n/r |
| Closest baseline · QLoRA 4-bit, LoRA rank 16 | ΔPPL +0.23 (→7.65) | 4.0 bits; 4.00× nominal | n/r |

## [5] AMQ  ·  Llama-2-7B

Calibration: WikiText-2; 128 samples

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · AMQ, 3.0 bits | ΔPPL +1.36 (5.47→6.83), WikiText-2 test | 3.0 bits; 5.33× nominal; 4.56× measured (12,853 / 2,817 MB) | ≈96 tok/s (FP16 ≈50); L40S, batch 1, 128 tokens |
| Closest baseline · BitStack, 3.0 bits | ΔPPL +1.99 (→7.46) | 3.0 bits; 5.33× nominal; 4.56× measured | ≈22 tok/s |

## [6] Q-Palette  ·  LLaMA-2-7B

Calibration: QTIP Hessian 6144 × 4096 tokens; allocation: 256K RedPajama tokens

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · Ours-MSQ-Mem (TCQ) | ΔPPL +0.22 (5.12→5.34), WikiText-2, seq. 4096 | 3.00 (memory budget); 5.33× nominal | RTX 4090: batch 1 = 224, batch 8 = 1,489 tok/s (FP16 71 / 527) |
| Closest baseline · QTIP, uniform 3-bit | ΔPPL +0.27 (→5.39) | 3.00; 5.33× nominal | Batch 1 = 184, batch 8 = 304 tok/s (FP16 71 / 527) |

## [7] SKIM  ·  LLaMA2-7B

Calibration: C4; 100 or 128 samples

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · SKIM, 3-bit | ΔPPL WikiText-2 +0.62 (5.47→6.09); C4 +0.69 (6.97→7.66) | 3 bits; 5.33× nominal; peak memory 4.27× (LLaMA-7B: 12.72→2.98 GB) | n/r (peak memory only) |
| Closest baseline · SqueezeLLM, 3-bit | ΔPPL WikiText-2 +0.71 (→6.18); C4 +0.75 (→7.72) | 3 bits; 5.33× nominal; peak memory 4.23× (LLaMA-7B: 3.01 GB) | n/r |

## [8] BALANCER  ·  LLaMA-2-7B

Calibration: 64 WikiText-2 + 1,000 C4 sequences; gradients from Alpaca, Dolly, OpenAssistant

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · BALANCER Q4+LR | ΔPPL WikiText-2 +0.48 (5.47→5.95 ± 0.96); C4 +0.68 (6.97→7.65 ± 1.09); 5 runs | 4.0 bits (incl. scales, low-rank factors); 4.00×; VRAM 13.1→3.4 GB, 3.85× | 43.0 tok/s, 48 ms first token (FP16 42.9 tok/s, 84 ms); Jetson Orin Nano: 780 ms first token |
| Closest baseline · CALDERA 4.0-bit [RTN Q4] | ΔPPL WikiText-2 +0.98 (→6.45) [RTN +1.58]; C4 +0.91 (→7.88) [+3.46] | 4.0 bits; VRAM 3.4 GB | 42.8 tok/s, 52 ms first token [RTN 42.9 tok/s, 59 ms] |

## [9] SliM-LLM  ·  LLaMA-7B

Calibration: WikiText-2; 128 × 2,048 tokens

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · SliM-LLM (on GPTQ, group 128) | ΔPPL +0.72 (5.68→6.40), WikiText-2 | 3 bits; 5.33× nominal; weights 12.6→3.2 GB (3.94×); total 14.4→5.2 GB (2.77×) | 79.1 tok/s (FP16 69.2); A800 |
| Closest baseline · GPTQ 3-bit, group 128 [APTQ, quoted] | ΔPPL +0.87 (→6.55) [APTQ +1.08 (→6.76)] | 3 bits; weights 3.2 GB (3.94×); total 5.1 GB | 83.4 tok/s |

## [10] APTQ  ·  LLaMA-7B

Calibration: C4; 128 × 2,048 tokens

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · APTQ-75% (75% at 4-bit, rest 2-bit) | ΔPPL C4 +0.32 (5.22→5.54); WikiText-2 +0.86 (5.68→6.54) | 3.5 bits; 4.57× nominal | n/r |
| Closest baseline · Manual 2/4-bit [GPTQ 4-bit] | ΔPPL C4 +0.62 (→5.84) [GPTQ +0.40 (→5.62)]; WikiText-2 [GPTQ +2.46 (→8.14)] | 3.5 bits [GPTQ: 4.0 bits; 4.00×] | n/r |

## [11] LieQ  ·  LLaMA-3.2-3B

Calibration: No task-specific calibration; SVD layer ranking

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · LieQ, 3-bit | ΔPPL WikiText-2 +1.41 (7.80→9.21); C4 +2.53 (11.33→13.86) | 3.00 target; 5.33× nominal; measured n/r | End-to-end n/r; gate_proj at length 2,048: 0.7 ms (LieQ 2-bit; RTX 3090) |
| Closest baseline · GPTQ 3-bit | ΔPPL WikiText-2 +8.54 (→16.34); C4 +2.75 (→14.08) | 3.00; 5.33× nominal | gate_proj at length 2,048: GPTQ 4-bit 0.9 ms, AWQ 4-bit 2.8 ms |

## [12] MC#  ·  Mixtral 8×7b

Calibration: C4; 128 × 2,048 tokens

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · PMQ | PPL 5.91, WikiText-2; FP16 and Δ n/r (plotted only) | 2.05 bits; 7.80× nominal; weights 96.80→13.41 GB (7.22×) | 1.67× faster than FP16 (reported); 1×A100 vs 2×A100 |
| Closest baseline · Hessian [HAWQ-v2] [GPTQ 2-bit] | n/r (plotted only) | 2.05 bits [GPTQ 2.00 bits; 7.11× measured] | [GPTQ 2-bit: 1.72× faster] |

## [13] RAS-MQ  ·  LLaMA2-7B

Calibration: WikiText-2; 128 × 2,048 tokens

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · RAS-MQ W3 | PPL WikiText-2 6.24; C4 7.72; FP16 n/r | 3 bits; 5.33× nominal; weights 12.7→3.2 GB (3.97×); runtime 15.3→5.4 GB (2.83×) | 12.4 (FP16) → 51.3 tok/s (4.14×); Jetson AGX 64G; 512 tokens |
| Closest baseline · LLM-MQ W3 [GPTQ W3] | PPL WikiText-2 7.16; C4 8.94 [GPTQ 6.29; 7.91] | 3 bits; 5.33× nominal; measured n/r | n/r |

## [14] QPruner  ·  LLaMA-7B, 20% pruned

Calibration: Samples n/r; fine-tuning: Alpaca, 50,000

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · QPruner3 (4/8-bit mixed) | No perplexity; peak fine-tuning memory 23.32 GB (1.50× vs 35.06 GB) | 4/8-bit, ≤25% of layers at 8-bit; avg bits n/r | n/r (memory only) |
| Closest baseline · QPruner1 uniform 4-bit [LLM-Pruner 16-bit] | n/r; peak memory 21.78 GB (1.61×) [35.06 GB] | 4-bit (NF4); 4.00× nominal | n/r |

## [15] BR-MoE  ·  DeepSeek-MoE-16B

Calibration: WikiText-2; 128 × 256 and 128 × 1,024 tokens

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · BR-MoE | ΔPPL +0.348 (5.832→6.180), WikiText-2 | Mixed 2/3/4-bit + low-rank compensators; 31.24→8.18 GB (3.82× measured) | A100, 64 in + 64 out: batch 1 = 1.75 s (FP16 2.25 s); batch 8 = 2.15 s; batch 32 = 2.9 s |
| Closest baseline · MiLo [GPTQ 4-bit] | ΔPPL +0.591 (→6.423) [GPTQ +0.434 (→6.266)] | 8.18 GB (3.82×) [GPTQ-4: 8.75 GB, 3.57×] | 1.8 / 2.55 / 3.05 s; BR-MoE up to 16.8% less (reported) |

## [16] MXQ  ·  LLaMA-2-7B

Calibration: None (data-free)

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · MXQ b4g128 | ΔPPL WikiText-2 +0.15 (5.18→5.33); C4 +0.22 (6.95→7.17); HuggingFace PPL method | 4.13 bits (metadata counted); 3.87× nominal; memory 12.55→3.72 GiB (3.37×) | n/r |
| Closest baseline · HQQ b4g128 [GPTQ] | ΔPPL WikiText-2 +0.17 (→5.35); C4 +0.21 [GPTQ +0.21; +0.23] | 4.13 bits; memory 3.65 GiB (3.44×) [GPTQ 4.39 GiB, 2.86×] | n/r |

## [17] TOGGLE  ·  Mistral-7B

Calibration: LAMBADA, WikiText-2, TruthfulQA (used in the search)

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · TOGGLE Relaxed | n/r (WikiText-2 used only in the search) | 7.0 bits; 2.29× nominal; size 14,000→4,368 MB (3.21×, incl. 40% pruning) | n/r; FLOPs 12.4→3.8 G/token (estimate only) |
| Closest baseline · None: the paper compares no baseline | — | — | — |

## [18] RSAVQ  ·  LLaMA-2-7B

Calibration: RedPajama; sample count n/r

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · RSAVQ 3-bit | ΔPPL +0.14 (5.12→5.26), WikiText-2, seq. 4096 | 3.01 bits; 5.32× nominal; memory 13.16→3.83 GB (3.44×) | 50.57 tok/s (FP16 38.60; 1.31×); A100 |
| Closest baseline · VPTQ [GPTQ 3-bit] | ΔPPL +0.31 (→5.43) [GPTQ +2.94 (→8.06)] | 3.02 bits; 5.30× nominal [GPTQ 3 bits; 5.33×] | n/r |

## [19] Roofline-guided W4/8A8  ·  Qwen2.5-0.5B

Calibration: C-Eval sensitivity profiling; AWQ calibration set n/r

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · Mixed W4/8A8 + AWQ | Accuracy 0.4654 (FP16) → 0.4737 | 4/8 mix; memory 950→389 MB (2.44×) | Decode 143.9, prefill 1,253 tok/s; Yitian 710 |
| Closest baseline · Uniform INT8 per-channel [GPTQ W4] | Accuracy 0.4654 [GPTQ-W4 0.4312] | 8 bits; 475 MB (2.00×) [W4: 260 MB, 3.65×] | Decode 130.9, prefill 1,230 tok/s [W4 decode 175.2] |

## [20] ARM operator co-design  ·  Qwen2.5-0.5B

Calibration: “Calibration set” n/r

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · Operator-level GA search (final) | Accuracy 46.15 (before search 46.33) | W4/W8 per operator; 308 MB (1.63× vs 501 MB; 11.25× vs original 3,466 MB) | Decode 153.27, prefill 1,265.32 tok/s; 8-core Yitian 710 |
| Closest baseline · Before the search (attention stage) | Accuracy 46.33 | 501 MB | Decode 101.47, prefill 1,102.0 tok/s |

## [21] IterQuant  ·  LLaMA-2-7B

Calibration: C4 + WikiText; 256 sequences per step

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · IterQuant (APTQ backend) | Six-task accuracy 59.59% (FP16) → 57.57% (−2.02 pp) | 4.00 bits; 4.00× nominal; measured n/r | n/r |
| Closest baseline · Uniform APTQ [GPTQ] | Accuracy 57.15% (−2.44 pp) [GPTQ 56.68% (−2.91 pp)] | 4-bit; 4.00× nominal | n/r |

## [22] HQCS  ·  LLaMA-2-7B

Calibration: Calibration set n/r

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · HQCS | PPL WikiText-2 5.2, C4 6.4; FP16 n/r (Fig. 7 text gives ≈5.55 at 4-bit) | 4.0 setting; 4.00× nominal; memory 13.5→5.0 (Jetson) / 5.4 (RTX 4060) / 6.5 GB (RTX 4090) | ≈155 vs FP16 ≈53 tok/s (RTX 4090); batch 1, 200 tokens |
| Closest baseline · CMPQ | PPL WikiText-2 5.3, C4 6.8 | 4.0 setting; 4.00× nominal | n/r |

## [23] FlexQuant  ·  MobileLLaMA-1.4B

Calibration: Offline KL analysis; calibration set n/r

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · FlexQuant | ROUGE-L (CNN/DM) 16.36; BERTScore 84.31 | 3.37 avg bits; 4.75× nominal | n/r (fake quantization); LongWriter-8B: ≈1.3× over FP16 at long context |
| Closest baseline · PMPD-Static [GPTQ 4-bit] | ROUGE-L 14.98; BERTScore 84.16 (rescaled) [GPTQ 14.64; 83.99]; FlexQuant is below PMPD on Vicuna-7B | 3.37 avg bits; 4.75× nominal [GPTQ 4 bits; 4.00×] | n/r |

## [24] SG-MPQ  ·  LLaMA-2-7B

Calibration: WikiText-2; 128 × 2,048 tokens

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · SG-MPQ (MPQ Adaptive) | ΔPPL +0.35 (5.47→5.82), WikiText-2 test | 3.00 bits, group 64 (≈3.30 effective); on-disk 4.92× | Prefill / decode / e2e 3,701 / 7.60 / 37.7 tok/s (FP16 5,784 / 37.3 / 181.8); L4 |
| Closest baseline · Uniform QAT [OmniQuant] | ΔPPL +0.39 (→5.86) [OmniQuant +0.56 (→6.03)] | 3.00 bits, group 64; on-disk 5.00× [OmniQuant: group 128, ≈3.15 effective] | 3,707 / 7.62 / 37.8 tok/s |

## [25] Progressive INT4–INT8  ·  LLaMA-3.2-3B

Calibration: Pile validation (activation ranges)

| Study · method | Quality (ΔPPL, accuracy or task metric) | Average bits and compression | Latency / throughput |
| --- | --- | --- | --- |
| Proposed · Dynamic progressive | LAMBADA accuracy 78.3% (FP16) → 75.7% (−2.6 pp) | 5.00 bits (75% INT4, 25% INT8); 3.20× nominal | n/r |
| Closest baseline · Static progressive [random] | Accuracy 74.8% (−3.5 pp) [random 73.0% (−5.3 pp)] | Same 5.00 bits; 3.20× nominal | n/r |

## Source and property verification

The 125 original study ratings were checked against the final proposal and revised review Word tables. P3 changes from unmarked to checked in two rows. CoopQ [1] reports approximately 18 hours for Shapley profiling on one A40 in its Limitations section, and UDP [2] gives profile, seeding, and optimizer runtimes in Table 6. These are quantified costs under the stated P3 criterion. Other ratings retain the final review judgments. An earlier workbook uses different criteria and is retained as extraction evidence. The manuscript uses the final review's unmarked judgments for blank cells. P4 measures in the reviewed studies span storage and device budgets and use different test boundaries.

| Corpus reference | Bibliographic verification |
| --- | --- |
| [1] | [Crossref publisher deposit](https://doi.org/10.18653/v1/2026.findings-acl.373) |
| [2] | [Crossref publisher deposit](https://doi.org/10.1109/access.2026.3680045) |
| [3] | [Crossref publisher deposit](https://doi.org/10.1109/asp-dac66049.2026.11420818) |
| [4] | [Crossref publisher deposit](https://doi.org/10.18653/v1/2026.findings-acl.779) |
| [5] | [Crossref publisher deposit](https://doi.org/10.18653/v1/2025.emnlp-main.1799) |
| [6] | [Publisher or original paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/10df8641edc837ca49360d5fb1d182f0-Abstract-Conference.html) |
| [7] | [Publisher or original paper](https://proceedings.mlr.press/v267/bai25c.html) |
| [8] | [Crossref publisher deposit](https://doi.org/10.24963/ijcai.2026/475) |
| [9] | [Publisher or original paper](https://proceedings.mlr.press/v267/huang25aa.html) |
| [10] | [Crossref publisher deposit](https://doi.org/10.1145/3649329.3658498) |
| [11] | [Crossref publisher deposit](https://doi.org/10.18653/v1/2026.findings-acl.771) |
| [12] | [Crossref publisher deposit](https://doi.org/10.1109/tpami.2026.3664873) |
| [13] | [Crossref publisher deposit](https://doi.org/10.1109/tce.2025.3642866) |
| [14] | [Crossref publisher deposit](https://doi.org/10.18653/v1/2025.findings-naacl.240) |
| [15] | [Crossref publisher deposit](https://doi.org/10.1145/3832810.3832877) |
| [16] | [Crossref publisher deposit](https://doi.org/10.5220/0013159100003890) |
| [17] | [Crossref publisher deposit](https://doi.org/10.1109/iccad66269.2025.11240962) |
| [18] | [Publisher or original paper](https://papers.neurips.cc/paper_files/paper/2025/hash/022a921af644da887f5930377f9d53d6-Abstract-Conference.html) |
| [19] | [Crossref publisher deposit](https://doi.org/10.1109/dipca70202.2026.11565905) |
| [20] | [Crossref publisher deposit](https://doi.org/10.1109/iscas66217.2026.11562390) |
| [21] | [Crossref publisher deposit](https://doi.org/10.23919/date69613.2026.11539489) |
| [22] | [Crossref publisher deposit](https://doi.org/10.1109/tcad.2026.3738037) |
| [23] | [Crossref publisher deposit](https://doi.org/10.18653/v1/2025.findings-emnlp.221) |
| [24] | [Crossref publisher deposit](https://doi.org/10.1109/access.2026.3698449) |
| [25] | [Crossref publisher deposit](https://doi.org/10.1109/iscas56072.2025.11043378) |

Publisher deposits supplied missing proceedings page ranges and DOI identifiers. The IEEE TCAD entry remains marked early access because its deposit gives a provisional page range. The supporting methodological references are outside the review matrix.
