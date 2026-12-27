# PhaseCert-DE experiment handoff

This handoff records the earlier checkpoint. The [final CPU study](cpu-de-final.md) contains the resumed calibration, validation, and GPTQ results.

The [optimizer study](cpu-de-optimizer.md) is complete. All 30 full-DE seeds on random draw 2026121201 returned map `948f3438d904`, with 7 Q4_K, 20 Q5_K and 1 Q6_K blocks. The measured incumbent and MILP reference have the identical map. The [archive revalidation](cpu-de-archived-deployment.json) rehashed the source and output GGUFs, rechecked the tensor inventory, and replayed TRAIN quality and server receipt parsing. The file used 1,368,479,776 of 1,369,654,304 bytes, leaving 1,174,528 bytes. Peak working set was 1,562,324,992 of 1,600,000,000 bytes, leaving 37,675,008 bytes. Peak process commit was 1,620,754,432 bytes. These measurements are from the existing MILP-era deployment of the same artifact. No new deployment visit was counted.

## Common working-set comparison

All displayed runtime values use the same Qwen2.5-1.5B-Instruct GGUF source model, Ryzen 7 8840HS, llama-server b12900, eight CPU threads, one slot, no mmap, 128 and 1,024 input tokens, and 64 output tokens. Windows lifetime peak working set includes loading. Throughput is mean server decode tokens/s for the short and long workloads, respectively. The cap is 1,600 decimal MB. Separate process-commit values and client TTFT/TPOT are in the linked receipts. Uniform format labels apply to the eligible block matrices. Q8_0 has 8.5 encoded bits per weight and Q4_K has 4.5, including quantization-block metadata. Fixed tensors have the recorded higher precisions. These are llama.cpp block-quantized controls.

The prepared comparison uses 16 validation windows per perplexity corpus and 128 items per zero-shot task. No scores from that larger protocol were found. The five quality columns therefore use n/r throughout. The older feasibility subsets measured activation and Q5_K. They are identified below by their actual sample sizes.

| Method | WikiText-2 PPL | C4 PPL | PIQA | HellaSwag | ARC-Easy | Peak RSS (MB) | Throughput (tok/s) | Budget Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| PhaseCert-DE, archived identical map `948f3438d904` | n/r | n/r | n/r | n/r | n/r | 1,562.32 | 18.55 / 17.19 | Within cap |
| FP16 | n/r | n/r | n/r | n/r | n/r | 3,747.25 | 10.51 / 10.07 | Completed over cap |
| Uniform Q8_0 | n/r | n/r | n/r | n/r | n/r | 2,084.82 | 15.34 / 14.44 | Completed over cap |
| Uniform Q4_K | n/r | n/r | n/r | n/r | n/r | 1,430.26 | 18.39 / 18.01 | Within cap |
| Activation sensitivity, draw 2026121201 | n/r | n/r | n/r | n/r | n/r | 1,561.74 | 18.50 / 17.01 | Within cap |
| Uniform Q5_K | n/r | n/r | n/r | n/r | n/r | 1,597.54 | 18.05 / 16.92 | Within cap |
| CPU GPTQ | n/r | n/r | n/r | n/r | n/r | n/r | n/r | Backend unavailable for matched evaluation |

Native baseline sources are [RAM pilot commands 3 and 5–7](cpu-ram-pilot.md). Activation and PhaseCert reuse [randomized-draw commands 116 and 114](cpu-calibration-draw.md). The PhaseCert archive also verifies TRAIN KL 0.017046 and TRAIN PPL 9.820037 from [command 113](../raw/cpu-calibration-draw/commands/000113.json). Those are TRAIN results. The older 4-window and 6-item validation scores for Q5_K were 7.0383, 19.2574, 5/6, 4/6 and 6/6, respectively. The matching activation scores were 7.0975, 19.3325, 5/6, 4/6 and 6/6. The previously scored PhaseCert validation row uses map `df72bbc3baa4`. [Older feasibility receipts](cpu-feasibility.md) · [Activation receipt IDs](cpu-calibration-draw.md) · [Larger subset definitions](../raw/cpu-study/validation/inputs.json)

### CPU GPTQ setup

The verified official Torch wheel now installs in the shorter isolated `.venv/cpu-gptq` path. The CPU-only import check executed a CPU tensor operation on Torch 2.6.0+cpu with no CUDA. After the bounded online dependency retries timed out, compatible wheels recovered from the local pip cache completed the reference environment offline. `pip check` exited zero, and the Qwen2 model class, tokenizer, Transformers 4.57.6 and safetensors 0.6.2 imported successfully. The remaining input is the verified 1,149,862,960-byte vendor `model.safetensors` and tokenizer snapshot at revision `4f5a0e31008e2966e8f787964bcc4e1105e03dc3`, absent from the inspected caches. No GPTQ generation or matched evaluation has run. The planned reference loader uses GPTQ v1 bit unpacking with FP32 `aten::linear`. It needs separate workload and peak-memory verification and cannot substantiate an optimized CPU kernel claim. [Setup history](../raw/cpu-feasibility/quant-backend/manual/receipt.json) · [Verified offline environment](../raw/cpu-feasibility/quant-backend/manual/offline-dependency-recovery.json) · [Pinned checkpoint and loader](../../tools/cpu_quant_smoke.py)

## Penalty-only versus hard working-set verification

The available evidence comprises the fixed-prefix case and draw 2026121201. Percentages describe those two independent final deployment visits per arm. The peaks and headrooms show the two observations in fixed-prefix / random-draw order, in decimal MB. Both penalty-only models completed. The hard arm screened out two candidates and returned an alternate in each case. The newer random-draw hard arm returned the same artifact that DE now selects.

| Method | Peak RSS (MB) | Memory Headroom (MB) | Budget Violation Rate (%) | OOM Failure Rate (%) | Successful Deployment Rate (%) | Wilcoxon p-value |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Penalty-only | 2,084.12 / 2,084.11 | −484.12 / −484.11 | 100 (2/2) | 0 (0/2) | 0 (0/2) | n/r |
| Hard verification | 1,562.32 / 1,562.17 | 37.68 / 37.83 | 0 (0/2) | 0 (0/2) | 100 (2/2) | n/r |

Neither arm had a no-output outcome in these cases. There were zero OOM-discordant pairs. The fixed prefix does not contribute an independent random calibration draw, so the available random pair is descriptive. Even three independent random pairs have a two-sided exact Wilcoxon floor of 0.25 when all three differences are nonzero. Use paired headroom for signed ranks and enumerate quantized ties, with exact McNemar for classifiable OOM pairs. Record no-output and unrelated failures against all planned pairs. [Fixed-prefix commands 38–39](cpu-feasibility.md) · [Random-draw commands 120–121](cpu-calibration-draw.md)

## Remaining CPU work and cost

| Work | Estimate | Basis |
| --- | ---: | --- |
| Up to two new paired calibration draws | 5.55 h | 0.563 h shared verified profile assembly plus 2 × 2.494 h draw-specific work, including the historical allocation, activation and memory-ablation allowances |
| Larger validation on five quantized native maps | 26.6 min | 5 × 319.47 s extrapolated from small pilot scoring |
| Larger FP16 validation | 13.0 min | Planning reserve scaled from the FP16/Q5_K server-visit time ratio, with no measured FP16 quality runtime |
| Larger validation for up to four novel outputs across two draws | 21.3 min | Two map-dependent methods per draw, with exactly identical artifact SHA256 and scorer/input keys scored once |
| Fresh memory-ablation confirmation for the predeclared DE seed | 6.5 min | 390.67 s historical wall time for the matching comparison stage |
| Native total | **about 6.7 h** | Includes the preceding allowances and excludes CPU GPTQ setup and evaluation |

The 120 cached stochastic runs took 53.51 s of optimizer wall time summed across invocations. Only two distinct maps came out of the study. The second, `a5cbb651c62e`, came from one random-search seed. It is an optimizer control and adds about 8.4 min if separately packed and validated. The 84 prior isolated scores took 7,074.56 s of KL command time on this draw. Prior end-to-end allocation and deployment took 186.87 s; its server command took 55.47 s. Profile assembly, scoring and deployment remain separate cost scopes. [Cost basis](cpu-study-design.md) · [Original draw stage timings](cpu-calibration-draw.md) · [Optimizer manifest](../manifests/cpu-de-optimizer.json)

Recommended order within 12 hours is to validate the existing native artifacts on the larger subsets, resolve one genuine CPU PTQ baseline, and then launch the shared assembly batch for up to two additional calibration draws. Pin the same optimizer seed across draws. Report sample-level results per draw and maintain fresh process visits for runtime and memory comparisons. A split-level quality result can be reused only for matching artifact, input and scoring identities.

## Compliance matrix

| Requirement | Previous status | Changes made | Current status | Supporting evidence | Remaining work |
| --- | --- | --- | --- | --- | --- |
| P1 Derivative-free allocation | Verified with MILP | Added seeded discrete DE using scores and bytes | Verified | [Allocator](../../src/phasecert/discrete_de.py) | None for this allocator |
| P2 Multi-bit flexibility | Verified on block-wise maps | Preserved four independent choices per block | Verified | [Block readback and format scope](p1-p5-blocks.md), [selected inventory](cpu-de-archived-deployment.json) | The selected map uses three formats |
| P3 Quantified cost | Profile, packing and deployment costs recorded for MILP-era runs | Measured complete DE optimizer costs and evaluations | Verified for the scoped run | [Study costs](cpu-de-optimizer.md), [historical stage times](cpu-calibration-draw.md) | Full native and vendor evaluation cost remains an estimate |
| P4 Hard memory feasibility | Verified for the original artifacts | Bound optimizer output to identical deployed GGUF and verified the hard check in the handoff | Verified for the selected archived artifact and workload | [Raw-linked memory check](cpu-de-archived-deployment.json), [handoff test](../../tests/test_discrete_de.py) | Fresh visits for new artifacts and paired repetitions |
| P5 Custom allocation | PhaseCert decisions surrounded a stock MILP proposal solver | Added adaptive DE and excess-aware repair from scratch | Verified for the new optimizer | [Source](../../src/phasecert/discrete_de.py), [controlled runs](cpu-de-optimizer.md) | The component comparisons did not show a final-score benefit |
| Instructor common RSS and CPU throughput | Native artifact pilot complete | Aligned the chosen DE map to same-cap receipts | Native verified; vendor pending | Comparison above | Match a genuine CPU GPTQ or AWQ runtime and document kernel/workload differences |
| Instructor five quality metrics and calibration uncertainty | Small validation feasibility subsets | Retained compatible input plan and carried forward results with exact scope | Partial | [Validation plan](../raw/cpu-study/validation/inputs.json) | Score larger subsets and obtain new draw-level pairs |
| Instructor paired Wilcoxon and W/T/L | Planned | Ran 30-seed paired optimizer comparisons with exact tests and Holm adjustment | Optimizer verified; calibration pending | [Paired comparisons](cpu-de-optimizer.md) | Collect eligible calibration pairs; three draws do not support exact two-sided significance at .05 |
| Instructor penalty vs. hard-verification ablation | Two descriptive pairs | Preserved common scores, proposals, deployment scope and screening dispositions | Partial | Memory-ablation table above | Additional randomized pairs; no evidence of an OOM reduction |
| Instructor vector diagram and Big-O | MILP-based diagram and derivation | Updated to match DE, encoded repair and deployment | Verified | [Editable diagram](../../paper/phasecert-allocation.svg), [Section 3](../../paper/draft.md) | None for the documented pipeline |
| Assignment from-scratch NIA, 30 seeds and component ablation | Deterministic MILP with technical repeats | Implemented DE and ran full method, two controls with one operator changed, and random search under matching budgets | Verified on one fixed profile | [Optimizer manifest](../manifests/cpu-de-optimizer.json) | Significant gains and broader benchmark coverage remain unsupported |
