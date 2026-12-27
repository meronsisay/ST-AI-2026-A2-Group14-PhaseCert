# Additional PhaseCert CPU calibration draw

**84/84** new profiles checkpointed. Seed **2026121201**, WikiText-2 raw v1 TRAIN row **24994**. The 20 token windows of length 512 do not exactly overlap the original windows. The reserved TEST inputs stayed sealed.

The common working-set threshold is 1,600,000,000 bytes. Commit is logged separately. The common llama-server workload is unchanged.

## Profiling and cache cost

Two packing totals overlap. KL startup includes model load and setup. Native prompt evaluation is a runtime counter. The wall remainder includes scoring, reference I/O, and runtime overhead. The 15 directly observed chunk intervals have no intervening decode batch. The 20-chunk estimate scales their mean, and the decode-wall estimate subtracts that mean from cross-batch gaps and adds the timed first decode batch.

| Component | Total seconds (observations) |
| --- | --- |
| Archived quantizer commands | 1008.22 (84) |
| Archived packing, readback and hash | 2523.60 (84) |
| Archived KL commands | 6909.80 (84) |
| Archived KL startup through model loading | 101.00 (84) |
| Archived decode-wall estimate from first batch | 6503.40 (84) |
| Cache materialization, hash and readback | 2027.84 (83) |
| Draw KL subprocess wall | 7074.56 (84) |
| Draw KL startup through model loading | 106.40 (84) |
| Draw native prompt evaluation counter | 5302.17 (84) |
| Draw wall remainder after setup and native evaluation | 1665.99 (84) |
| Draw scoring and reference I/O, 15 directly observed chunk intervals per command | 222.08 (84) |
| Draw decode-batch wall estimate | 6623.75 (84) |
| Draw scoring and reference-I/O estimate for 20 chunks | 296.10 (84) |

The cache uses verified source GGUF tensor ranges, a reconstructed directory, and the archived full-file SHA256. The key includes the FP16 checkpoint, precision map, packer binaries and options. A reusable profile need not occupy a full extra 1.9 GB on disk. File hits are counted in the hash checks and excluded from the measured materialization total. Model-dependent calibration outputs are scoped to their draw.

Reconstructed profile hashes compared with archived packs: **84**. Original selected map replay: **df72bbc3baa46f52ff0e9097bcf5fa33e396cc4bb059453c06c3cdb12d6cd5f3**.

| Fresh old-draw probe | Raw command | Absolute KL difference | Absolute PPL difference | Absolute same-top difference (pp) |
| --- | --- | --- | --- | --- |
| q8_0 | 18 | 0.0 | 0.0 | 0.0 |
| selected | 19 | 0.0 | 0.0 | 0.0 |
| blk.0-q4_k | 21 | 0.0 | 0.0 | 0.0 |
| blk.13-q5_k | 66 | 0.0 | 0.0 | 0.0 |
| blk.27-q6_k | 110 | 0.0 | 0.0 | 0.0 |

Absolute replay tolerances are {'mean_kl': 2e-06, 'ppl_q': 0.0001, 'same_top_p_percent': 0.001}. The archived raw scores account for all original profile inputs. The fresh validation probes quantify numerical agreement separately.

## Held-out feasibility subsets

| Task | PhaseCert original | Uniform Q5_K | Activation original | Activation new draw |
| --- | --- | --- | --- | --- |
| wikitext2 | 7.0883 (000012) | 7.0383 (000013) | 7.0975 (000009) | 7.0975 (000125) |
| c4 | 19.3306 (000015) | 19.2574 (000016) | 19.3325 (000011) | 19.3325 (000126) |
| piqa | 5/6 (000017) | 5/6 (000018) | 5/6 (000012) | 5/6 (000127) |
| hellaswag | 4/6 (000024) | 4/6 (000025) | 4/6 (000013) | 4/6 (000128) |
| arc_easy | 6/6 (000026) | 6/6 (000027) | 6/6 (000014) | 6/6 (000129) |

Cells give the subset score and zero-padded command ID. PhaseCert and Q5_K IDs refer to the previous feasibility run. Validation subsets and evaluator settings are unchanged.

## Deployment and paired ablation

| Allocation | Map | Format counts | Packed bytes | TRAIN KL | TRAIN PPL | TRAIN command |
| --- | --- | --- | --- | --- | --- | --- |
| PhaseCert | 948f3438d904 | {'q5_k': 20, 'q6_k': 1, 'q4_k': 7} | 1368479776 | 0.017046 | 9.820037 | 113 |
| Activation | d3167c35c1df | {'q4_k': 6, 'q5_k': 22} | 1368114208 | 0.017333 | 9.794633 | 117 |

The activation control keeps six Q4_K and 22 Q5_K blocks. Its packed size differs from the new PhaseCert allocation by -365,568 bytes (activation minus PhaseCert).

| Visit | Status | Peak working set B | Peak commit B | Working-set headroom B | Raw commands |
| --- | --- | --- | --- | --- | --- |
| phase-draw-1 | completed within cap | 1562324992 | 1620754432 | 37675008 | [114] |
| activation-new-draw | completed within cap | 1561739264 | 1620066304 | 38260736 | [116] |
| hard-draw-screen-q8_0 | completed over cap | 2084696064 | 2142941184 | -484696064 | [118] |
| hard-draw-screen-phasecert | completed within cap | 1562783744 | 1620537344 | 37216256 | [119] |
| deploy-draw-penalty_only | completed over cap | 2084106240 | 2142765056 | -484106240 | [120] |
| deploy-draw-hard_verified | completed within cap | 1562165248 | 1620586496 | 37834752 | [121] |

| Arm | Returned | Deployment outcome | Verifier rejections |
| --- | --- | --- | --- |
| penalty_only | q8_0 | completed over cap | 0 |
| hard_verified | phasecert | completed within cap | 1 |

## Stage wall time

| Stage | Status | Wall seconds |
| --- | --- | --- |
| prepare | complete | 175.41 |
| heldout | complete | 59.54 |
| heldout | complete | 79.02 |
| draw | interrupted, through last finished command | 4455.53 |
| draw | complete | 6755.89 |
| phasecert_allocation_and_deployment | complete | 186.87 |
| activation_calibration_and_deployment | complete | 413.85 |
| paired_memory_ablation | complete | 390.67 |

Recorded additional-draw work including reference preparation and original-draw probes: 3.163 h. Subtracting the original-draw probe subprocess wall yields 3.057 h per future draw as a planning estimate. This excludes held-out scoring, pause time, dependency setup, and unfinished work after the last recorded command of an interrupted window.

## CPU backend status

Previous Windows setup outcome: torch-cpu setup failed; GPTQ and AWQ use this shared environment. Range transfer: Could not verify HTTP range 0-8388607 for torch-2.6.0+cpu-cp310-cp310-win_amd64.whl. CPU-only generation requires a complete compatible Torch wheel, a supported quantized loader, and the pinned vendor weights. The local Windows and WSL audit found 0 compatible complete Torch wheels. The recovery cache holds 3 complete 8 MiB ranges. See `runs/raw/cpu-calibration-draw/backend-local-check.json`.

Trial-count projection uses independent TRAIN draws. The local guideline calls for statistical evidence and gives no fixed independent-draw count. Repeated requests are nested observations. Use Wilcoxon and Win/Tie/Loss on paired deployment headroom and exact McNemar on classifiable paired OOM outcomes only after the full study.
