# Optimized CPU GPTQ completion and seven-method benchmark

Option A uses the frozen 32-window WikiText-2 and C4 panels and 256 items per accuracy task. Native Option A values reuse the completed supplementary panel. The deployment observations use the original matched PhaseCert and activation artifacts, the archived fixed models, and compatible GPTQ visits. This report keeps the closed 1,600 MB statistical analysis separate.

## Option A quality

PhaseCert-DE uncertainty is sample SD across calibration draws. Each single-artifact result is deterministic on the frozen inputs. Perplexity uses total negative log-likelihood and scored tokens. Accuracy uses total correct and evaluated items. Unavailable expanded results are marked n/r.

| Method | Distinct artifacts | WikiText-2 PPL | C4 PPL | PIQA % | HellaSwag % | ARC-Easy % |
| --- | --- | --- | --- | --- | --- | --- |
| PhaseCert-DE | 7 | 10.139 ± 0.006 | 22.537 ± 0.022 | 73.996 ± 0.671 | 68.638 ± 0.539 | 76.339 ± 0.443 |
| FP16 | 1 | 9.985 | 22.209 | 74.609 | 69.141 | 76.562 |
| Q8_0 | 1 | 9.985 | 22.245 | 75.391 | 69.922 | 76.562 |
| Q4_K | 1 | 10.550 | 23.047 | 74.609 | 67.969 | 72.656 |
| Q5_K | 1 | 10.070 | 22.438 | 75.000 | 69.922 | 75.391 |
| Activation sensitivity | 1 | 10.130 | 22.593 | 75.000 | 69.141 | 76.562 |
| OpenVINO GPTQ Int4 | 1 | 10.980 | 23.754 | 75.000 | 69.922 | 76.172 |

## Archived GPTQ quality on the original panel

The original panel used 16 windows per perplexity dataset and 128 items per accuracy task.

| Task | Archived result | Raw score receipt |
| --- | --- | --- |
| WikiText-2 PPL | 11.624 | [Raw scores](../../runs/raw/cpu-gptq-packed-ov/wikitext2-2026-12-13T09-30-41.280149+00-00.stdout) |
| C4 PPL | 25.974 | [Raw scores](../../runs/raw/cpu-gptq-packed-ov/c4-2026-12-13T09-34-02.832058+00-00.stdout) |
| PIQA % | 75.781 | [Raw scores](../../runs/raw/cpu-gptq-packed-ov/piqa-2026-12-13T09-37-19.385896+00-00.stdout) |
| HellaSwag % | 67.969 | [Raw scores](../../runs/raw/cpu-gptq-packed-ov/hellaswag-2026-12-13T09-41-51.185620+00-00.stdout) |
| ARC-Easy % | 75.000 | [Raw scores](../../runs/raw/cpu-gptq-packed-ov/arc_easy-2026-12-13T09-56-20.906193+00-00.stdout) |

## Deployment and resident-memory feasibility

Memory is decimal MB and uses the process-lifetime working-set peak, including load and conversion. Process commit is separate. Visits use the Ryzen 7 8840HS CPU, eight threads, 128- and 1,024-token inputs and 64 generated tokens. TTFT and TPOT are in milliseconds. Decode measures tokens per second. Native PhaseCert and activation dispersion is across per-draw means. Their cap ratios count draws whose two visits passed. The other cap ratios and dispersion use compatible technical visits. Reclassifying an archived observation at another cap adds no repetitions.

| Method | Bits | Visits | Peak MB | Commit MB | Short TTFT | Short TPOT | Short tok/s | Long TTFT | Long TPOT | Long tok/s | 1,500 MB | 1,600 MB | 1,700 MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PhaseCert-DE | 5.286 ± 0.000 | 14 | 1,562.239 ± 0.268 | 1,620.136 ± 0.086 | 431.050 ± 8.313 | 55.219 ± 1.010 | 18.124 ± 0.325 | 3,030.549 ± 32.777 | 59.056 ± 1.269 | 16.942 ± 0.356 | 0/7 | 7/7 | 7/7 |
| FP16 | 16.000 | 2 | 3,746.671 ± 0.495 | 3,808.264 ± 0.168 | 1,452.868 ± 8.839 | 93.797 ± 0.151 | 10.663 ± 0.019 | 12,374.578 ± 28.682 | 98.640 ± 1.021 | 10.146 ± 0.107 | 0/2 | 0/2 | 0/2 |
| Q8_0 | 8.500 | 2 | 2,085.044 ± 0.104 | 2,142.974 ± 0.104 | 993.308 ± 6.819 | 65.578 ± 1.294 | 15.265 ± 0.295 | 7,430.936 ± 139.968 | 67.946 ± 0.799 | 14.722 ± 0.170 | 0/2 | 0/2 | 0/2 |
| Q4_K | 4.500 | 2 | 1,429.869 ± 0.573 | 1,486.983 ± 0.035 | 491.039 ± 1.860 | 50.988 ± 0.289 | 19.615 ± 0.109 | 3,948.397 ± 45.056 | 54.956 ± 1.029 | 18.205 ± 0.334 | 2/2 | 2/2 | 2/2 |
| Q5_K | 5.500 | 2 | 1,597.264 ± 0.041 | 1,655.216 ± 0.107 | 387.378 ± 3.056 | 58.748 ± 3.695 | 17.134 ± 0.971 | 2,963.983 ± 128.524 | 61.113 ± 2.060 | 16.378 ± 0.549 | 0/2 | 2/2 | 2/2 |
| Activation sensitivity | 5.286 ± 0.000 | 14 | 1,562.095 ± 0.325 | 1,620.159 ± 0.142 | 423.757 ± 4.405 | 54.920 ± 0.935 | 18.222 ± 0.298 | 3,042.392 ± 49.822 | 58.882 ± 0.918 | 16.998 ± 0.238 | 0/7 | 7/7 | 7/7 |
| OpenVINO GPTQ Int4 | 4.169 | 3 | 7,745.911 ± 673.749 | 8,772.639 ± 5.616 | 1,821.779 ± 200.120 | 163.813 ± 45.432 | 6.389 ± 1.529 | 13,519.438 ± 293.202 | 213.220 ± 29.927 | 4.749 ± 0.622 | 0/3 | 0/3 | 0/3 |

| Method | Deployment SD unit | Indexed provenance |
| --- | --- | --- |
| PhaseCert-DE | mean of two process visits per draw | [Source](../../runs/manifests/cpu-de-prospective-analysis.json) |
| FP16 | technical process visits | [Source](../../runs/manifests/cpu-de-corrective-results.json) |
| Q8_0 | technical process visits | [Source](../../runs/manifests/cpu-de-corrective-results.json) |
| Q4_K | technical process visits | [Source](../../runs/manifests/cpu-de-corrective-results.json) |
| Q5_K | technical process visits | [Source](../../runs/manifests/cpu-de-corrective-results.json) |
| Activation sensitivity | mean of two process visits per draw | [Source](../../runs/manifests/cpu-de-prospective-analysis.json) |
| OpenVINO GPTQ Int4 | technical process visits | [Source](../../runs/manifests/cpu-gptq-packed-ov.json) |

## Individual GPTQ deployment observations

| Visit | Completion at 1,600 MB | Compatible | Launch GB | Peak MB | Commit MB | Short TTFT | Short TPOT | Short tok/s | Long TTFT | Long TPOT | Long tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Archived | completed over cap | yes | 7.380 | 6,968.148 | 8,777.552 | 2,052.150 | 216.256 | 4.625 | 13,636.340 | 247.421 | 4.043 |
| deployment-1 | completed over cap | yes | 9.370 | 8,118.952 | 8,766.517 | 1,690.940 | 136.440 | 7.330 | 13,185.818 | 200.396 | 4.992 |
| deployment-2 | completed over cap | yes | 10.385 | 8,150.634 | 8,773.849 | 1,722.247 | 138.742 | 7.213 | 13,736.155 | 191.841 | 5.213 |

| GPTQ metric | Compatible visits | Mean ± sample SD | Minimum | Maximum |
| --- | --- | --- | --- | --- |
| Peak MB | 3 | 7,745.911 ± 673.749 | 6,968.148 | 8,150.634 |
| Commit MB | 3 | 8,772.639 ± 5.616 | 8,766.517 | 8,777.552 |
| Short TTFT ms | 3 | 1,821.779 ± 200.120 | 1,690.940 | 2,052.150 |
| Short TPOT ms | 3 | 163.813 ± 45.432 | 136.440 | 216.256 |
| Short tok/s | 3 | 6.389 ± 1.529 | 4.625 | 7.330 |
| Long TTFT ms | 3 | 13,519.438 ± 293.202 | 13,185.818 | 13,736.155 |
| Long TPOT ms | 3 | 213.220 ± 29.927 | 191.841 | 247.421 |
| Long tok/s | 3 | 4.749 ± 0.622 | 4.043 | 5.213 |

The supplemental worker receipts contain 0 confirmed OOM exits. The archived packed-model parity run verified 196 U4 projections and 392 compressed calls using `brgemm_avx512_f32`. Model and tokenizer files, vendor workload, and evaluator hashes were checked. The vendor uses an in-process inference boundary. Native timing includes the local HTTP boundary. The vendor checkpoint has an unattested dense source revision and calibration.

deployment-1 had its first matching high-water marker at request_end. The preceding observed marker was request_end.
deployment-2 had its first matching high-water marker at request_end. The preceding observed marker was request_end.

A fresh 4.42-second synthetic probe matched the archived OpenVINO and CPU Torch versions and reproduced exact packed-U4 output with `brgemm_avx512_f32`. [Probe receipt](../../runs/raw/cpu-gptq-completion-v1/backend-probe.json)

The native ARC-Easy extension used an identical frozen five-choice item with verified five-slot scorer parity. The GPTQ evaluator scores every supplied option via normalized suffix log-probability. The vendor added-panel rows are subject to exact input and original-receipt replay.

## Completion and instructor compliance

| Requirement | Evidence assessment |
| --- | --- |
| Requested baseline categories | Native fixed formats, activation sensitivity and optimized CPU GPTQ are covered on the original panel. |
| Expanded seven-method benchmark | Complete. |
| GPTQ technical reliability | 3 compatible visit(s). |
| Common resident cap and equal-footprint inference | The cap classifications are shared. The observed optimized GPTQ footprint exceeds all three tested budgets. |
| Statistical interpretation | The original paired memory result keeps its registered decision. Individual GPTQ runs are technical repetitions. No paired GPTQ quality superiority test is supported. |
| P1–P5 | The closed allocation study retains derivative-free search, four legal formats, measured costs, artifact-specific feasibility and purpose-built DE. |

## Resource and recovery evidence

| Preflight EAT | Available GB | Commit GB | Limit GB | Free disk GB | Status |
| --- | --- | --- | --- | --- | --- |
| 2026-12-16 10:54:43 | 6.006 | 16.633 | 40.046 | 97.017 | below frozen 8.50 GB physical RAM floor |
| 2026-12-16 11:00:43 | 7.099 | 14.872 | 40.046 | 97.028 | below frozen 8.50 GB physical RAM floor |
| 2026-12-17 03:54:29 | 9.428 | 10.531 | 38.972 | 95.514 | complete |

All seven outstanding stages have verified receipts.

[Pinned protocol](../manifests/cpu-gptq-completion-v1-plan.json) · [Results and individual receipts](../manifests/cpu-gptq-completion-v1-results.json) · [Launcher](../../tools/run_cpu_gptq_completion.cmd) · [Prior consolidated evidence](cpu-de-final-supplement-v1.md)
