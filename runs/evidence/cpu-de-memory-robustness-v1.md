# Experiment 3 memory-certificate robustness

The frozen study schedules three independent fresh-process visits for each of 21 previously accepted budget-and-draw cases. These are the competitive hard-verification artifacts. The schedule balances the three budget positions within each repeat, with a fixed shuffle over the seven recurring draws. The two 1,500 MB cases sharing a hash keep distinct new visits and remain a shared artifact.

The plan identifies 20 unique GGUF hashes and calls for 20 exact reconstructions. The conservative estimate was 108.4 minutes including recovery, with 29.27 GB temporary disk plus a 4 GB reserve. At planning the machine had 5.58 GB physical RAM available.

The pinned Ryzen 7 8840HS, llama.cpp binary, eight CPU threads, no mmap, F16 KV cache, batch settings, frozen 128- and 1,024-token inputs, and 64-token greedy output match the original native protocol. Each visit starts a new server, runs the original warm-ups and repeats, and clears each request slot. Peak resident memory is the Windows process-lifetime working-set peak including model loading. Process commit, launch RAM and request timings are in the visit receipts. All memory units below are decimal MB.

## A. Per-artifact robustness

| Budget | Draw | Map ID | Accepted screen | Historical independent peaks | New 1 | New 2 | New 3 | Worst new peak | Min new headroom | Overruns | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1500 | 2026121603 | `29eeaed7b1f2` | 1,498.128 | 1,498.018 / 1,497.821 | 1,498.034 | 1,497.940 | 1,497.928 | 1,498.034 | 1.966 | 0 | all renewed visits within cap |
| 1500 | 2026121604 | `f0fd901bb5c6` | 1,497.838 | 1,497.575 / 1,497.948 | 1,497.952 | 1,498.161 | 1,498.092 | 1,498.161 | 1.839 | 0 | all renewed visits within cap |
| 1500 | 2026121605 | `bea66e6669e1` | 1,498.096 | 1,498.014 / 1,497.760 | 1,498.022 | 1,497.960 | 1,498.251 | 1,498.251 | 1.749 | 0 | all renewed visits within cap |
| 1500 | 2026121606 | `30f91e5f4321` | 1,497.903 | 1,497.612 / 1,497.674 | 1,489.994 | 1,498.022 | 1,497.870 | 1,498.022 | 1.978 | 0 | all renewed visits within cap |
| 1500 | 2026121607 | `ef1fd6f140c8` | 1,497.473 | 1,498.071 / 1,498.083 | 1,497.793 | 1,498.067 | 1,498.112 | 1,498.112 | 1.888 | 0 | all renewed visits within cap |
| 1500 | 2026121609 | `30f91e5f4321` | 1,497.682 | 1,497.870 / 1,497.989 | 1,498.092 | 1,498.014 | 1,498.059 | 1,498.092 | 1.908 | 0 | all renewed visits within cap |
| 1500 | 2026121610 | `9afef675bd2e` | 1,497.788 | 1,498.431 / 1,498.137 | 1,497.870 | 1,498.329 | 1,498.092 | 1,498.329 | 1.671 | 0 | all renewed visits within cap |
| 1600 | 2026121603 | `4894b2d6dfb7` | 1,568.174 | 1,567.158 / 1,567.986 | 1,568.526 | 1,568.100 | 1,566.159 | 1,568.526 | 31.474 | 0 | all renewed visits within cap |
| 1600 | 2026121604 | `f919ddcd3ea0` | 1,597.768 | 1,597.837 / 1,597.485 | 1,597.010 | 1,598.308 | 1,597.444 | 1,598.308 | 1.692 | 0 | all renewed visits within cap |
| 1600 | 2026121605 | `6f56062caf2c` | 1,567.994 | 1,568.444 / 1,568.076 | 1,568.047 | 1,568.289 | 1,567.977 | 1,568.289 | 31.711 | 0 | all renewed visits within cap |
| 1600 | 2026121606 | `121df4b45418` | 1,568.154 | 1,568.055 / 1,568.170 | 1,567.527 | 1,561.399 | 1,568.506 | 1,568.506 | 31.494 | 0 | all renewed visits within cap |
| 1600 | 2026121607 | `379ae14c4219` | 1,598.362 | 1,598.456 / 1,598.325 | 1,597.223 | 1,598.095 | 1,598.108 | 1,598.108 | 1.892 | 0 | all renewed visits within cap |
| 1600 | 2026121609 | `0d2db02e8032` | 1,567.248 | 1,568.428 / 1,567.605 | 1,567.908 | 1,566.564 | 1,568.326 | 1,568.326 | 31.674 | 0 | all renewed visits within cap |
| 1600 | 2026121610 | `ed2c1c1d60bd` | 1,567.687 | 1,567.699 / 1,568.330 | 1,568.178 | 1,568.244 | 1,568.317 | 1,568.317 | 31.683 | 0 | all renewed visits within cap |
| 1700 | 2026121603 | `3a759019353f` | 1,665.950 | 1,665.790 / 1,665.733 | 1,665.896 | 1,665.241 | 1,664.840 | 1,665.896 | 34.104 | 0 | all renewed visits within cap |
| 1700 | 2026121604 | `6ba11e6ae5db` | 1,665.864 | 1,665.741 / 1,665.917 | 1,665.778 | 1,666.109 | 1,665.642 | 1,666.109 | 33.891 | 0 | all renewed visits within cap |
| 1700 | 2026121605 | `8c9a876c74e1` | 1,665.675 | 1,665.774 / 1,665.765 | 1,665.376 | 1,665.040 | 1,666.060 | 1,666.060 | 33.940 | 0 | all renewed visits within cap |
| 1700 | 2026121606 | `ecb93674c6a3` | 1,665.417 | 1,665.929 / 1,665.634 | 1,665.180 | 1,665.868 | 1,665.491 | 1,665.868 | 34.132 | 0 | all renewed visits within cap |
| 1700 | 2026121607 | `736d0d950485` | 1,665.704 | 1,665.577 / 1,665.532 | 1,666.011 | 1,665.008 | 1,665.671 | 1,666.011 | 33.989 | 0 | all renewed visits within cap |
| 1700 | 2026121609 | `9707beadffbd` | 1,665.466 | 1,665.458 / 1,665.978 | 1,665.696 | 1,664.913 | 1,665.618 | 1,665.696 | 34.304 | 0 | all renewed visits within cap |
| 1700 | 2026121610 | `8c477cf64a90` | 1,665.655 | 1,665.671 / 1,665.819 | 1,666.040 | 1,664.860 | 1,665.954 | 1,666.040 | 33.960 | 0 | all renewed visits within cap |

### Per-case variation and outcomes

| Case | New peak mean ± SD | New min | New max | Peak range | Min headroom | Max headroom | New worst minus screen | All five independent peak mean ± SD | Within cap | OOM | Unresolved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1500-2026121603 | 1,497.967 ± 0.058 | 1,497.928 | 1,498.034 | 0.106 | 1.966 | 2.072 | -0.094 | 1,497.948 ± 0.085 | 3 | 0 | 0 |
| 1500-2026121604 | 1,498.068 ± 0.106 | 1,497.952 | 1,498.161 | 0.209 | 1.839 | 2.048 | 0.324 | 1,497.946 ± 0.226 | 3 | 0 | 0 |
| 1500-2026121605 | 1,498.078 ± 0.153 | 1,497.960 | 1,498.251 | 0.291 | 1.749 | 2.040 | 0.156 | 1,498.001 ± 0.175 | 3 | 0 | 0 |
| 1500-2026121606 | 1,495.295 ± 4.592 | 1,489.994 | 1,498.022 | 8.028 | 1.978 | 10.006 | 0.119 | 1,496.234 ± 3.492 | 3 | 0 | 0 |
| 1500-2026121607 | 1,497.990 ± 0.173 | 1,497.793 | 1,498.112 | 0.319 | 1.888 | 2.207 | 0.639 | 1,498.025 ± 0.131 | 3 | 0 | 0 |
| 1500-2026121609 | 1,498.055 ± 0.039 | 1,498.014 | 1,498.092 | 0.078 | 1.908 | 1.986 | 0.410 | 1,498.005 ± 0.085 | 3 | 0 | 0 |
| 1500-2026121610 | 1,498.097 ± 0.229 | 1,497.870 | 1,498.329 | 0.459 | 1.671 | 2.130 | 0.541 | 1,498.172 ± 0.218 | 3 | 0 | 0 |
| 1600-2026121603 | 1,567.595 ± 1.262 | 1,566.159 | 1,568.526 | 2.367 | 31.474 | 33.841 | 0.352 | 1,567.586 ± 0.939 | 3 | 0 | 0 |
| 1600-2026121604 | 1,597.587 ± 0.661 | 1,597.010 | 1,598.308 | 1.298 | 1.692 | 2.990 | 0.541 | 1,597.617 ± 0.485 | 3 | 0 | 0 |
| 1600-2026121605 | 1,568.104 ± 0.163 | 1,567.977 | 1,568.289 | 0.311 | 31.711 | 32.023 | 0.295 | 1,568.167 ± 0.194 | 3 | 0 | 0 |
| 1600-2026121606 | 1,565.811 ± 3.852 | 1,561.399 | 1,568.506 | 7.107 | 31.494 | 38.601 | 0.352 | 1,566.731 ± 3.001 | 3 | 0 | 0 |
| 1600-2026121607 | 1,597.809 ± 0.507 | 1,597.223 | 1,598.108 | 0.885 | 1.892 | 2.777 | -0.254 | 1,598.041 ± 0.482 | 3 | 0 | 0 |
| 1600-2026121609 | 1,567.599 ± 0.920 | 1,566.564 | 1,568.326 | 1.761 | 31.674 | 33.436 | 1.077 | 1,567.766 ± 0.749 | 3 | 0 | 0 |
| 1600-2026121610 | 1,568.246 ± 0.070 | 1,568.178 | 1,568.317 | 0.139 | 31.683 | 31.822 | 0.631 | 1,568.154 ± 0.261 | 3 | 0 | 0 |
| 1700-2026121603 | 1,665.326 ± 0.533 | 1,664.840 | 1,665.896 | 1.057 | 34.104 | 35.160 | -0.053 | 1,665.500 ± 0.447 | 3 | 0 | 0 |
| 1700-2026121604 | 1,665.843 ± 0.240 | 1,665.642 | 1,666.109 | 0.467 | 33.891 | 34.358 | 0.246 | 1,665.837 ± 0.181 | 3 | 0 | 0 |
| 1700-2026121605 | 1,665.492 ± 0.520 | 1,665.040 | 1,666.060 | 1.020 | 33.940 | 34.960 | 0.385 | 1,665.603 ± 0.398 | 3 | 0 | 0 |
| 1700-2026121606 | 1,665.513 ± 0.345 | 1,665.180 | 1,665.868 | 0.688 | 34.132 | 34.820 | 0.451 | 1,665.620 ± 0.303 | 3 | 0 | 0 |
| 1700-2026121607 | 1,665.563 ± 0.510 | 1,665.008 | 1,666.011 | 1.004 | 33.989 | 34.992 | 0.307 | 1,665.560 ± 0.361 | 3 | 0 | 0 |
| 1700-2026121609 | 1,665.409 ± 0.431 | 1,664.913 | 1,665.696 | 0.782 | 34.304 | 35.087 | 0.229 | 1,665.533 ± 0.394 | 3 | 0 | 0 |
| 1700-2026121610 | 1,665.618 ± 0.658 | 1,664.860 | 1,666.040 | 1.180 | 33.960 | 35.140 | 0.385 | 1,665.669 ± 0.473 | 3 | 0 | 0 |

Combined descriptive means use historical independent visits and new completed visits. The original screening visit is excluded from those means.

## B. Budget-level reliability

| Budget MB | Draws | Distinct artifacts | Valid new visits | Draw mean peak ± SD | Median | Range of draw means | Worst peak | Minimum headroom | Within budget | Fully compliant draws | Confirmed OOM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1500 | 7 | 6 | 21 | 1,497.650 ± 1.039 | 1,498.055 | 1,495.295 to 1,498.097 | 1,498.329 | 1.671 | 21/21 (100.0%) | 7/7 (100.0%) | 0/21 (0.0%) |
| 1600 | 7 | 7 | 21 | 1,576.107 ± 14.771 | 1,568.104 | 1,565.811 to 1,597.809 | 1,598.308 | 1.692 | 21/21 (100.0%) | 7/7 (100.0%) | 0/21 (0.0%) |
| 1700 | 7 | 7 | 21 | 1,665.538 ± 0.166 | 1,665.513 | 1,665.326 to 1,665.843 | 1,666.109 | 33.891 | 21/21 (100.0%) | 7/7 (100.0%) | 0/21 (0.0%) |

Valid process outcomes include completed visits and confirmed OOM. Means and sample SDs use draw-level means with three measured peaks. The three budgets reuse the same seven draws. The repeated measurements and shared hash are dependent, so future-failure binomial intervals and new significance tests are outside this descriptive study.

## C. Screening versus deployment

| Budget MB | Draw | Accepted screening peak | Worst new peak | New increase | Worst independent increase including history | Original fallback | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1500 | 2026121603 | 1,498.128 | 1,498.034 | -0.094 | -0.094 | first proposal accepted | all renewed visits within cap |
| 1500 | 2026121604 | 1,497.838 | 1,498.161 | 0.324 | 0.324 | first proposal accepted | all renewed visits within cap |
| 1500 | 2026121605 | 1,498.096 | 1,498.251 | 0.156 | 0.156 | first proposal accepted | all renewed visits within cap |
| 1500 | 2026121606 | 1,497.903 | 1,498.022 | 0.119 | 0.119 | first proposal accepted | all renewed visits within cap |
| 1500 | 2026121607 | 1,497.473 | 1,498.112 | 0.639 | 0.639 | first proposal accepted | all renewed visits within cap |
| 1500 | 2026121609 | 1,497.682 | 1,498.092 | 0.410 | 0.410 | first proposal accepted | all renewed visits within cap |
| 1500 | 2026121610 | 1,497.788 | 1,498.329 | 0.541 | 0.643 | first proposal accepted | all renewed visits within cap |
| 1600 | 2026121603 | 1,568.174 | 1,568.526 | 0.352 | 0.352 | uniform first slot skipped | all renewed visits within cap |
| 1600 | 2026121604 | 1,597.768 | 1,598.308 | 0.541 | 0.541 | first proposal accepted | all renewed visits within cap |
| 1600 | 2026121605 | 1,567.994 | 1,568.289 | 0.295 | 0.451 | uniform first slot skipped | all renewed visits within cap |
| 1600 | 2026121606 | 1,568.154 | 1,568.506 | 0.352 | 0.352 | uniform first slot skipped | all renewed visits within cap |
| 1600 | 2026121607 | 1,598.362 | 1,598.108 | -0.254 | 0.094 | first proposal accepted | all renewed visits within cap |
| 1600 | 2026121609 | 1,567.248 | 1,568.326 | 1.077 | 1.180 | uniform first slot skipped | all renewed visits within cap |
| 1600 | 2026121610 | 1,567.687 | 1,568.317 | 0.631 | 0.643 | uniform first slot skipped | all renewed visits within cap |
| 1700 | 2026121603 | 1,665.950 | 1,665.896 | -0.053 | -0.053 | measured first proposal rejected | all renewed visits within cap |
| 1700 | 2026121604 | 1,665.864 | 1,666.109 | 0.246 | 0.246 | measured first proposal rejected | all renewed visits within cap |
| 1700 | 2026121605 | 1,665.675 | 1,666.060 | 0.385 | 0.385 | measured first proposal rejected | all renewed visits within cap |
| 1700 | 2026121606 | 1,665.417 | 1,665.868 | 0.451 | 0.512 | measured first proposal rejected | all renewed visits within cap |
| 1700 | 2026121607 | 1,665.704 | 1,666.011 | 0.307 | 0.307 | measured first proposal rejected | all renewed visits within cap |
| 1700 | 2026121609 | 1,665.466 | 1,665.696 | 0.229 | 0.512 | measured first proposal rejected | all renewed visits within cap |
| 1700 | 2026121610 | 1,665.655 | 1,666.040 | 0.385 | 0.385 | measured first proposal rejected | all renewed visits within cap |

The smallest new headroom was 1.671 MB on 1500-2026121610. The widest new within-case peak range was 8.028 MB on 1500-2026121606. The largest increase from the accepted screen to a new peak was 1.077 MB on 1600-2026121609. Including the historical independent visits, the largest increase was 1.180 MB on 1600-2026121609.

## D. Scientific assessment

Surrogate optimality is a cached TRAIN-objective conclusion. Original deployment feasibility is an artifact-specific measured admission decision. The new visits investigate its repeatability for the same workload. Predictive quality comes from the unchanged validation panels. Statistical significance applies only to its defined contrast and analysis family. The registered 1,600 MB hard-versus-penalty headroom endpoint had exact p=0.015625 in its single-test family. The three-budget supplementary headroom contrasts against penalty DE each had Holm p=0.109375 in their larger frozen families.

| Requirement | Evidence | Verdict | Limitation | Permissible manuscript claim |
| --- | --- | --- | --- | --- |
| P1 Derivative-free allocation | cpu-de-optimizer.md and cpu-de-prospective.md | Fully satisfied | Inference computes the TRAIN score before DE | The method searches discrete weights using scores and no gradients. |
| P2 Multi-bit flexibility | p1-p5-blocks.md and the accepted GGUF tensor inventory | Fully satisfied | Observed formats vary by artifact | Each eligible block supports four legal formats. |
| P3 Quantified search cost | cpu-de-prospective.md and CPU run journals | Fully satisfied | Measured on Ryzen 7 8840HS | Report DE, profiling, packing and deployment costs separately. |
| P4 Hard memory-budget feasibility | Competitive acceptance receipts and this repeat-deployment study | Fully satisfied | Post-exit artifact gate on a frozen workload. Live OS enforcement and future guarantees are outside the evidence. | Historical accepted deployments are verified. 63/63 scheduled robustness visits completed within cap. |
| P5 Custom allocation algorithm | discrete_de.py and cpu-de-optimizer.md | Fully satisfied | MILP runs are independent diagnostics | The allocator uses a custom discrete DE search and bounded verification. |
| FP16 | cpu-gptq-completion-v1.md | Fully satisfied | Exceeds tested caps | Include as a common-protocol over-cap reference. |
| Uniform INT8 | cpu-gptq-completion-v1.md | Fully satisfied | Q8_0 native GGUF | Include Q8_0 with its observed cap outcomes. |
| Uniform INT4 | cpu-gptq-completion-v1.md | Fully satisfied | Q4_K native GGUF | Include Q4_K with its observed cap outcomes. |
| Activation-sensitivity mixed precision | cpu-de-prospective.md and cpu-de-budget-v1.md | Fully satisfied | Original match and adjusted controls have separate scopes | Use the designated activation arm for each contrast. |
| Optimized CPU GPTQ | cpu-gptq-completion-v1.md | Fully satisfied | Vendor revision/calibration provenance and timing boundary differ; GPTQ exceeded all caps | Report all three technical visits and the compatible Option A scores. |
| Common measured memory budgets | cpu-de-budget-v1.md and this study | Fully satisfied | Post-exit resident classification | Apply the identical observed-peak caps within each named comparison. |
| Comparable measured memory footprints | cpu-de-budget-v1.md and cpu-de-q5-surrogate-audit-v1.md | Partially satisfied | Activation matches and two historical Q5_K matches; GPTQ cannot enter an equal-footprint contrast | Claim comparable footprints only for verified pairs. |
| WikiText-2 and C4 perplexity | cpu-gptq-completion-v1.md | Fully satisfied | Frozen Option A windows | All seven methods are scored on 32 windows per corpus. |
| PIQA, HellaSwag and ARC-Easy accuracy | cpu-gptq-completion-v1.md | Fully satisfied | Frozen subset, 256 items per task | Report benchmark accuracy on the named subsets. |
| Actual measured peak resident memory | cpu-de-budget-v1.md and new raw visit receipts | Fully satisfied | Windows process lifetime peak includes loading | Report working set separately from process commit and encoded file bytes. |
| CPU inference throughput | cpu-gptq-completion-v1.md and new raw visit receipts | Fully satisfied | Native HTTP and GPTQ in-process boundaries differ | Report TTFT, TPOT and decode throughput with their workload and backend. |
| Calibration-seed uncertainty | cpu-de-prospective.md | Fully satisfied | Seven recurring calibration draws; fixed methods have technical variation only | Describe uncertainty by draw and label technical repetitions. |
| Wilcoxon signed-rank tests | cpu-de-prospective.md and cpu-de-budget-v1.md | Fully satisfied | Applies to the prior eligible paired contrasts | Use the original signed-rank decisions with their stated correction families. |
| Win/Tie/Loss tables | cpu-de-prospective.md and cpu-de-budget-v1.md | Fully satisfied | Metric preferred direction is prespecified | Retain the recorded draw-level contrast counts. |
| Penalty-only versus hard-verification ablation | cpu-de-prospective.md and cpu-de-budget-v1.md | Fully satisfied | Robustness repeats the returned hard-arm artifacts | Report the unchanged competitive ablation at all three budgets. |
| OOM rates | cpu-de-budget-v1.md and new raw visit receipts | Fully satisfied | Observed process outcomes only | Keep confirmed OOM, measured cap overruns, and invalid attempts separate. |
| Statistically significant memory improvements | Original registered 1,600 MB paired headroom endpoint | Fully satisfied | Conditioned on the prespecified hard-versus-penalty comparison | The registered paired mean gain was 24.591 MB, exact p=0.015625. |
| Statistically significant matched-footprint predictive or throughput superiority | Closed prospective, activation and Q5_K comparisons | Unsatisfied | Available evidence leaves superiority unsupported | Report descriptive quality and speed trade-offs. |
| Section 3 editable SVG diagram | paper/phasecert-allocation.svg | Fully satisfied | Describes the existing pipeline | Use the editable block-search and verification diagram. |
| Formal time and space complexity | paper/draft.md §3.3 | Fully satisfied | Profiling, DE, MILP diagnostic and runtime have separate scopes | Keep the stated time and space bounds with their variables. |

## Violations, outages, and verification

Observed outcomes include 63 completed within cap, 0 cap overruns, 0 confirmed OOM, 0 terminal invalid slots, and 0 missing visits. The raw journals preserve 63 attempts, with 0 invalid attempts, 0 sleep-invalid attempts, and 0 recorded AC interruptions.

Runtime was 73.71 minutes across logged sessions. Deployment commands accounted for 58.98 minutes and GGUF preparation and readback took 12.70 minutes. Session receipts retain resource admission and any AC interruptions. Returned models remain bound to their original GGUF hashes. The working-set gate is post-exit. Positive headroom describes these measurements. Future work can evaluate a safety margin against the observed spread and workloads with different cache or process behavior.

[Frozen protocol](../manifests/cpu-de-memory-robustness-v1-plan.json) · [Results and receipts](../manifests/cpu-de-memory-robustness-v1-results.json) · [Verification](../manifests/cpu-de-memory-robustness-v1-verification.json) · [Editable robustness figure](cpu-de-memory-robustness-v1.svg)
