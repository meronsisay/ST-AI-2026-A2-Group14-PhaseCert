# PhaseCert-DE: Memory-Verified Differential Evolution for Block-Wise Mixed-Precision Quantization of Large Language Models on CPUs

**Group 14** · Betanya Addisalem, Bethlehem Woldekidan, Meron Sisay, Tsega Ephrem, and Tselot Million

School of Information Technology and Engineering, Addis Ababa University

## Abstract

Mixed-precision weight quantization can make large language models practical on memory-constrained CPUs by spending higher precision on blocks that are more sensitive to compression. Deployment then requires a discrete choice of weight format for each block while balancing predictive fidelity against an explicit resident-memory budget. Encoded size can guide allocation, but it captures only part of the process footprint, which also depends on loading, runtime buffers, and the request workload. We propose PhaseCert-DE, a custom discrete Differential Evolution allocator with adaptive mutation and excess-aware byte repair that checks the packed model and verifies its measured peak working set before accepting it. On Qwen2.5-1.5B-Instruct, we used seven calibration draws with 30 runs per optimizer arm per draw, evaluated WikiText-2 and C4 perplexity and PIQA, HellaSwag, and ARC-Easy accuracy against FP16, uniform quantization, activation sensitivity, and optimized CPU GPTQ, and observed a mean headroom gain of 24.591 MB over penalty-based search at the registered 1,600 MB cap (exact p = 0.015625). All 63 additional deployments of previously accepted artifacts fit their assigned caps, supporting measured verification on the tested CPU and workload, while the matched comparisons did not establish significant predictive or throughput superiority.

## 1. Introduction

CPU deployment brings quantization into settings where accelerator memory is unavailable and a serving process must share physical memory with the operating system and other applications. Mixed precision reduces weight storage while preserving more capacity in sensitive blocks. Its practical value also depends on whether the chosen formats have efficient kernels and how much resident memory the serving process uses while loading the model and generating tokens [13, 19, 20].

Research addresses this trade-off through three main approaches. Sensitivity-driven methods use signals such as attention, weight salience, or interactions between quantized layers [1, 9, 10]. Search-based approaches select precisions or quantizers under a resource model, including evolutionary layer promotion and fractional-bit allocation [2, 5, 6]. Hardware-aware methods use device-specific operator choices or switch precision during inference [19, 20, 23].

These approaches establish how to allocate precision under particular storage, latency, and hardware objectives. For example, Q-Palette jointly selects quantizers and fuses layers under deployment constraints, UDP uses a budget-aware layer search, and the Arm CPU studies co-design operators and allocation [2, 6, 19, 20]. Their reported settings leave a narrower question open for our Windows CPU workload. Once a precision map has been packed, can the exact artifact pass a lifetime resident-memory threshold, and does checking the measured peak change which artifact is accepted? File size is available during search, whereas model loading and inference can change the process peak.

PhaseCert-DE estimates block sensitivity from isolated changes to a pretrained checkpoint. It searches the resulting discrete objective with a custom implementation of Differential Evolution [27]. Adaptive mutation uses the preceding population's raw byte violations, and excess-aware repair lowers precision to meet the encoded bound. The deployment stage reads back the packed tensors and checks a fresh process's peak working set. A failed memory screen advances to the next proposal in a frozen, bounded schedule.

The main contributions of this work are summarized as follows:

- A derivative-free formulation of block-format allocation with separate constraints for encoded bytes and measured resident memory on the packed artifact.
- A from-scratch discrete Differential Evolution allocator with adaptive mutation, byte repair, and bounded fallback after measured screening.
- A controlled CPU evaluation of search behavior, predictive quality, and throughput, with a paired memory-certificate ablation and repeated deployments of accepted artifacts.

Section 2 synthesizes the literature and positions the research gap, Section 3 defines the method, Section 4 evaluates it, and Section 5 summarizes the findings and future directions.

## 2. Related Work

### 2.1 Review eligibility and screening

The Group 14 review used the Preferred Reporting Items for Systematic Reviews and Meta-Analyses (PRISMA) 2020 flow framework [26]. The recorded eligibility criteria were computer-science relevance, publication in 2023–2026, Scopus coverage, and a published article. Figure 1 reproduces the recorded flow. It identifies 208 Scopus records, lists 163 exclusions for domain or topic relevance, reports 45 title-and-abstract records and 36 assessed full texts, and gives 11 full-text exclusions and 25 included studies. The available review does not document the disposition of the nine records between title-and-abstract screening and full-text assessment. The search date, exact query, and item-level screening log were unavailable for this revision.

![Recorded Group 14 PRISMA selection flow](prisma-flow.png)

**Figure 1.** Study selection as recorded in the Group 14 review. The published count labels are preserved. The transition from 45 screened records to 36 assessed full texts requires reconciliation before the review can be reproduced end to end.

### 2.2 Sensitivity-driven precision allocation

These methods estimate how a component responds to reduced precision and use that estimate to allocate a limited precision budget. APTQ uses attention-aware information, SliM-LLM uses salience, and RSAVQ uses sensitivity to the direction of vector quantization error [9, 10, 18]. LieQ measures layer-wise information effectiveness, progressive INT4–INT8 updates its estimates during assignment, and CoopQ models interactions between layer decisions [1, 11, 25]. On LLaMA-7B, SliM-LLM increased WikiText-2 perplexity by 0.72 at a nominal 3 bits versus 0.87 for its GPTQ comparator. It decoded at 79.1 tokens/s on an A800 versus 83.4 for GPTQ, illustrating that lower perplexity at equal nominal precision can accompany lower throughput [9]. PhaseCert-DE scores isolated whole-block changes from a common Q8_0 reference. The resulting additive objective supports fast search, with joint predictive effects assessed on the complete packed model.

### 2.3 Optimization-based mixed-precision allocation

Search methods differ in their decision variables and budget models. UDP uses KL sensitivity to promote layers under memory and latency objectives. AMQ searches weight-only allocations through AutoML, and Q-Palette jointly selects fractional-bit quantizers and layer fusion [2, 5, 6]. SKIM and IterQuant expand or iterate precision choices, while the MXQ approach operates without calibration data [7, 16, 21]. Other methods change the model or its representation through low-rank correction, pruning, or training [3, 4, 8, 14, 24]. AMQ reported a 4.56-fold measured size reduction and approximately 96 tokens/s at a 3-bit setting on an L40S [5]. These results depend on the quantizer menu and kernel implementation. PhaseCert-DE takes the native GGUF format menu as fixed and sparsely samples the effects of its precision choices. It measures model residency after the file has been packed.

### 2.4 Hardware-aware quantization and deployment

Hardware-aware systems choose a precision configuration jointly with the device or runtime. MC# and BR-MoE address memory and execution in mixture-of-experts models [12, 15]. RAS-MQ, TOGGLE, and HQCS target consumer, edge, and in-vehicle deployments [13, 17, 22]. The Arm studies combine precision choices with kernel or operator design, whereas FlexQuant changes precision during generation [19, 20, 23]. For Qwen2.5-0.5B on Yitian 710, roofline-guided mixed precision reported 143.9 decode tokens/s and 389 MB, compared with 130.9 tokens/s and 475 MB for per-channel INT8 [19]. This is a within-study comparison on that platform. PhaseCert-DE instead controls the native runtime and workload and verifies memory for the exact artifact that will serve requests.

### 2.5 Synthesis and research gap

The property matrix records five criteria from the review. **P1, derivative-free allocation**, means that gradients do not optimize bit assignments. **P2, multi-bit flexibility**, requires at least three choices per layer, with the eligible Transformer block as PhaseCert-DE's layer-level unit. **P3, quantified search cost**, requires numerical search-cost reporting. **P4, hard memory-budget feasibility**, requires the final allocation to satisfy an explicit memory bound. **P5, custom allocation algorithm**, requires a purpose-built or meaningfully adapted allocation procedure. For PhaseCert-DE, the P4 decision is conditional on the tested artifact and observed workload. Memory ratings in the reviewed studies span different definitions and do not imply a common runtime resident-memory test. A blank means the corpus review left the property unmarked and does not distinguish an unreported criterion from a demonstrated failure.

**Table 1.** P1–P5 ratings for the 25-study corpus. The final row describes PhaseCert-DE and its measured deployment scope.

| Study | P1 | P2 | P3 | P4 | P5 |
| --- | --- | --- | --- | --- | --- |
| CoopQ [1] (2026) | ✓ |  | ✓ | ✓ | ✓ |
| UDP [2] (2026) | ✓ |  | ✓ | ✓ | ✓ |
| Joint low-rank and mixed precision [3] (2026) | ✓ |  |  |  |  |
| Fidelity and plasticity [4] (2026) | ✓ |  | ✓ | ✓ | ✓ |
| AMQ [5] (2025) | ✓ | ✓ | ✓ |  | ✓ |
| Q-Palette [6] (2025) | ✓ | ✓ | ✓ | ✓ |  |
| SKIM [7] (2025) | ✓ | ✓ | ✓ |  | ✓ |
| Budget-aware low-rank correction [8] (2026) | ✓ |  |  | ✓ | ✓ |
| SliM-LLM [9] (2025) | ✓ | ✓ | ✓ |  | ✓ |
| APTQ [10] (2024) | ✓ |  |  |  |  |
| LieQ [11] (2026) | ✓ |  |  |  | ✓ |
| MC# [12] (2026) | ✓ | ✓ | ✓ | ✓ |  |
| RAS-MQ [13] (2026) | ✓ | ✓ | ✓ | ✓ |  |
| QPruner [14] (2025) | ✓ |  | ✓ |  |  |
| BR-MoE [15] (2026) | ✓ | ✓ | ✓ | ✓ |  |
| MXQ [16] (2025) | ✓ | ✓ | ✓ | ✓ |  |
| TOGGLE [17] (2025) | ✓ | ✓ | ✓ |  |  |
| RSAVQ [18] (2025) | ✓ |  |  |  | ✓ |
| Roofline-guided Arm quantization [19] (2026) | ✓ |  |  |  | ✓ |
| Arm operator co-design [20] (2026) | ✓ |  |  |  | ✓ |
| IterQuant [21] (2026) | ✓ | ✓ | ✓ |  | ✓ |
| HQCS [22] (2026) | ✓ |  | ✓ | ✓ | ✓ |
| FlexQuant [23] (2025) | ✓ |  |  |  | ✓ |
| SG-MPQ [24] (2026) | ✓ | ✓ | ✓ |  | ✓ |
| Progressive INT4–INT8 [25] (2025) | ✓ |  |  |  | ✓ |
| **PhaseCert-DE** | ✓ | ✓ | ✓ | ✓ | ✓ |

Two P3 ratings are updated from the final review table. CoopQ reports roughly 18 hours of Shapley profiling for Llama-3.1-8B on one A40, and UDP reports both profiling and search wall time, including 197 minutes of search for Llama-2-7B on an A100 [1, 2]. These are quantified costs of different stages and cannot be compared directly with cached CPU optimizer time.

Table 2 gives representative measurements from the review, with the full 25-study extraction in the literature supplement. The ratios describe the scope stated in each row. The measurements use different models, quantizers, and hardware, so they support within-study interpretation rather than a cross-study ranking. The gap addressed here is the connection between a discrete precision allocator and a pass/fail check of the exact artifact's measured CPU resident footprint, followed by a bounded response when a screen fails.

**Table 2.** Representative within-study results. ΔPPL is relative to that study's FP16 reference where reported. The table distinguishes nominal bit estimates from observed file or memory ratios.

| Method and model | Quality result | Precision and compression | Calibration | Inference |
| --- | --- | --- | --- | --- |
| SliM-LLM [9], LLaMA-7B | WikiText-2 ΔPPL +0.72 | 3 bits, measured weight ratio 3.94× | 128 WikiText-2 sequences × 2,048 tokens | 79.1 decode tok/s, A800 |
| AMQ [5], Llama-2-7B | WikiText-2 ΔPPL +1.36 | 3.0 bits, measured size ratio 4.56× | 128 WikiText-2 samples | ≈96 tok/s, L40S, batch 1 |
| Q-Palette [6], LLaMA-2-7B | WikiText-2 ΔPPL +0.22 | 3-bit memory target, 5.33× nominal | 6,144 × 4,096 tokens for Hessian estimation, 256K tokens for allocation | 224 tok/s, RTX 4090, batch 1 |
| Roofline-guided [19], Qwen2.5-0.5B | Accuracy 46.54% → 47.37% | Mixed 4/8-bit weights, reported memory ratio 2.44× | C-Eval sensitivity inputs, count unreported | 143.9 decode tok/s, Yitian 710 |

## 3. Proposed Method

### 3.1 Allocation model

PhaseCert-DE assigns a format rank $x_j\in\{0,\ldots,F-1\}$ independently to each of $B=28$ Transformer blocks. The $F=4$ ranks, ordered by encoded size, are Q4_K, Q5_K, Q6_K, and Q8_0. One rank applies to the seven eligible matrices in a block (query, key, value, attention output, gate, up, and down). Let $b_{j,f}$ be their aligned encoded bytes at rank $f$, and let $B_0$ be the bytes for fixed tensors and shared GGUF overhead. Embedding and output weights use Q8_0. Other fixed tensors, including norms and biases, retain their verified types.

For one calibration draw of 20 TRAIN windows of 512 tokens, let $\mathrm{KL}(a)$ be the evaluator's mean token KL divergence from FP16 for packed allocation $a$. The Q8_0 allocation over eligible matrices is $a^0$. The profile for $a^{(j,f)}$, which changes only block $j$ from this base, gives $\Delta\mathrm{KL}_{j,f}=\mathrm{KL}(a^{(j,f)})-\mathrm{KL}(a^0)$. This provides $B(F-1)=84$ non-base profiles. The base rank has zero delta. The quantizer is data-free. TRAIN data supplies the sensitivity scores used in search.

For an encoded limit $C_s$ at slot $s$, solve the following discrete surrogate problem heuristically.

$$
\begin{aligned}
E(x)&=B_0+\sum_{j=0}^{B-1}b_{j,x_j},\\
J(x)&=\sum_{j=0}^{B-1}
\left[(B^2F+1)\operatorname{round}(10^6\Delta\mathrm{KL}_{j,x_j})+(j+1)x_j\right],\\
&\min_{x\in\{0,\ldots,F-1\}^B} J(x)
\quad\text{subject to}\quad E(x)\le C_s .
\end{aligned}
\tag{1}
$$

Index $j$ follows lexicographic block-name order. The multiplier exceeds the entire range of the rank term, so the sum of rounded KL deltas has priority. Rounding uses nearest integer, ties to even. Equal integer objectives are resolved by lexicographic comparison of the rank vectors. A strictly lower $J$ ranks a map better under the surrogate. Complete-model predictive quality and process memory are measured separately. The independent SciPy/HiGHS MILP reference optimizes Eq. (1) for surrogate comparison.

### 3.2 Differential Evolution and encoded-byte repair

Initialize $N=32$ vectors with independent uniform format ranks, then repair and score each. If the all-lowest map exceeds $C_s$, return infeasible before sampling. Write $x_i^{g-1}$ for target member $i$ of the population entering generation $g$. Draw three distinct donor indices $a,b,c$ other than $i$ and one uniform forced crossover coordinate $j^\star$ for that target. Let $p_{g-1}$ be the fraction of the preceding round's raw candidates with $E(x)>C_s$, taking the initialization round as $p_0$. With independent $U_{ij}\sim\mathcal U[0,1)$, the update for $g=1,\ldots,T=100$ is

$$
\begin{aligned}
m_g &=0.35+0.50(1-p_{g-1}),\\
v_i^g &= x_a^{g-1}+m_g(x_b^{g-1}-x_c^{g-1}),\\
z_{ij}^g &=
\begin{cases}
\operatorname{clip}_{[0,F-1]}(\operatorname{round}(v_{ij}^g)),
 & U_{ij}<0.70\ \text{or } j=j^\star,\\
x_{ij}^{g-1}, & \text{otherwise}.
\end{cases}
\end{aligned}
\tag{2}
$$

For a raw candidate $z$ exceeding $C_s$ by $e=E(z)-C_s>0$, examine every one-coordinate downgrade from its current rank to a lower rank. Choose the minimum $\Delta J/\min(\Delta b,e)$, where $\Delta J$ is its change in objective and $\Delta b>0$ is the number of bytes freed. Compare ratios by integer cross multiplication. Here a tie keeps the first scanned option, in block order and then ascending lower rank. Apply the move, update the excess, and repeat until the candidate fits. For each parent, keep the lexicographic minimum of $(J(x),x)$ for the parent and repaired trial. Replace the population synchronously. The final best is taken after $T$ generations. The operator ablations use fixed $m_g=0.60$ or replace the repair denominator with $\Delta b$.

**Algorithm 1.** PhaseCert-DE and competitive hard acceptance.

~~~text
Input  cached KL deltas and byte costs, N, T, S frozen (file cap, seed) slots,
       resident cap and frozen native deployment protocol
Output accepted map, verified GGUF and screening receipt, or no eligible output

DE(file cap, seed):
    Return infeasible if the all-lowest map exceeds the file cap.
    Sample N vectors. Record their pre-repair over-cap fraction.
    Repair them under the file cap and score them by Eq. (1).
    For each of T generations:
        Adapt the mutation scale using the previous round's fraction.
        For each parent in the unchanged current population:
            Draw distinct donor indices and a forced coordinate.
            Generate the trial using Eq. (2).
            Count whether it is over the file cap before repair.
            Repair and score the trial. Save the better of parent and trial.
        Install the new population and record the fraction and best score.
    Return the best map, score and encoded bytes.

Generate the DE proposals for all S frozen slots in advance.
For each slot in order of descending file cap:
    Skip uniform maps and maps already screened.
    Pack or recover the exact artifact. Check size, tensor formats and identity.
    Stop on failure of artifact or provenance validation.
    Run screening under the frozen retry rule.
    If a valid receipt shows a peak within the resident cap, return the map.
    Otherwise advance to the next slot.
Return no eligible output.
~~~

**Illustrative iteration.** Consider two blocks and four ranks. Each block has toy encoded costs $(1,3,4,5)$ bytes. Set $B_0=2$ and $C_s=8$ bytes. The two rows of rounded micro-KL costs are $(14,5,4,0)$ and $(6,2,1,0)$, so Eq. (1) uses multiplier 17. The target $(1,1)$ has $E=8$ and $J=122$. Three distinct feasible donors have ranks $(2,0),(3,0),(0,2)$. If $p_{g-1}=0.5$, then $m_g=0.60$ and the real mutant is $(3.8,-1.2)$. Force the first coordinate and take both crossover draws as 0.90. The first coordinate rounds to 4, clips to 3, and the second retains 1. Thus $z=(3,1)$, $E(z)=10$, $J(z)=39$, and $e=2$. In scan order the four downgrade ratios are $235/2,\ 83/2,\ 67/1,\ 66/2$. Repair downgrades block 2 to rank 0 and yields $(3,0)$ with $E=8$ and $J=105$. The repaired trial replaces the target. The remaining members can be updated from the same old population, completing one synchronous generation. Let $x_0=(1,1)$, $x_1=(2,0)$, $x_2=(3,0)$, and $x_3=(0,2)$. With both crossover draws set to 0.90 for each target, the remaining updates are as follows.

| Target | Donor indices $(a,b,c)$ | Forced coordinate (zero-based) | Raw trial | $(E,J)$ after repair | Surviving map |
|---|---|---:|---|---|---|
| $x_1$ | $(0,2,3)$ | 0 | $(3,0)$ | $(8,105)$ | $(3,0)$ |
| $x_2$ | $(0,1,3)$ | 0 | $(2,0)$ | $(7,172)$ | $(3,0)$ |
| $x_3$ | $(0,1,2)$ | 1 | $(0,1)$ | $(6,274)$ | $(0,2)$ |

Exactly one of the four raw trials exceeds the cap, so $p_g=1/4$. The best surviving objective is 105. All values in this example are synthetic.

### 3.3 Packing, resident-memory verification, and fallback

Figure 2 separates encoded-byte repair in the DE loop from screening of packed artifacts. The competitive hard arm generates three proposals up front using seeds 1, 2, and 3. For resident cap $C_{\mathrm{RAM}}$, its slot limit is $C_s=C_{\mathrm{RAM}}-190{,}827{,}488-(s-1)\,33{,}554{,}432$ bytes for $s=1,2,3$. The registered cap is 1,600,000,000 bytes, and the supplementary caps are 1,500,000,000 and 1,700,000,000 bytes. The encoded allowance is a search constraint. After skipping uniform proposals and any mixed map already screened, the pipeline checks that the artifact realizes the map, its identity and tensor types match the record, and its file bytes equal $E(x)\le C_s$. An integrity or provenance error stops validation.

The native screen uses a fresh CPU-only, no-mmap llama-server process on the pinned device. The harness reads the Windows process-lifetime peak, PeakWorkingSetSize, via GetProcessMemoryInfo. Its measurement window includes model loading and the request workload through the last measured response. The gate accepts a valid receipt with observed peak $\rho\le C_{\mathrm{RAM}}$, with equality allowed. Peak process commit is recorded separately. A completed over-cap visit or a terminal unsuccessful screen after the prescribed retry procedure advances to the next slot. A valid over-cap visit is retained without a retry. Exhaustion returns no eligible output. The acceptance rule is deterministic conditional on the receipt. The working set itself can vary between fresh processes. Subsequent independent deployments in the competitive ablation and robustness study measure reliability and do not drive the optimizer.

The separately reported matched-activation route generates DE proposals as it reaches each slot, reuses the route's frozen seed across the prescribed caps, and may reuse a verified first proposal. It records a diagnostic TRAIN score before the measured screen. The competitive schedule and seed labels in Figure 2(b) apply to the hard arm above.

![PhaseCert-DE block bit-width search and working-set screening](phasecert-allocation.svg)

**Figure 2.** (a) TRAIN sensitivity profiling, cached discrete Differential Evolution, and encoded-byte repair. (b) Competitive hard acceptance using verified GGUF bytes, tensor formats, provenance, and a measured resident-memory threshold. The dashed step shows independent post-acceptance deployments.

### 3.4 Computational complexity

Let $D$ be the number of calibration draws, $A$ the number of profile batches, $P=B(F-1)$ the number of isolated profiles per draw, $K$ the number of windows per draw, $L$ the tokens per window, and $V$ the vocabulary size. The study uses $D=7$, $A=3$, $P=84$, $K=20$, and $L=512$. Let $W$ be the number of model parameters, $G$ an upper bound on one GGUF file size in bytes including the FP16 source, and $Z$ the tensor-directory size in entries. Use $Q(W)$ for numeric quantization work, $\Lambda(W,G)$ for runtime loading and initialization including model reads, and $H(W,L)$ for forward computation on one calibration window. Let $X$ bound the trace and log bytes processed in one scoring command or server visit. The analysis uses word-size arithmetic and comparisons of identifiers under the fixed naming schema.

**Offline profiling.** The one-time catalog cost from the pinned FP16 checkpoint is bounded by $C_0=O((F+P)[Q(W)+G+Z\log Z])$ if establishing both the uniform sources and archived profile identities from scratch. The study starts with this verified catalog. For each profiling batch, byte-exact copies from uniform tensor ranges materialize the isolated profiles, verify their hashes and tensor inventory, and evict each disposable file after its scheduled draws. This costs $O(AP[G+Z\log Z])$ in total, with $O(APG)$ byte traffic from copying and verification. For a reference or KL scoring job, $C_{\rm score}=O(G+\Lambda(W,G)+K[H(W,L)+LV]+X)$ includes input validation, model loads, forward passes, and producing or reading and scoring vocabulary-level reference values. Reference generation, Q8_0 baseline scoring, and isolated scoring therefore add $O(D(P+2)C_{\rm score})$. A verified file or score hit can avoid the corresponding work. A GGUF's byte identity can be shared across draws, whereas each draw needs its own FP16 reference and scores.

**Cached optimizer.** Let $R$ be the maximum number of repair moves on one candidate. Each move decreases at least one format rank by at least one, so $R\le B(F-1)$. One scan tests at most $B(F-1)$ downgrades, each with a constant-size table lookup and integer comparison. Building and sorting the tables costs $O(B\log B+BF)$. Sampling or mutating, crossing and discretizing one vector, computing its encoded and objective sums, and comparing candidates take $O(B)$ besides repair. Thus
$C_{\rm DE}=O(B\log B+BF+N(T+1)[B+RBF])$.
The worst repair term is $O(N(T+1)B^2F^2)$. This includes $N(T+1)=3{,}232$ fitness evaluations per slot and linear-in-$T$ convergence logging. The two population buffers, cached tables, one vector's repair workspace, and generation history require $O(NB+BF+T)$ auxiliary space.

**Packing and measured deployment.** An official quantization, GGUF serialization, map and tensor readback, and full-file hash take $C_{\rm pack}=O(Q(W)+G+Z\log Z)$. The stat-based size comparison is constant time, and byte-exact reconstruction removes the $Q(W)$ term. Let $U=2$ be the warm-up requests and $M=8$ the measured requests in one visit. Let $L_p\le1{,}024$ and $L_g=64$ be prompt and output lengths and $I(W,L_p,L_g)$ the work to serve one request including prefill and autoregressive decode. A fresh visit costs $C_{\rm visit}=O(\Lambda(W,G)+(U+M)I(W,L_p,L_g)+X)$. The peak-counter read and integer cap decision take constant work.

**Fallback and end-to-end cost.** Let $S\le3$ be the number of scheduled slots and $q\le S$ the number of distinct mixed proposals actually screened. The competitive run computes $S$ DE proposals. Each reached mixed proposal adds at most one artifact preparation and two process attempts for its one logical screen, including the retry if needed. A successful screen stops further packing and screening. The bound is
$C_{\rm hard}=O(S C_{\rm DE}+q[C_{\rm pack}+2C_{\rm visit}])$,
which is at most $O(S[C_{\rm DE}+C_{\rm pack}+2C_{\rm visit}])$.
The matched-activation route runs at most $S$ optimizations as slots are reached and can add $q C_{\rm score}$ for diagnostic scoring. Let $Y$ be the cumulative bytes of serialized metadata across checkpoint writes, including full manifest rewrites. A cold end-to-end competitive sweep is bounded by

$$
O\!\left(C_0+AP[G+Z\log Z]+D\left[(P+2)C_{\rm score}+C_{\rm hard}\right]+Y\right).
\tag{3}
$$

An individual allocation corresponds to $D=A=1$ with the catalog cost amortized or omitted when already paid. With cached profiles, the verified allocation costs $C_{\rm hard}$ before journal overhead, and a DE run alone costs $C_{\rm DE}$. Extra optimizer trials, post-acceptance deployments, and downstream evaluation belong to the experiment and are excluded from this allocation cost.

**Peak RAM and disk.** Let $S_Q$ be the quantizer's peak temporary buffer space in bytes. Let $A_{\rm cal}$ and $A_{\rm serve}$ be the native runtime's respective calibration and serving activation and workspace bounds, excluding weights, KV, reference logits and logs. With fixed-width weight representations, model weight storage is $O(W)$. Let $L_c=1{,}280$ be context capacity and $d_{\rm KV}$ the aggregate KV-head width of one block. The one-slot F16 K/V cache uses $O(BL_c d_{\rm KV})$ space. The calibration reference file uses $O(KLV)$ bytes per draw, which is also a conservative bound on logit buffers and mapped reference data during calibration. Calibration inference can also require KV storage at context $L$, bounded here by $O(BL_c d_{\rm KV})$ since $L\le L_c$. Let $H_{\rm hdr}$ bound the in-memory GGUF header bytes per source file and $J_{\rm buf}$ the run's peak in-memory checkpoint and JSON serialization buffer size. At pipeline level the peak is bounded by persistent data plus the maximum of the sequential optimizer, packer, calibration and deployment workspaces.

$$
O\!\left(DBF+F(H_{\rm hdr}+Z)+J_{\rm buf}+X+\max\left\{
NB+BF+T+SB,\ W+S_Q,\ W+A_{\rm cal}+KLV+BL_c d_{\rm KV},\
W+A_{\rm serve}+BL_c d_{\rm KV}
\right\}\right).
\tag{4}
$$

The cache retains the uniform-file headers and tensor layouts. Encoded tensor payloads used in byte-exact reconstruction are streamed in fixed-size chunks. $SB$ accounts for holding the scheduled proposals. Eq. (4) bounds storage. The resident-memory decisions use the Windows measurements. On disk, fixed and calibration-data storage are bounded by $O((F+1)G+DKLV+DBF)$, plus $O(G)$ for the disposable profile spool. Up to $S$ candidate artifacts need $O(SG)$ if all are retained (one $O(G)$ artifact suffices for serial screening and eviction). Keeping one accepted artifact per draw can add $O(DG)$, and retained textual logs are separate from the model and profile storage.

**Independent MILP comparator.** A dense constraint matrix for $BF$ binary variables and $B+1$ rows needs $O(B^2F)$ assembly time and space. Integer search can require exponential work, with $F^B$ possible one-format-per-block assignments. This comparator's cost is excluded from Eq. (3).

## 4. Experimental Evaluation and Results

### 4.1 Experimental setup

- **RQ1.** How does PhaseCert-DE compare with established quantization baselines in predictive quality, peak resident memory, and CPU inference performance under common memory budgets? (Tables 4–6 and Tables S2–S4.)
- **RQ2.** How effectively and efficiently does PhaseCert-DE optimize block-wise precision assignments relative to baseline search methods and an exact surrogate solver? (Table 7, Figure 3, and Tables S10–S11.)
- **RQ3.** How do adaptive mutation and excess-aware repair influence convergence, solution quality, and computational cost? (Table 7, Figure 3, and Table S12.)
- **RQ4.** To what extent does measured memory verification improve deployment feasibility and reliability across memory budgets? (Tables 8–9 and Tables S5–S9.)

**Table 3.** Frozen model, workload, and search configuration supporting RQ1–RQ4. The experimental supplement gives complete input identities.

| Setting | Configuration |
| --- | --- |
| Native checkpoint | Qwen/Qwen2.5-1.5B-Instruct-GGUF FP16, revision `91cad511` (full revision and SHA-256 in Table S1). Qwen2, 28 blocks, hidden width 1,536, feed-forward width 8,960, 12 attention heads and 2 KV heads. |
| Formats | Q4_K, Q5_K, Q6_K and Q8_0 for each block's seven matrices. Uniform labels cover the eligible matrices. Quantized native models use Q8_0 embedding and output weights, with recorded fixed types for norms and biases. |
| Native deployment | Ryzen 7 8840HS, 8 cores/16 logical processors, 16.42 GB physical RAM, Windows build 26300, AC power. CPU-only llama.cpp b12900, eight generation and batch threads, no mmap, one slot, context 1,280, batch/microbatch 2,048/512, F16 KV. |
| Requests | Two prompts of 128 and two of 1,024 tokens, 64 greedy generated tokens per request. Each fresh process does one full warm-up of each length, then two measured requests per prompt. Slot reset and prompt-cache disabling precede each request. |
| Calibration | Seven seeded, disjoint WikiText-2 raw v1 TRAIN draws [29]. Each has 20 contiguous 512-token windows. Per draw, 84 isolated data-free packs are scored against that draw's FP16 reference, with a uniform Q8_0 baseline. The activation control uses TRAIN activation statistics. |
| Validation | Registered panel uses 16 windows per perplexity corpus and 128 items per accuracy task. Option A adds a disjoint block of the same size, for 32/256. All tasks use fixed validation subsets of WikiText-2 and C4 [29, 30] and PIQA, HellaSwag, and ARC-Easy [31–33]. |
| Optimization | CPython 3.10.9, single-threaded DE. Population 32, 100 generations, crossover 0.70, adaptive scale 0.35–0.85. Seeds 1–30 per arm and draw yield 3,232 evaluations/run. Competitive arms use three predeclared seeds and 9,696 evaluations/arm/draw. |
| Measured budget | 1,600,000,000 resident bytes, with supplementary competitive caps of 1,500,000,000 and 1,700,000,000 bytes. The frozen matched-pair rule requires all four visits to fit and two-visit mean peaks within 5,000,000 bytes. |

**Measurements and scoring.** Effective native bits are eight times the bytes of the 196 eligible encoded matrices divided by the number of eligible weights. This includes quantization block metadata. The serialized GGUF adds fixed tensors, shared metadata, and alignment. Windows **PeakWorkingSetSize** measures the process-lifetime peak resident working set, including loading, and operationalizes peak RSS here. **PeakPagefileUsage** records peak process commit separately [37]. Memory tables use decimal MB. The measured gate classifies the observed peak after execution and can reject a completed run. It imposes no live OS ceiling. A completed over-cap run and a confirmed out-of-memory (OOM) failure are separate outcomes.

Native TTFT runs from the client HTTP POST to the first generated token. TPOT divides the first-to-last token elapsed time by 63 intervals. Decode rates average per-request reciprocal TPOT in tokens/s. The fixed OpenVINO 2025.4.1 GPTQ Int4 baseline [28] uses eight CPU threads, packed U4 projections, and FP32 activations. It consumes the same frozen prompt token IDs and generates 64 tokens per request. Its process-lifetime memory includes loading and conversion, and its timing is in-process. Its KV implementation and loader differ from the native path. The pinned vendor checkpoint has an unattested dense revision and calibration provenance. All methods are classified against the same numeric thresholds, with cross-backend comparisons descriptive.

PPL exponentiates total negative log-likelihood divided by scored tokens. Each 512-token window contributes 255 targets, giving 4,080 per corpus in the registered panel and 8,160 in Option A. Native aggregation uses logged span PPL at recorded precision. Zero-shot tasks choose the option with the highest mean log likelihood of option-specific suffix tokens, scoring all supplied choices. Input identities and scoring receipts bind the methods to the fixed panels. Calibration uses TRAIN, evaluation uses validation, and reserved TEST inputs remained sealed.

**Statistical design.** Calibration draw is the paired unit. Technical deployment visits are averaged within draw and arm, as are the 30 optimizer repeats for optimizer contrasts. Fixed artifacts have no independent calibration SD. Two-sided exact Wilcoxon signed-rank tests [34] use midranks for tied absolute differences and omit exact zeros. In + / = / −, wins favor the proposed arm according to the endpoint direction. The registered primary endpoint is hard minus penalty mean headroom. Other registered families contain five matched quality, seven matched deployment, six adaptive-mutation and twelve optimizer-control tests, adjusted by Holm [35] within family at α = 0.05. Paired t intervals describe effect magnitude under approximately normal differences. Exact McNemar tests [36] use draw-level discordance. The prespecified practical thresholds and supplementary families appear with the full tests in [Table S12](experimental-supplement.md#s12-paired-statistical-results).

### 4.2 Results and discussion

#### 4.2.1 CPU quality and deployment (RQ1)

**Table 4.** Expanded Option A validation quality. Arrows indicate the preferred direction. Accuracy is in percent and its SD in percentage points. PhaseCert-DE means and sample SDs use seven calibration draws. Single-artifact rows are deterministic scores on the selected items.

| Method | Artifacts | WikiText-2 ↓ | C4 ↓ | PIQA ↑ | HellaSwag ↑ | ARC-Easy ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| PhaseCert-DE | 7 | 10.139 ± 0.006 | 22.537 ± 0.022 | 73.996 ± 0.671 | 68.638 ± 0.539 | 76.339 ± 0.443 |
| FP16 | 1 | 9.985 | 22.209 | 74.609 | 69.141 | 76.562 |
| Uniform Q8_0 | 1 | 9.985 | 22.245 | 75.391 | 69.922 | 76.562 |
| Uniform Q4_K | 1 | 10.550 | 23.047 | 74.609 | 67.969 | 72.656 |
| Uniform Q5_K | 1 | 10.070 | 22.438 | 75.000 | 69.922 | 75.391 |
| Activation sensitivity | 1 | 10.130 | 22.593 | 75.000 | 69.141 | 76.562 |
| OpenVINO GPTQ Int4 | 1 | 10.980 | 23.754 | 75.000 | 69.922 | 76.172 |

**Table 5.** Deployment on the common workload. The PhaseCert-DE row uses the **matched activation configuration** with six Q4_K and 22 Q5_K blocks, distinct from the competitive hard arm in Table 8. SD for the two matched methods uses seven two-visit draw means. Fixed rows use technical SD across two native visits or three optimized GPTQ visits. Both input lengths generate 64 tokens.

| Method | Eff. bits | Peak RAM MB ↓ | 128 tok/s ↑ | 1,024 tok/s ↑ | Within 1,600 MB |
| --- | --- | --- | --- | --- | --- |
| PhaseCert-DE | 5.286 | 1,562.239 ± 0.268 | 18.124 ± 0.325 | 16.942 ± 0.356 | 7/7 draws |
| FP16 | 16.000 | 3,746.671 ± 0.495 | 10.663 ± 0.019 | 10.146 ± 0.107 | 0/2 visits |
| Uniform Q8_0 | 8.500 | 2,085.044 ± 0.104 | 15.265 ± 0.295 | 14.722 ± 0.170 | 0/2 visits |
| Uniform Q4_K | 4.500 | 1,429.869 ± 0.573 | 19.615 ± 0.109 | 18.205 ± 0.334 | 2/2 visits |
| Uniform Q5_K | 5.500 | 1,597.264 ± 0.041 | 17.134 ± 0.971 | 16.378 ± 0.549 | 2/2 visits |
| Activation sensitivity | 5.286 | 1,562.095 ± 0.325 | 18.222 ± 0.298 | 16.998 ± 0.238 | 7/7 draws |
| OpenVINO GPTQ Int4 | 4.169 | 7,745.911 ± 673.749 | 6.389 ± 1.529 | 4.749 ± 0.622 | 0/3 visits |

FP16, Q8_0 and GPTQ exceeded all three thresholds. Uniform Q4_K fit at every threshold and was faster on this workload than the matched PhaseCert-DE configuration, with higher PPL on both corpora. Uniform Q5_K fit at 1,600 and 1,700 MB and had lower PPL than the matched PhaseCert-DE row on Option A, at about 35 MB more resident memory. Neither uniform row was a measured-footprint match to that PhaseCert-DE configuration. GPTQ averaged 7,745.911 MB with a 673.749 MB technical SD, so the data do not support a matched-footprint comparison against it. Supplementary Table S2 reports TTFT, TPOT, process commit, and the three packed GPTQ visits.

**Table 6.** Registered matched activation comparison. All seven pairs passed the 5 MB rule, with a largest absolute difference of 0.760 MB. Differences are PhaseCert-DE minus activation on the original evaluation panel. The full endpoint list and intervals appear in Table S12.

| Endpoint | Pairs | Mean Δ | 95% t CI | + / = / − | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| WikiText-2 PPL | 7 | 0.0069 | -0.0078 to 0.0216 | 4 / 0 / 3 | 0.578125 | 0.578125 |
| C4 PPL | 7 | -0.0452 | -0.0682 to -0.0222 | 7 / 0 / 0 | 0.015625 | 0.078125 |
| PIQA (pp) | 7 | -1.0045 | -1.8084 to -0.2005 | 0 / 2 / 5 | 0.0625 | 0.1875 |
| HellaSwag (pp) | 7 | -0.7812 | -1.1984 to -0.3641 | 0 / 1 / 6 | 0.03125 | 0.125 |
| ARC-Easy (pp) | 7 | -0.5580 | -1.2453 to 0.1292 | 1 / 1 / 5 | 0.1875 | 0.375 |
| Short decode tok/s | 7 | -0.0979 | -0.2215 to 0.0256 | 1 / 0 / 6 | 0.078125 | 0.546875 |
| Long decode tok/s | 7 | -0.0554 | -0.2007 to 0.0900 | 4 / 0 / 3 | 0.8125 | 1 |

The original-panel C4 difference favored PhaseCert-DE on 7/7 draws, but its raw p of 0.015625 adjusted to 0.078125. Neither predictive quality nor throughput showed statistically significant superiority at matched footprints. The two historical mixed-versus-Q5_K matches are descriptive, and seven later uniform returns compare identical Q5_K outputs. They add no independent mixed-versus-uniform pairs. The observed decode rate was lower for the mixed map at both prompt lengths in both historical pairs (Tables S3–S4).

#### 4.2.2 Optimizer and component ablations (RQ2–RQ3)

**Table 7.** Cached optimizer comparison for RQ2–RQ3. Results use 30 seeds per arm per draw and 3,232 evaluations per run. Means and sample SDs are across seven draw means.

| Optimizer | Exact hits | First-hit generation ↓ | Cached seconds/run ↓ |
| --- | --- | --- | --- |
| PhaseCert-DE | 210/210 | 10.024 ± 1.191 | 0.116 ± 0.017 |
| Fixed mutation | 210/210 | 14.938 ± 0.788 | 0.121 ± 0.018 |
| Plain repair | 210/210 | 10.043 ± 1.200 | 0.110 ± 0.016 |
| Random search | 210/210 | 19.305 ± 3.308 | 1.280 ± 0.192 |

![Draw-averaged prospective convergence and seed-level final fitness gap boxplots](phasecert-prospective-optimizer.svg)

**Figure 3.** Convergence and final surrogate gaps for 840 cached optimizer runs. Curves average 30 seeds within each draw and then the seven draw means. Boxplots show the 210 seed-level endpoints per arm descriptively. All four boxes collapse to zero.

The prospective design evaluated 588 sensitivity profiles across the seven draws. All four stochastic arms reached their draw-specific exact MILP surrogate optimum in 210/210 runs. Full DE reached it at mean generation 10.024, versus 14.938 for fixed mutation. The paired first-hit improvement was 4.914 generations and the gap-area reduction was 42,153 integer objective units. Both had exact p = 0.015625 and Holm p = 0.09375 in the registered family. Plain repair and fixed mutation tied full DE on final fitness. The earlier 30-seed one-profile study had 29/30 exact random-search hits and is separate. Mean prospective full-DE time was 0.116 s per cached run and excludes profiling, packing and deployment. Tables S10a?b report fitness, dispersion, repair, and measured costs.

At the serialized Q5_K cap, uniform Q5_K was the unique exact TRAIN-surrogate optimum on all seven draws. Mixed precision won on two draws under the looser resident-derived encoded limit. The 420 supplementary DE runs hit these optima 190/210 and 210/210 times, respectively. The exact analysis used 42 diagnostic MILP solves. These are surrogate results. The independent MILP certificates establish the cached objective optimum for each bound. They establish neither realized resident peaks nor predictive quality. The two limits and their per-draw outcomes appear in Table S11.

#### 4.2.3 Competitive memory-certificate ablation (RQ4)

Both arms use the same calibration scores, optimizer seeds and evaluation allowance. Penalty DE adds the frozen 0.64 soft memory penalty and picks a mixed proposal without measured screening. The hard policy combines encoded-byte repair, a mutation signal informed by encoded violations, a descending file-cap schedule and measured screening. Independent final visits are separate from screening.

**Table 8.** Registered 1,600 MB competitive ablation. The means use two independent visits averaged within each of seven draws. Within-cap, over-cap, and OOM percentages use all 14 independent outcomes per arm.

| Arm | Peak RAM MB | Headroom MB | Within cap | Over cap | OOM | Both pass |
| --- | --- | --- | --- | --- | --- | --- |
| Penalty DE | 1,601.166 ± 2.548 | -1.166 ± 2.548 | 8/14 (57.1%) | 6/14 (42.9%) | 0/14 (0.0%) | 4/7 |
| Hard PhaseCert-DE | 1,576.575 ± 14.656 | 23.425 ± 14.656 | 14/14 (100.0%) | 0/14 (0.0%) | 0/14 (0.0%) | 7/7 |

Mean paired headroom increased by **24.591 ± 16.051 MB** (95% paired t interval 9.747 to 39.435 MB, **7 / 0 / 0**, two-sided exact **p = 0.015625**, sole registered primary test), exceeding the 5 MB practical target. The within-cap draw contrast gave exact McNemar p = 0.25. Neither arm had a confirmed OOM, and McNemar p = 1 reflects zero discordant OOM pairs. There were no screening rejections at 1,600 MB, so the observed headroom effect belongs to the combined policy. The Option A analysis scored the same 14 competitive artifacts. Metrics varied by endpoint and PIQA reversed direction between panels. The five expanded quality tests were nonsignificant after Holm adjustment. Tables S5 and S8 give the screening costs and exact-artifact quality comparisons.

**Table 9.** Competitive transfer across three caps. Draw success requires both independent visits to pass. Peaks are draw means ± sample SD in decimal MB. The rejection count refers only to measured screening.

| Cap MB | Hard draws | Penalty draws | Hard peak MB | Penalty peak MB | Hard screens rejected |
| --- | --- | --- | --- | --- | --- |
| 1500 | 7/7 | 0/7 | 1,497.929 ± 0.208 | 1,503.985 ± 0.207 | 0 |
| 1600 | 7/7 | 4/7 | 1,576.575 ± 14.656 | 1,601.166 ± 2.548 | 0 |
| 1700 | 7/7 | 5/7 | 1,665.737 ± 0.087 | 1,697.485 ± 5.472 | 7 |

At 1,500 MB the supplementary compliance contrast gave exact McNemar p = 0.015625 and Holm p = 0.046875. Eligibility and over-cap completion encode the same discordant draws in this experiment. At 1,700 MB the encoded proxy admitted all seven first proposals, yet all seven exceeded the measured resident cap. Bounded fallback returned seven verified alternatives that passed both subsequent visits. Five 1,600 MB schedules skipped a uniform first proposal before measurement. The measured verifier changed no selection relative to the mixed-only encoded counterfactual at 1,500 or 1,600 MB. Table S7 distinguishes the non-measured uniform skips from rejections based on an observed peak.

The robustness study redeployed the exact accepted artifacts 63 times across the 21 budget-by-draw cases. All **63/63** fresh visits passed, including all 21 visits for the seven 1,700 MB fallback artifacts, with **0/63** confirmed OOMs. The smallest new headroom was **1.671 MB**. These are technical visits nested within seven calibration draws and include a repeated artifact identity at 1,500 MB. The observations support repeated feasibility under the tested protocol. They do not establish a zero future failure rate. Table S9 and Figure S1 report the complete robustness observations.

### 4.3 Limitations

**Internal validity.** The analysis has seven independent calibration draws. Technical visits and optimizer repeats improve characterization within draw without increasing the paired sample size. With seven pairs and multiple endpoints, some consistent directions remain imprecise after adjustment. The additive TRAIN surrogate omits interactions among quantized blocks and can rank complete-model quality differently. Even under that surrogate, 20 of 210 supplementary DE runs fell short of the exact optimum at the tighter serialized cap. The competitive comparison changes both encoded search behavior and measured admission, so the registered headroom gain concerns the combined policy. The encoded-only counterfactual identifies when the measured step changed a selection. The native and optimized GPTQ paths differ in loading, cache implementation, and timing boundaries, and the vendor calibration and exact dense ancestry are unverified. GPTQ supplied no equal-footprint pairs. The native matched comparisons yielded mixed quality effects and no significant predictive or throughput superiority after adjustment.

**External validity.** Quality estimates come from fixed validation subsets of five datasets, one model family and one model size. Deployment evidence comes from one Windows build, CPU, runtime configuration, and synthetic request workload. The measured gate classifies past process peaks. Longer contexts, more concurrent requests, or a different runtime or memory state can shift those peaks. The smallest observed robustness headroom was 1.671 MB. The technical repetitions characterize this workload on the tested machine and leave future failure rates unresolved.

## 5. Conclusion and Future Directions

PhaseCert-DE links a custom discrete optimizer to measured deployment of the exact packed artifact. For **RQ1**, the seven-method benchmark showed quality and throughput trade-offs under common memory thresholds. Seven native activation pairs met the prescribed 5 MB footprint tolerance. Predictive and throughput differences did not reach significance after adjustment, and optimized GPTQ exceeded all tested thresholds. For **RQ2**, the four prospective stochastic arms each matched the exact surrogate optimum in 210 of 210 runs, with a mean cached PhaseCert-DE search time of about 0.116 seconds. Uniform Q5_K was the unique optimum at its serialized cap on all seven draws. Mixed allocations were optimal on two draws at the looser encoded limit.

For **RQ3**, adaptive mutation reached the surrogate optimum 4.914 generations sooner than fixed mutation on average, with Holm-adjusted p = 0.09375. Final fitness tied across both component ablations. For **RQ4**, the combined hard policy improved registered mean headroom by 24.591 MB and all seven hard-arm draws passed at each tested threshold. At 1,700 MB the resident screen changed all seven selections to fallback artifacts, which also passed their independent deployments. All 63 additional robustness visits passed. The results support measuring feasibility on the intended stack, where an encoded model-size estimate can be too optimistic.

Future work should test the procedure on additional model sizes and CPU platforms, estimate a safety margin from prospective working-set variability, and compare interaction-aware sensitivity models and independently memory-matched published quantization backends under the same native measurement boundary.

## 6. Open Science and Artifact Availability

The accompanying project materials contain the custom allocator, packing and measurement code, frozen run configurations, dependency specifications, optimization traces, and scripts for evidence replay. The experimental supplement identifies the pinned checkpoint, dataset revisions, and calibration and validation inputs. The evidence ledger connects the manuscript's tables and figures to the saved outputs. A permanent public archive and DOI remain pending. The original PhaseCert submission and its experimental evidence are retained as historical records.

## References

1. Zhao, J., Derakhshan, A., Hyman, J., Dong, J., Abdu Jyothi, S., Harris, I.: CoopQ: Cooperative Game Inspired Layerwise Mixed Precision Quantization for LLMs. Findings of the Association for Computational Linguistics: ACL 2026, 7566–7578 (2026). [Publication](https://aclanthology.org/2026.findings-acl.373/). [DOI](https://doi.org/10.18653/v1/2026.findings-acl.373).

2. Mai, A.-T., Pham, T.-S., Nguyen, X. T., Dao, T.-T.: UDP: Up-or-Down Precision Quantization for Large Language Models via Evolutionary Search. IEEE Access 14, 57033–57047 (2026). [Publication](https://ieeexplore.ieee.org/document/11471740). [DOI](https://doi.org/10.1109/access.2026.3680045).

3. Wang, J., Liu, F., Zhu, J., Guan, C., Yang, T., Jiang, L., Guan, H.: When Low-Rank Meets Mixed-Precision: Training-Free Joint Compression for Efficient LLM Inference. 2026 31st Asia and South Pacific Design Automation Conference (ASP-DAC), 604–610 (2026). [Publication](https://ieeexplore.ieee.org/document/11420818). [DOI](https://doi.org/10.1109/asp-dac66049.2026.11420818).

4. Zhou, C., Zhang, S., Zhou, Y., Gao, J., Qiao, Q., Weng, S., Zhang, W., Jin, C.: Balancing Fidelity and Plasticity: Aligning Mixed-Precision Fine-Tuning with Linguistic Hierarchies. Findings of the Association for Computational Linguistics: ACL 2026, 15885–15896 (2026). [Publication](https://aclanthology.org/2026.findings-acl.779/). [DOI](https://doi.org/10.18653/v1/2026.findings-acl.779).

5. Lee, S., Woo, S.-t., Jin, J.-g., Lee, C., Park, E.: AMQ: Enabling AutoML for Mixed-precision Weight-Only Quantization of Large Language Models. Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing, 35520–35538 (2025). [Publication](https://aclanthology.org/2025.emnlp-main.1799/). [DOI](https://doi.org/10.18653/v1/2025.emnlp-main.1799).

6. Lee, D., Song, H. O.: Q-Palette: Fractional-bit quantizers toward optimal bit allocation for efficient LLM deployment. Advances in Neural Information Processing Systems 38 (2025). [Publication](https://proceedings.neurips.cc/paper_files/paper/2025/hash/10df8641edc837ca49360d5fb1d182f0-Abstract-Conference.html).

7. Bai, R., Liu, B., Liu, Q.: SKIM: Any-bit quantization pushing the limits of post-training quantization. Proceedings of the 42nd International Conference on Machine Learning 267, 2520–2534 (2025). [Publication](https://proceedings.mlr.press/v267/bai25c.html).

8. Fan, S., Lao, Y.: Budget-Aware LLM Quantization and Low-Rank Correction via Information-Guided Subspace Matrices. Proceedings of the Thirty-Fifth International Joint Conference on Artificial Intelligence, 4269–4277 (2026). [Publication](https://ijcai.org/proceedings/2026/475). [DOI](https://doi.org/10.24963/ijcai.2026/475).

9. Huang, W., Qin, H., Liu, Y., Li, Y., Liu, Q., Liu, X., Benini, L., Magno, M., Zhang, S., Qi, X.: SliM-LLM: Salience-driven mixed-precision quantization for large language models. Proceedings of the 42nd International Conference on Machine Learning 267, 25672–25692 (2025). [Publication](https://proceedings.mlr.press/v267/huang25aa.html).

10. Guan, Z., Huang, H., Su, Y., Huang, H., Wong, N., Yu, H.: APTQ: Attention-aware Post-Training Mixed-Precision Quantization for Large Language Models. Proceedings of the 61st ACM/IEEE Design Automation Conference, 1–6 (2024). [Publication](https://doi.org/10.1145/3649329.3658498). [DOI](https://doi.org/10.1145/3649329.3658498).

11. Xiao, H., Yang, Q., Xie, D., XU, W., Su, Z., Yang, R., Liu, H., Zhou, W., Liu, Z., Wong, N.: Exploring Layer-wise Information Effectiveness for Post-Training Quantization in Small Language Models. Findings of the Association for Computational Linguistics: ACL 2026, 15753–15764 (2026). [Publication](https://aclanthology.org/2026.findings-acl.771/). [DOI](https://doi.org/10.18653/v1/2026.findings-acl.771).

12. Huang, W., Liao, Y., Chen, Y., Liu, J., Tan, H., Liu, S., Zhang, S., Yan, S., Qi, X.: MC#: Mixture Compressor for Mixture-of-Experts Large Models. IEEE Transactions on Pattern Analysis and Machine Intelligence 48(7), 7607–7621 (2026). [Publication](https://doi.org/10.1109/TPAMI.2026.3664873). [DOI](https://doi.org/10.1109/tpami.2026.3664873).

13. Pang, T., Mao, Y., Pan, Z., Qi, R., Zhang, B., He, X., Wu, J.: Efficient LLM Deployment in Consumer Electronics Applications via Resource-Aware and Salience-Guided Quantization. IEEE Transactions on Consumer Electronics 72(1), 2122–2134 (2026). [Publication](https://doi.org/10.1109/TCE.2025.3642866). [DOI](https://doi.org/10.1109/tce.2025.3642866).

14. Zhou, C., Zhou, Y., Wang, Y., Han, S., Qiao, Q., Li, H.: QPruner: Probabilistic Decision Quantization for Structured Pruning in Large Language Models. Findings of the Association for Computational Linguistics: NAACL 2025, 4276–4286 (2025). [Publication](https://aclanthology.org/2025.findings-naacl.240/). [DOI](https://doi.org/10.18653/v1/2025.findings-naacl.240).

15. Jiang, L., Sun, J., Lin, J., Li, H., Lu, M., Zhou, Y., Sun, G.: BR-MoE: A Memory-Budget-Aware Co-Design Framework for Efficient MoE Inference on Resource-Constrained GPUs. Proceedings of the 55th International Conference on Parallel Processing, 23–33 (2026). [Publication](https://doi.org/10.1145/3832810.3832877). [DOI](https://doi.org/10.1145/3832810.3832877).

16. Zhang, F., Liu, Y., Li, W., Wang, X., Bai, Q.: A Mixed Quantization Approach for Data-Free Quantization of LLMs. Proceedings of the 17th International Conference on Agents and Artificial Intelligence, 353–363 (2025). [Publication](https://doi.org/10.5220/0013159100003890). [DOI](https://doi.org/10.5220/0013159100003890).

17. Khalil, K., Hoque, K. A.: TOGGLE: Temporal Logic-Guided Large Language Model Compression for Edge. 2025 IEEE/ACM International Conference On Computer Aided Design (ICCAD), 1–9 (2025). [Publication](https://doi.org/10.1109/ICCAD66269.2025.11240962). [DOI](https://doi.org/10.1109/iccad66269.2025.11240962).

18. Xu, Z., Hu, X., Wu, Q., Yang, D.: RSAVQ: Riemannian sensitivity-aware vector quantization for large language models. Advances in Neural Information Processing Systems 38 (2025). [Publication](https://papers.neurips.cc/paper_files/paper/2025/hash/022a921af644da887f5930377f9d53d6-Abstract-Conference.html).

19. Zhou, Q.: Roofline-Guided Mixed Quantization and Kernel Co-Optimization for Efficient Large Language Model Inference on Arm CPUs. 2026 3rd International Conference on Digital Image Processing and Computer Applications (DIPCA), 123–129 (2026). [Publication](https://doi.org/10.1109/DIPCA70202.2026.11565905). [DOI](https://doi.org/10.1109/dipca70202.2026.11565905).

20. Wang, Z., Yao, J., Zhang, C., et al.: Efficient LLM Inference on ARM via Hardware-Aware Operator Co-design and Heuristic Mixed-Precision Search. 2026 IEEE International Symposium on Circuits and Systems (ISCAS), 3236–3240 (2026). [Publication](https://doi.org/10.1109/ISCAS66217.2026.11562390). [DOI](https://doi.org/10.1109/iscas66217.2026.11562390).

21. Jeong, H., Kim, J., Kwon, H., Lee, J., Lee, Y.: IterQuant: Iterative Quantization Framework for Mixed-Precision LLM Compression. 2026 Design, Automation &amp; Test in Europe Conference (DATE), 1–7 (2026). [Publication](https://doi.org/10.23919/DATE69613.2026.11539489). [DOI](https://doi.org/10.23919/date69613.2026.11539489).

22. Li, C., Lei, M., Zhang, Y., Cao, G., Wan, S.: Hardware-Aware Mixed-Precision Quantization and Memory-Efficient Zeroth-Order Fine-Tuning for In-vehicle Deployment of LLM. IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems (2026) (early access). [Publication](https://doi.org/10.1109/TCAD.2026.3738037). [DOI](https://doi.org/10.1109/tcad.2026.3738037).

23. Liu, F., Wang, Z., Xia, J., Zhao, J., Zhao, S., Li, J., Liu, J., Jiang, L., Guan, H.: FlexQuant: A Flexible and Efficient Dynamic Precision Switching Framework for LLM Quantization. Findings of the Association for Computational Linguistics: EMNLP 2025, 4152–4161 (2025). [Publication](https://aclanthology.org/2025.findings-emnlp.221/). [DOI](https://doi.org/10.18653/v1/2025.findings-emnlp.221).

24. Mooppil, G. K., Sasikumar, A., Mathur, A., Vairavasundaram, S.: Sensitivity-Guided Mixed-Precision Quantization-Aware Training for Large Language Models. IEEE Access 14, 84117–84145 (2026). [Publication](https://doi.org/10.1109/ACCESS.2026.3698449). [DOI](https://doi.org/10.1109/access.2026.3698449).

25. Kim, J., Seo, M., Nguyen, X. T.: Mixed INT4-INT8 LLM Quantization via Progressive Layerwise Assignment with Dynamic Sensitivity Estimation. 2025 IEEE International Symposium on Circuits and Systems (ISCAS), 1–5 (2025). [Publication](https://doi.org/10.1109/ISCAS56072.2025.11043378). [DOI](https://doi.org/10.1109/iscas56072.2025.11043378).

26. Page, M. J., McKenzie, J. E., Bossuyt, P. M., et al.: The PRISMA 2020 statement: an updated guideline for reporting systematic reviews. BMJ, n71 (2021). [Publication](https://doi.org/10.1136/bmj.n71). [DOI](https://doi.org/10.1136/bmj.n71).

27. Storn, R., Price, K.: Differential Evolution – A Simple and Efficient Heuristic for global Optimization over Continuous Spaces. Journal of Global Optimization 11(4), 341–359 (1997). [Publication](https://doi.org/10.1023/A:1008202821328). [DOI](https://doi.org/10.1023/a:1008202821328).

28. Frantar, E., Ashkboos, S., Hoefler, T., Alistarh, D.: GPTQ: Accurate Post-Training Quantization for Generative Pre-Trained Transformers. International Conference on Learning Representations (2023). [Publication](https://openreview.net/forum?id=tcbBPnfwxS).

29. Merity, S., Xiong, C., Bradbury, J., Socher, R.: Pointer Sentinel Mixture Models. International Conference on Learning Representations (2017). [Publication](https://openreview.net/forum?id=Byj72udxe).

30. Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S., Matena, M., Zhou, Y., Li, W., Liu, P. J.: Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer. Journal of Machine Learning Research 21(140), 1–67 (2020). [Publication](https://jmlr.org/papers/v21/20-074.html).

31. Bisk, Y., Zellers, R., Bras, R. L., Gao, J., Choi, Y.: PIQA: Reasoning about Physical Commonsense in Natural Language. Proceedings of the AAAI Conference on Artificial Intelligence 34(05), 7432–7439 (2020). [Publication](https://aaai.org/papers/07432-piqa-reasoning-about-physical-commonsense-in-natural-language/). [DOI](https://doi.org/10.1609/aaai.v34i05.6239).

32. Zellers, R., Holtzman, A., Bisk, Y., Farhadi, A., Choi, Y.: HellaSwag: Can a Machine Really Finish Your Sentence?. Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, 4791–4800 (2019). [Publication](https://aclanthology.org/P19-1472/). [DOI](https://doi.org/10.18653/v1/P19-1472).

33. Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., Tafjord, O.: Think You Have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge. arXiv:1803.05457 (2018). [Publication](https://arxiv.org/abs/1803.05457).

34. Wilcoxon, F.: Individual Comparisons by Ranking Methods. Biometrics Bulletin 1(6), 80–83 (1945). [Publication](https://doi.org/10.2307/3001968). [DOI](https://doi.org/10.2307/3001968).

35. Holm, S.: A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of Statistics 6(2), 65–70 (1979). [Publication](https://www.jstor.org/stable/4615733).

36. McNemar, Q.: Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages. Psychometrika 12(2), 153–157 (1947). [Publication](https://doi.org/10.1007/BF02295996). [DOI](https://doi.org/10.1007/BF02295996).

37. Microsoft: PROCESS_MEMORY_COUNTERS structure (psapi.h). Microsoft Learn (2024). [Publication](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters).
