# Follow-up: three analyses from saved data

24 December 2026. **All of this is exploratory.** The analyses were chosen after the main results were seen, and every result is reported. No model was run and nothing outside this folder was changed.

## Summary

**1. Mixed precision beats the best uniform model at 1,500 MB, loses slightly at 1,600 MB, and has no clear advantage at 1,700 MB.** All scores below come from the original validation panel, where both sides are fully scored.

- **1,500 MB, against Q4_K:** mixed perplexity is 2.0% lower on WikiText-2 and 1.2% lower on C4, in 7 of 7 draws. Both survive Holm correction, though C4 does not under a stricter check. ARC-Easy is 4.9 points higher, but that does not survive (p = 0.064). Mixed uses 68 MB more memory and decodes about 4% slower.
- **1,600 MB, against Q5_K:** mixed is *worse* on WikiText-2 in 7 of 7 draws, by 0.5% (Holm p = 0.007). The larger expanded panel agrees (0.4%, p = 0.004) and also passes the stricter check. This is below the project's 1% practical threshold. No other endpoint is significant.
- **1,700 MB, against Q5_K:** mixed perplexity is 0.3 to 0.4% lower in 7 of 7 draws, but nothing survives correction.

**2. DE and activation sensitivity cannot be told apart.** None of the ten matched tests is close to significant after correction. The panels could reliably detect perplexity changes of roughly 0.5 to 0.75%, and accuracy changes of about 2 to 4 points. A smaller real difference could have been missed.

**3. The submitted PDF does not come from any source in this repository.** It was made on 21 December through Pandoc and pdfTeX, a day after the repository's last version, and its text is different. Its source is missing. Symbols such as −, ≤, ∈ and Δ are truly absent from its pages, not just from copied text. **This changes reported results:** Table 9 gives penalty headroom as 1.166 MB when it is −1.166, and the PIQA change of −0.446 points appears as 0.446. The penalty formula has also lost its power of ten, which the code shows is 10⁶.

**What this means for the paper:** the evidence supports mixed precision at 1,500 MB only. At 1,700 MB it is inconclusive, and at 1,600 MB, the paper's main setting, uniform Q5_K is slightly better.

---

## 1. Mixed precision against the best uniform model that fits

### Choice of uniform model: confirmed

| Uniform model | File bytes | Saved peaks (bytes) | 1,500 | 1,600 | 1,700 |
|---|---|---|---|---|---|
| Q4_K | 1,239,434,272 | 1,429,463,040; 1,430,274,048 | fits | fits | fits |
| Q5_K | 1,403,208,736 | 1,597,235,200; 1,597,292,544 | no | fits | fits |
| Q6_K | 1,577,219,104 | no server visit saved | no | no | no |
| Q8_0 | 1,894,532,128 | 2,085,117,952; 2,084,970,496 | no | no | no |

Q6_K was never measured with the study's server workload. Four saved `llama-bench` runs peaked at 1,680.0 to 1,792.5 MB, so it exceeds 1,700 MB on at least two of them. That is a different workload. Sources are in `p1_uniform_choice.csv`.

### Panels

- **Original panel:** 16 windows per perplexity corpus and 128 items per accuracy task. Both sides are complete at all three caps. No scoring run is missing.
- **Expanded panel ("Option A" in the paper):** the original panel plus the same amount of new data, giving 32 windows and 256 items. It is complete for the 1,600 MB and matched comparisons only.
- **Missing on the expanded panel:** the added half was never scored for the 13 distinct mixed files at 1,500 MB (6) and 1,700 MB (7). That is 143 scoring commands, about **50 minutes** from saved timings, plus rebuilding any files no longer on disk. The full list is in `p1_missing_expanded_scores.csv`.

### 1,500 MB: hard policy against uniform Q4_K (original panel)

| Measure | Mixed mean ± SD | Uniform | Mixed minus uniform | Draws favouring mixed / tied / uniform |
|---|---|---|---|---|
| WikiText-2 PPL | 10.821 ± 0.025 | 11.046 | -0.225 | 7 / 0 / 0 |
| C4 PPL | 24.971 ± 0.034 | 25.277 | -0.307 | 7 / 0 / 0 |
| PIQA % | 74.777 ± 0.743 | 75.781 | -1.004 | 0 / 2 / 5 |
| HellaSwag % | 67.188 ± 0.638 | 67.188 | +0.000 | 2 / 3 / 2 |
| ARC-Easy % | 73.661 ± 1.670 | 68.750 | +4.911 | 7 / 0 / 0 |
| Peak memory MB | 1497.929 ± 0.208 | 1429.869 | +68.060 | 0 / 0 / 7 |
| Short decode tok/s | 18.760 ± 0.203 | 19.615 | -0.855 | 0 / 0 / 7 |
| Long decode tok/s | 17.485 ± 0.151 | 18.205 | -0.720 | 0 / 0 / 7 |

Two draws returned the same file, so there are six distinct mixed models here.

### 1,600 MB: hard policy against uniform Q5_K (original panel)

| Measure | Mixed mean ± SD | Uniform | Mixed minus uniform | Draws favouring mixed / tied / uniform |
|---|---|---|---|---|
| WikiText-2 PPL | 10.645 ± 0.027 | 10.591 | +0.054 | 0 / 0 / 7 |
| C4 PPL | 24.632 ± 0.062 | 24.574 | +0.058 | 2 / 0 / 5 |
| PIQA % | 74.107 ± 0.539 | 75.000 | -0.893 | 0 / 1 / 6 |
| HellaSwag % | 67.634 ± 0.886 | 68.750 | -1.116 | 0 / 2 / 5 |
| ARC-Easy % | 73.884 ± 0.886 | 73.438 | +0.446 | 3 / 3 / 1 |
| Peak memory MB | 1576.575 ± 14.656 | 1597.264 | -20.689 | 5 / 0 / 2 |
| Short decode tok/s | 18.115 ± 0.432 | 17.134 | +0.981 | 7 / 0 / 0 |
| Long decode tok/s | 16.898 ± 0.372 | 16.378 | +0.519 | 6 / 0 / 1 |

### 1,600 MB, expanded panel

| Measure | Mixed mean ± SD | Uniform | Mixed minus uniform | Draws favouring mixed / tied / uniform |
|---|---|---|---|---|
| WikiText-2 PPL | 10.108 ± 0.022 | 10.070 | +0.038 | 0 / 0 / 7 |
| C4 PPL | 22.482 ± 0.039 | 22.438 | +0.044 | 1 / 0 / 6 |
| PIQA % | 74.442 ± 0.209 | 75.000 | -0.558 | 0 / 0 / 7 |
| HellaSwag % | 69.252 ± 0.894 | 69.922 | -0.670 | 2 / 1 / 4 |
| ARC-Easy % | 76.507 ± 0.693 | 75.391 | +1.116 | 7 / 0 / 0 |

- **The memory saving is a side effect.** Five draws returned smaller files because the policy skipped uniform Q5_K. Those five also have the largest WikiText-2 losses.
- **Do not claim a speed gain over Q5_K.** The two sides were measured in different sessions, and one saved Q5_K visit was unusually slow (16.4 tok/s on short prompts). In same-session data the direction is inconsistent: mixed was 0.58 and 0.38 tok/s slower in one study (`runs/evidence/cpu-de-final-supplement-v1.md`, section D) and about 0.2 faster in today's check (`runs/q5k_check_2026_12/visits.csv`). This applies at 1,700 MB too.

### 1,700 MB: hard policy against uniform Q5_K (original panel)

| Measure | Mixed mean ± SD | Uniform | Mixed minus uniform | Draws favouring mixed / tied / uniform |
|---|---|---|---|---|
| WikiText-2 PPL | 10.554 ± 0.015 | 10.591 | -0.037 | 7 / 0 / 0 |
| C4 PPL | 24.471 ± 0.024 | 24.574 | -0.103 | 7 / 0 / 0 |
| PIQA % | 75.223 ± 0.381 | 75.000 | +0.223 | 2 / 5 / 0 |
| HellaSwag % | 68.080 ± 1.051 | 68.750 | -0.670 | 1 / 2 / 4 |
| ARC-Easy % | 73.326 ± 1.051 | 73.438 | -0.112 | 2 / 2 / 3 |
| Peak memory MB | 1665.737 ± 0.087 | 1597.264 | +68.473 | 0 / 0 / 7 |
| Short decode tok/s | 18.011 ± 0.082 | 17.134 | +0.877 | 7 / 0 / 0 |
| Long decode tok/s | 16.624 ± 0.138 | 16.378 | +0.245 | 6 / 0 / 1 |

**How to read the draw counts.** All seven draws at a cap are compared with the *same* uniform file on the same items. "7 of 7" shows a consistent direction. It is not seven independent tests of that file.

Sources: `runs/manifests/cpu-de-budget-v1-results.json`, keys `cases.<cap>.<draw>.arms.hard_verified.quality` and `.metrics`, and `historical_fixed.<model>`. I recomputed every original-panel score from its receipts and all matched. The source of each row is in `p1_mixed_v_uniform.csv`; draw values are in `p1_by_draw.csv`.

## 2. Item-level tests

**Method.** For each item or window, I averaged the difference over the seven draws, then resampled items or windows 10,000 times (seed 20261224). This keeps all draws of an item together. p-values are two-sided, taken from the share of resamples on each side of zero. Holm correction covers the five endpoints of each table. The difference is the first model minus the second, so **negative is better for perplexity and positive is better for accuracy**. Perplexity was tested on mean negative log likelihood and is shown as a percentage.

### Matched DE against activation sensitivity, original panel

| Endpoint | Difference | 95% interval | Mean NLL difference (nats) | Raw p | Holm p | Detectable at 80% power |
|---|---|---|---|---|---|---|
| WikiText-2 PPL | +0.06% | -0.47 to +0.58 | +0.00065 | 0.8049 | 1.0000 | 0.75% |
| C4 PPL | -0.18% | -0.65 to +0.28 | -0.00183 | 0.4538 | 1.0000 | 0.67% |
| PIQA | -1.00 pp | -2.68 to +0.11 | – | 0.1764 | 0.8819 | 2.07 pp |
| HellaSwag | -0.78 pp | -3.01 to +1.00 | – | 0.4950 | 1.0000 | 2.90 pp |
| ARC-Easy | -0.56 pp | -3.24 to +2.23 | – | 0.7105 | 1.0000 | 3.87 pp |

### Matched DE against activation sensitivity, expanded panel

| Endpoint | Difference | 95% interval | Mean NLL difference (nats) | Raw p | Holm p | Detectable at 80% power |
|---|---|---|---|---|---|---|
| WikiText-2 PPL | +0.09% | -0.28 to +0.48 | +0.00092 | 0.6387 | 1.0000 | 0.55% |
| C4 PPL | -0.25% | -0.58 to +0.07 | -0.00248 | 0.1334 | 0.5335 | 0.47% |
| PIQA | -1.00 pp | -2.34 to +0.17 | – | 0.1066 | 0.5329 | 1.80 pp |
| HellaSwag | -0.50 pp | -1.73 to +0.61 | – | 0.4372 | 1.0000 | 1.68 pp |
| ARC-Easy | -0.22 pp | -1.84 to +1.40 | – | 0.8201 | 1.0000 | 2.32 pp |

The activation model is one file shared by all seven draws.

### 1,500 MB mixed against Q4_K, original panel

| Endpoint | Difference | 95% interval | Mean NLL difference (nats) | Raw p | Holm p | Detectable at 80% power |
|---|---|---|---|---|---|---|
| WikiText-2 PPL | -2.03% | -2.99 to -1.14 | -0.02056 | 0.0002 | 0.0010 | 1.36% |
| C4 PPL | -1.21% | -2.08 to -0.39 | -0.01220 | 0.0036 | 0.0144 | 1.24% |
| PIQA | -1.00 pp | -3.79 to +1.67 | – | 0.4850 | 0.9699 | 3.93 pp |
| HellaSwag | +0.00 pp | -2.01 to +2.23 | – | 1.0000 | 1.0000 | 2.98 pp |
| ARC-Easy | +4.91 pp | +0.78 to +9.49 | – | 0.0214 | 0.0642 | 6.24 pp |

### 1,600 MB mixed against Q5_K, original panel

| Endpoint | Difference | 95% interval | Mean NLL difference (nats) | Raw p | Holm p | Detectable at 80% power |
|---|---|---|---|---|---|---|
| WikiText-2 PPL | +0.51% | +0.16 to +0.88 | +0.00513 | 0.0014 | 0.0070 | 0.51% |
| C4 PPL | +0.24% | -0.07 to +0.55 | +0.00237 | 0.1350 | 0.5399 | 0.44% |
| PIQA | -0.89 pp | -2.34 to +0.11 | – | 0.1906 | 0.5717 | 1.81 pp |
| HellaSwag | -1.12 pp | -3.12 to +0.56 | – | 0.2600 | 0.5717 | 2.63 pp |
| ARC-Easy | +0.45 pp | -0.89 to +2.23 | – | 0.6687 | 0.6687 | 2.25 pp |

### 1,600 MB mixed against Q5_K, expanded panel

| Endpoint | Difference | 95% interval | Mean NLL difference (nats) | Raw p | Holm p | Detectable at 80% power |
|---|---|---|---|---|---|---|
| WikiText-2 PPL | +0.38% | +0.15 to +0.63 | +0.00377 | 0.0008 | 0.0040 | 0.34% |
| C4 PPL | +0.20% | -0.03 to +0.43 | +0.00196 | 0.0990 | 0.3960 | 0.33% |
| PIQA | -0.56 pp | -1.62 to +0.50 | – | 0.3086 | 0.6171 | 1.50 pp |
| HellaSwag | -0.67 pp | -1.95 to +0.50 | – | 0.3100 | 0.6171 | 1.78 pp |
| ARC-Easy | +1.12 pp | -0.28 to +2.68 | – | 0.1410 | 0.4230 | 2.14 pp |

### 1,700 MB mixed against Q5_K, original panel

| Endpoint | Difference | 95% interval | Mean NLL difference (nats) | Raw p | Holm p | Detectable at 80% power |
|---|---|---|---|---|---|---|
| WikiText-2 PPL | -0.35% | -0.78 to +0.09 | -0.00348 | 0.1232 | 0.4928 | 0.63% |
| C4 PPL | -0.42% | -0.90 to -0.00 | -0.00421 | 0.0500 | 0.2500 | 0.65% |
| PIQA | +0.22 pp | +0.00 to +0.56 | – | 0.2632 | 0.7499 | 0.44 pp |
| HellaSwag | -0.67 pp | -1.90 to +0.33 | – | 0.2500 | 0.7499 | 1.56 pp |
| ARC-Easy | -0.11 pp | -2.57 to +2.34 | – | 0.9671 | 0.9671 | 3.41 pp |

The C4 interval at 1,700 MB only just excludes zero, by less than the rounding error. Treat it as inconclusive.

### Exact McNemar tests per draw (secondary)

There are 126 tests: three accuracy tasks, seven draws and six comparison-panel pairs. Three have raw p < 0.05, fewer than the six or so expected by chance if the tests were independent:

- ARC-Easy at 1,500 MB, draws 2026121606 and 2026121609: 10 items only mixed got right against 1 for Q4_K (p = 0.012). These two draws are the **same file**, so this is one result.
- PIQA, matched, expanded panel, draw 2026121603: 0 against 6 in favour of activation (p = 0.031).

None survives Holm correction over the 21 tests in its comparison; the smallest corrected p is 0.246. All results are in `p2_mcnemar.csv`.

### Rounding error

Only cumulative perplexity was saved, to 4 decimals. The loss of window *i* is *i* ln(PPL_i) − (*i* − 1) ln(PPL_(i−1)).

- One window's loss is off by at most 0.00005 nats, and a difference between two models by at most 0.0001.
- The errors mostly cancel in the mean, leaving at most 0.000015 nats. The sampling error is 0.0012 to 0.0048 nats, at least 80 times larger, so rounding does not affect the conclusions (apart from the C4 borderline case above).

### What the panels can detect

The last column of each table gives the difference that would be detected 80% of the time at an uncorrected 0.05 level.

- **Perplexity:** about 0.3 to 0.75% for closely matched models, and 1.2 to 1.4% against Q4_K. For most comparisons this is finer than the 1% practical threshold.
- **Accuracy:** mostly 1.5 to 4 points, and 6 points for ARC-Easy against Q4_K. The project's 2-point threshold is therefore often out of reach.
- **One draw alone:** McNemar needs at least six items changing in the same direction. That is 4.7 points on 128 items and 2.3 points on 256.
- **After correction** the limits are about 22% larger (`p2_bootstrap.csv`, `mde80_holm_first_step`).
- **Ignore the small PIQA figure at 1,700 MB.** Only two items ever changed, too few to estimate the variation.

### Limits

- The intervals cover variation between items for these seven draws. They do not cover variation between calibration draws.
- Sixteen windows is a small sample, and they come in four groups of four neighbouring windows. The bootstrap can be too optimistic at that size.
- **Check with ordinary t-tests on the windows, Holm-corrected the same way:** two of the four significant perplexity results hold: WikiText-2 at 1,500 MB (p = 0.004) and WikiText-2 at 1,600 MB on the expanded panel (p = 0.022). Two do not: C4 at 1,500 MB (p = 0.064) and WikiText-2 at 1,600 MB on the original panel (p = 0.073). Treat those two as suggestive. Uncorrected values are in `p2_bootstrap.csv`, `p_t_test_check`.
- The two panels overlap, so the expanded result is not an independent repeat of the original one.

## 3. Which manuscript is current?

### Versions found

| Location | File | Format | Modified (local) | Title |
|---|---|---|---|---|
| repository | `paper/draft.md` | md | 2026-12-20 13:28 | PhaseCert-DE: Memory-Verified Differential Evolution for Block-Wise Mixed-Precision Quantization of Large Language Models on CPUs |
| repository | `paper/phasecert-de.tex` | tex | 2026-12-20 13:28 | PhaseCert-DE: Memory-Verified Differential Evolution for Block-Wise Mixed-Precision Quantization of Large Language Models on CPUs |
| repository | `paper/phasecert-de.pdf` | pdf | 2026-12-20 13:28 | PhaseCert-DE: Memory-Verified Differential Evolution for Block-Wise Mixed-Precision Quantization of Large Language Models on CPUs |
| repository, supplement | `paper/experimental-supplement.md` | md | 2026-12-20 13:28 | PhaseCert-DE experimental supplement |
| course folder, outside repository | `Final Phase-Cert Submission/Group-14_Proposed_Solution_and_Experimentation_PhaseCert_DE.pdf` | pdf | 2026-12-21 16:56 | PhaseCert-DE: Memory-Verified Differential Evolution for Block-Wise Mixed-Precision Quantization of Large Language Models on CPUs |
| course folder, outside repository | `assignment_2_submissions/Group-14_Proposed_Solution_and_Experimentation.docx` | docx | 2026-12-07 22:03 | PhaseCert: Memory-Verified Block-Wise Mixed-Precision Quantization on a CPU |
| course folder, outside repository | `assignment_2_submissions/Group-14_Proposed_Solution_and_Experimentation.pdf` | pdf | 2026-12-07 22:11 | PhaseCert: Memory-Verified Block-Wise Mixed-Precision Quantization on a CPU |
| course folder, outside repository | `sendable/paper/draft.md` | md | 2026-12-06 12:11 | PhaseCert |
| course folder, outside repository | `Final selected topics/ST-AI-2026-A2-Group14-PhaseAwareMPQ-claude/paper/draft.md` | md | 2026-12-06 12:11 | PhaseCert |
| course folder, outside repository | `ST-AI-2026-A2-Group14-PhaseAwareMPQ/paper/draft.md` | md | 2026-12-01 17:20 | Latency-aware allocation feasibility for layer-wise mixed-precision LLM quantization |

Dates are file timestamps. The repository holds one current version in three formats, all saved on 20 December at 13:28. Files outside the repository were only read. The two 6 December drafts are identical. Hashes are in `p3_versions.csv`.

### The submitted PDF

- **It is the 21 December file in `Final Phase-Cert Submission`.** It has 24 pages and its abstract starts with the sentence you quoted. I am matching on those two points; I cannot see what was actually uploaded.
- **No source in the repository produced it.** The sentence appears in no `.md` or `.tex` file here. The repository PDF also has 24 pages, but it opens with a different abstract. Only 29% of the submitted PDF's eight-word sequences also occur in `paper/draft.md`, and 20% in the `.tex`.
- **How it was made:** its metadata says "LaTeX via pandoc", pdfTeX 1.40.29 from TeX Live 2026, 21 December 13:32 UTC. The repository PDF was made by a different tool, xdvipdfmx, on 20 December.
- **You need to find its source.** It is probably a Word or Markdown file, or an Overleaf project, belonging to whoever built the PDF on 21 December. Without it, the submitted paper cannot be corrected cleanly.

### Where the symbols were lost

They were lost **when pdfTeX compiled the Pandoc output**. The drawn pages confirm that the symbols are not there: in all 24 pages, the math symbol font draws only one minus sign and one ∈.

The pattern points to the cause [inferred, because the source and log are missing]:

- Characters that survived, ×, ± and ², are in the basic Latin-1 set, which pdfTeX handles by default.
- Characters that vanished, −, ≤, ∈, Δ, ∼ and ⁶, are not. pdfTeX reports "Unicode character … not set up for use with LaTeX", skips the character and carries on if errors are ignored.
- Ordinary keyboard hyphens survived. That is why Table 8 correctly shows -1.166 while Table 9 does not.

| Page | Submitted PDF shows | Should read |
|---|---|---|
| 6 | KL_jf = KL(a(j,f)) KL(a0) | Delta-KL_jf = KL(a(j,f)) - KL(a0) |
| 6 | B(F1)=84 | B(F-1)=84 |
| 6 | Eq. 1 sums run to B1 | B-1 |
| 6 | Eq. 1: round(10^6 KL) | round(10^6 Delta-KL) |
| 6 | Eq. 1: E(x) Cs, 0xj<F, xj | E(x) <= Cs, 0 <= xj < F, xj element of [set symbol also lost; probably Z] |
| 6 | UijU(0,1) | Uij ~ U(0,1) |
| 6 | Eq. 2: 0.35+0.50(1pg1) | 0.35+0.50(1-p_{g-1}) |
| 6 | Eq. 2: xa + mg(xb xc) | xa + mg(xb - xc) |
| 7 | Eq. 2: j=j | j = j* |
| 7 | e=E(z)Cs>0 | e=E(z)-Cs>0 |
| 11 | since LLc | since L <= Lc |
| 18 | max(0, E + H C) / C x 10 x (B2F + 1) | max(0, E + H - C) / C x 10^6 x (B2F + 1) |
| 18 | Table 9: penalty headroom 1.166 | -1.166 |
| 18 | Tables 9, 9a heading + / = / | + / = / - |
| 19 | PIQA ... from 0.446 percentage points | -0.446 |

This list covers what I found and may not be complete.

### How to fix it (not done)

1. In the source, replace the raw characters with LaTeX commands inside math: `-`, `\le`, `\in`, `\Delta`, `\sim`, `10^6`. This is the most reliable fix.
2. Or keep the characters and define them in the preamble, for example `\DeclareUnicodeCharacter{2212}{\ensuremath{-}}`, with similar lines for 2264 (≤), 2208 (∈), 0394 (Δ), 223C (∼) and 2076 (⁶).
3. Switching to XeLaTeX or LuaLaTeX can also work, but only if the fonts contain every symbol. Check the log for "Missing character".
4. Whichever you use, stop on errors, search the log for "not set up for use with LaTeX", and compare every negative number in the PDF with the source.

### The exact penalty formula

From `src/phasecert/cpu_corrective.py`, lines 39-49 (`PenaltyProblem`):

**J(x) + round[ 0.64 × max(0, E(x) + H − C) / C × (B²F + 1) × 10⁶ ]**

- E(x) is the file size in bytes, H = 190,827,488 and C = 1,600,000,000 bytes. The 1,500 and 1,700 MB runs use the same form with their own cap (`cpu_budget_protocol.py`, line 41).
- B = 28 blocks and F = 4 formats, so (B²F + 1) × 10⁶ = 3,137 × 10⁶ = 3,137,000,000.
- 0.64 is `ablation.lambda` in `runs/manifests/cpu-de-prospective-plan.json`; H is `training_proxy.overhead_bytes` in the same file.
- `round` is Python's: nearest integer, ties to even.

The submitted PDF prints "E + H  C" and "× 10 ×", so both the minus and the ⁶ are missing. The repository's paper and supplement do not give this formula at all.

## Files

| File | Content |
|---|---|
| `p1_uniform_choice.csv`, `p1_mixed_v_uniform.csv`, `p1_by_draw.csv`, `p1_missing_expanded_scores.csv` | Part 1 |
| `p2_bootstrap.csv`, `p2_mcnemar.csv`, `p2_rounding.csv` | Part 2 |
| `p2_sources.csv` | The score receipt behind every quality number |
| `p3_versions.csv`, `p3_lost_symbols.csv` | Part 3 |
| `scores.py`, `analysis.py`, `extras.py` | Scripts. Run `analysis.py`, then `extras.py`, from this folder |
