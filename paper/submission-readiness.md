# PhaseCert-DE submission readiness

## Manuscript and reproducibility files

- [Final manuscript in Markdown](draft.md)
- [Editable Springer LNCS source](phasecert-de.tex), [numbered bibliography](references.bib), [LNCS class](llncs.cls), and [citation-order bibliography style](phasecert-lncs.bst)
- [Compiled manuscript](phasecert-de.pdf)
- [Experimental supplement](experimental-supplement.md), [25-study literature supplement](literature-comparison.md), and [publication evidence ledger](publication-evidence.md)
- [Original submission to final manuscript change summary](manuscript-changes.md)

For Overleaf, the source file is phasecert-de.tex. Keep its class, bibliography, style, and three figure inputs alongside it. The main figure inputs are prisma-flow.png, phasecert-allocation.pdf, and phasecert-prospective-optimizer.pdf. The experimental supplement also uses phasecert-robustness.svg and phasecert-optimizer.svg; corresponding PDFs are provided. The approved PRISMA image is preserved in its existing raster format. The current result and architecture figure pairs retain editable SVG sources. The supplementary historical optimizer plot retains its existing editable SVG source and a vector PDF export.

The LNCS template is Springer's llncs v2.26, distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The class is unmodified. The bibliography style is derived from Springer's splncs04.bst and disables alphabetical sorting to keep the verified corpus numbers stable across the manuscript and supplements. [CTAN template package and attribution](https://ctan.org/tex-archive/macros/latex/contrib/llncs)

## Instructor feedback

| Requirement | Status | Submission evidence and limits |
| --- | --- | --- |
| FP16, uniform INT8/INT4, sensitivity-based mixed precision, and optimized CPU GPTQ/AWQ | Complete for the tested categories | Tables 3–6. Native uniform labels describe eligible Transformer matrices. The fixed OpenVINO GPTQ path uses packed U4 kernels. |
| Common resident RAM caps | Complete for the declared test | Tables 5, 8 and 9 apply the same post-execution thresholds. Lifetime working set includes loading. Serialized bytes and peak commit are separate. |
| Comparable actual footprints across all baselines | Partial | Seven registered activation matches, seven additional adjusted activation matches at each secondary cap, and two historical Q5_K matches. GPTQ, FP16, and Q8_0 exceeded every tested cap. |
| WikiText-2/C4 PPL, PIQA/HellaSwag/ARC-Easy accuracy, measured resident RAM and CPU throughput | Complete on the named subsets and workload | Tables 4–5 and Supplement S2. Option A includes all seven methods. The original panel remains the registered analysis panel. |
| Mean and sample SD, Wilcoxon, Holm, and + / = / − | Complete for applicable comparisons | Tables 4–8 and S12 distinguish the calibration draw from technical visits and optimizer seeds. |
| Equal-footprint significant predictive or throughput superiority over SOTA | Not established | Adjusted matched comparisons are nonsignificant, and optimized GPTQ supplied no equal-footprint pairs. |
| Memory-certificate ablation, headroom, OOM percentages and denominators | Complete | Tables 8–9 and S5–S9. Registered headroom improved by 24.591 MB, exact p = 0.015625. Both arms had 0/14 confirmed OOMs per cap. |
| Section 3 editable vector diagram and time/space Big-O | Complete | Editable Figure 2, four numbered equations, and §3.4. |

## Assignment and detailed guideline

| Requirement | Status | Evidence or remaining handoff |
| --- | --- | --- |
| Title, 150–250 word abstract and paragraph structure | Complete | Exact title, six sentences, 192 words, one paragraph. |
| Introduction and contributions | Complete | Motivation, grouped landscape, specific gap, mechanism, three bullets with the required phrase, and roadmap. |
| PRISMA and 25-study gap matrix | Preserved | Existing approved content and diagram retained as supplied. No separately identifiable approved replacement was found in the manuscript materials. Two P3 ratings were updated from original primary evidence while PRISMA counts stayed fixed. |
| Custom nature-inspired optimizer, equations, pseudocode, walkthrough and complexity | Complete | Section 3; MILP is a separate exact surrogate reference. |
| At least 30 seeds, convergence and fitness variance graphics, component ablations | Complete | 30 seeds per arm per draw, 840 optimizer runs, Figure 3, and Table S10. Observed variance in final gap is zero for all prospective arms. |
| Three or four RQs, results, limitations, future directions | Complete | Four RQs mapped to the main tables, experimental supplement, and figures. Sections 4.3 and 5 distinguish observed outcomes from generalization. |
| Springer LNCS single-column deliverables | Prepared | Editable local sources and a checked 24-page PDF. Overleaf upload and sharing are team submission steps. |
| Open Science | Pending public release | The local reproducibility files are ready for team review. A permanent public repository or DOI has not been verified. |
| Page-one roster and verified contribution matrix | Partial | The roster is on page one. Individual responsibilities require team confirmation before adding a contribution matrix. |
| Classroom handoff and seminar | Pending | Team to assign a single submitter, provide the slide deck, meet the presentation time and participation requirements, and share authorized Overleaf access. |

## Team confirmations

- Confirm the individual contribution matrix against the team's records. The verified roster is Betanya Addisalem, Bethlehem Woldekidan, Meron Sisay, Tsega Ephrem, and Tselot Million.
- Confirm the official repository destination and release permissions for source, run logs, and artifact metadata. Provide a permanent archive and DOI only after deposit and verification.
- Confirm the submission account, submitter, Overleaf link, authorized editor access, and slide-deck handoff.
- Review the final compiled proof as a group. The supplied guidelines require a single column but give no numerical manuscript page limit.

Publication, upload, and sharing were left for the authorized team. No additional experiment is required to report this closed study on its measured scope. Stronger matched-SOTA and future-reliability claims need different evidence and remain outside the submission's conclusions.
