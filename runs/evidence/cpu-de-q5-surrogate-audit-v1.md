# Experiment 2 supplementary Q5_K audit

The serialized-cap experiment used one fixed first-slot DE seed per draw and capped encoded bytes at the verified uniform Q5_K file size. This held the byte budget constant across draws and avoided choosing a seed after seeing outcomes. The instructor's measured gate uses a 1,600,000,000-byte resident working-set ceiling on every visit and at most 5,000,000 bytes between the two arm means. The original accounting mechanism subtracts 190,827,488 bytes from the resident cap, giving 1,409,172,512 encoded bytes, 5,963,776 bytes above the serialized control. Serialized-file size is an allocation bound. The measured gate uses actual peaks.

## Exact TRAIN-surrogate optima

The primary integer cost sums the rounded per-block TRAIN KL penalties in millionths. The implemented combined objective is 3,137 times the primary cost plus the ordered rank penalty. A no-good constraint certified the best distinct map. Excluding all four uniform maps certified the best mixed alternative. All MILP solves were independent diagnostics with matching objectives and dual bounds at zero solver gap. Format counts are Q4_K/Q5_K/Q6_K/Q8_0.

| Bound | Draw | MILP optimum counts | Primary | Tie term | Q5_K primary | Best mixed primary | Best mixed tie | Mixed gap | Unique primary optimum | Tie-break decisive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serialized | 2026121603 | 0/28/0/0 | 12697 | 406 | 12697 | 13436 | 400 | 739 | yes | no |
| serialized | 2026121604 | 0/28/0/0 | 9928 | 406 | 9928 | 10441 | 414 | 513 | yes | no |
| serialized | 2026121605 | 0/28/0/0 | 10459 | 406 | 10459 | 11022 | 400 | 563 | yes | no |
| serialized | 2026121606 | 0/28/0/0 | 10301 | 406 | 10301 | 10890 | 401 | 589 | yes | no |
| serialized | 2026121607 | 0/28/0/0 | 12365 | 406 | 12365 | 12907 | 395 | 542 | yes | no |
| serialized | 2026121609 | 0/28/0/0 | 9565 | 406 | 9565 | 10116 | 400 | 551 | yes | no |
| serialized | 2026121610 | 0/28/0/0 | 9201 | 406 | 9201 | 9711 | 399 | 510 | yes | no |
| resident_derived | 2026121603 | 0/28/0/0 | 12697 | 406 | 12697 | 12898 | 402 | 201 | yes | no |
| resident_derived | 2026121604 | 1/26/1/0 | 9898 | 421 | 9928 | 9898 | 421 | 0 | yes | no |
| resident_derived | 2026121605 | 0/28/0/0 | 10459 | 406 | 10459 | 10475 | 402 | 16 | yes | no |
| resident_derived | 2026121606 | 0/28/0/0 | 10301 | 406 | 10301 | 10374 | 422 | 73 | yes | no |
| resident_derived | 2026121607 | 2/24/2/0 | 12278 | 416 | 12365 | 12278 | 416 | 0 | yes | no |
| resident_derived | 2026121609 | 0/28/0/0 | 9565 | 406 | 9565 | 9651 | 421 | 86 | yes | no |
| resident_derived | 2026121610 | 0/28/0/0 | 9201 | 406 | 9201 | 9215 | 420 | 14 | yes | no |

Uniform Q5_K is the unique primary optimum on 7/7 draws at the serialized cap and 5/7 at the resident-derived cap. The extra encoded constraint changes two optima. The rank penalty changes none of the winning maps. The fixed first-slot DE seed reproduced the seven original serialized-cap returns.

Near-optimality is reported as the certified gap in these objective units without a post-hoc cutoff. The raw diagnostic receipts include unrounded additive KL, encoded size, and effective bits. These are cached TRAIN-surrogate quantities. The measured comparison uses the frozen Option A panel.

## Stochastic reproducibility

| Bound | Draw | Uniform /30 | Mixed /30 | Unique uniform/mixed | Exact /30 | Combined gap range | Mean gap | First-hit generation median (range) | Encoded byte range | Effective bits range | Optimizer s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serialized | 2026121603 | 30 | 0 | 1/0 | 30 | 0–0 | 0.0 | 19 (0–35) | 1,403,208,736–1,403,208,736 | 5.500000–5.500000 | 2.585 |
| serialized | 2026121604 | 29 | 1 | 1/1 | 29 | 0–1609289 | 53643.0 | 22 (0–31) | 1,397,725,216–1,403,208,736 | 5.466518–5.500000 | 2.642 |
| serialized | 2026121605 | 30 | 0 | 1/0 | 30 | 0–0 | 0.0 | 18 (0–37) | 1,403,208,736–1,403,208,736 | 5.500000–5.500000 | 2.517 |
| serialized | 2026121606 | 30 | 0 | 1/0 | 30 | 0–0 | 0.0 | 19.5 (0–30) | 1,403,208,736–1,403,208,736 | 5.500000–5.500000 | 2.484 |
| serialized | 2026121607 | 11 | 19 | 1/1 | 11 | 0–1700243 | 1076820.6 | 29 (18–34) | 1,397,725,216–1,403,208,736 | 5.466518–5.500000 | 2.606 |
| serialized | 2026121609 | 30 | 0 | 1/0 | 30 | 0–0 | 0.0 | 22 (0–36) | 1,403,208,736–1,403,208,736 | 5.500000–5.500000 | 2.569 |
| serialized | 2026121610 | 30 | 0 | 1/0 | 30 | 0–0 | 0.0 | 22 (0–32) | 1,403,208,736–1,403,208,736 | 5.500000–5.500000 | 2.677 |
| resident_derived | 2026121603 | 30 | 0 | 1/0 | 30 | 0–0 | 0.0 | 19 (0–33) | 1,403,208,736–1,403,208,736 | 5.500000–5.500000 | 2.695 |
| resident_derived | 2026121604 | 0 | 30 | 0/1 | 30 | 0–0 | 0.0 | 20.5 (0–30) | 1,403,574,304–1,403,574,304 | 5.502232–5.502232 | 2.611 |
| resident_derived | 2026121605 | 30 | 0 | 1/0 | 30 | 0–0 | 0.0 | 22.5 (0–37) | 1,403,208,736–1,403,208,736 | 5.500000–5.500000 | 2.635 |
| resident_derived | 2026121606 | 30 | 0 | 1/0 | 30 | 0–0 | 0.0 | 15 (0–36) | 1,403,208,736–1,403,208,736 | 5.500000–5.500000 | 2.727 |
| resident_derived | 2026121607 | 0 | 30 | 0/1 | 30 | 0–0 | 0.0 | 20.5 (7–39) | 1,403,939,872–1,403,939,872 | 5.504464–5.504464 | 2.649 |
| resident_derived | 2026121609 | 30 | 0 | 1/0 | 30 | 0–0 | 0.0 | 18 (0–30) | 1,403,208,736–1,403,208,736 | 5.500000–5.500000 | 2.610 |
| resident_derived | 2026121610 | 30 | 0 | 1/0 | 30 | 0–0 | 0.0 | 24 (0–31) | 1,403,208,736–1,403,208,736 | 5.500000–5.500000 | 2.665 |

| Bound | Runs | Uniform returns | Mixed returns | Distinct uniform/mixed | Exact hits | Fitness calls | DE s | MILP s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serialized | 210 | 190 | 20 | 1/2 | 190 | 678,720 | 18.081 | 0.179 |
| resident_derived | 210 | 150 | 60 | 1/2 | 210 | 678,720 | 18.593 | 0.210 |

The same 30 optimizer seed IDs are nested within each of seven calibration draws. They describe search reproducibility on these profiles. First-hit generation refers to the certified combined optimum and includes the initialization at generation zero.

## Measured comparison eligibility

| Draw | First-slot counts | First-slot encoded bytes | Old mixed slot | Old mixed peak MB | Interleaved absolute RAM difference MB | Eligibility |
| --- | --- | --- | --- | --- | --- | --- |
| 2026121603 | 0/28/0/0 | 1,403,208,736 | 2 | 1567.572 | n/r | uniform return |
| 2026121604 | 1/26/1/0 | 1,403,574,304 | 1 | 1597.661 | 0.139264 | matched archived pair |
| 2026121605 | 0/28/0/0 | 1,403,208,736 | 2 | 1568.260 | n/r | uniform return |
| 2026121606 | 0/28/0/0 | 1,403,208,736 | 2 | 1568.113 | n/r | uniform return |
| 2026121607 | 2/24/2/0 | 1,403,939,872 | 1 | 1598.390 | 0.976896 | matched archived pair |
| 2026121609 | 0/28/0/0 | 1,403,208,736 | 2 | 1568.016 | n/r | uniform return |
| 2026121610 | 0/28/0/0 | 1,403,208,736 | 2 | 1568.014 | n/r | uniform return |

The original deployment policy takes the fixed first-slot DE proposal on every draw. The old mixed-only comparison skipped uniform maps and moved to the lower second-slot bound. Uniform returns count as valid outcomes here. Lower-budget historical mixed packs reached about 1,568 MB, around 29–30 MB below the separately measured Q5_K footprint. The two archived interleaved pairs already measure the genuine first-slot mixed candidates. Their identical artifact and panel receipts suffice for this conditional comparison. New deployments and new inference both total zero.

| Archived draw | Mixed peak MB | Q5_K peak MB | WikiText-2 ΔPPL | C4 ΔPPL | PIQA Δpp | HellaSwag Δpp | ARC-Easy Δpp | Short decode Δtok/s | Long decode Δtok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026121604 | 1597.055 | 1597.194 | +0.0094 | -0.0228 | -0.7812 | +0.0000 | +1.9531 | -0.582 | -0.236 |
| 2026121607 | 1598.001 | 1597.024 | +0.0058 | +0.0064 | -0.3906 | +0.3906 | +1.9531 | -0.381 | -0.097 |

Differences are mixed minus Q5_K. The two pairs are descriptive. The smallest exact two-sided signed-rank p-value with two nonzero paired differences is 0.5. The five same-artifact returns are structural quality ties and contribute no additional matched mixed deployment contrasts.

The 20 mixed DE returns at the serialized cap were suboptimal. Extra stochastic exploration therefore finds alternative assignments, while the certified objective explains why the fixed-seed experiment selected uniform Q5_K. Under the resident-derived cap all 210 DE runs reached the exact combined optimum. The two archived mixed pairs support a trade-off discussion and leave population-level comparative quality or speed effects unresolved. This completes the Q5_K investigation under the frozen selection policy.

[Frozen plan](../manifests/cpu-de-q5-surrogate-audit-v1-plan.json) · [Results and trace hashes](../manifests/cpu-de-q5-surrogate-audit-v1-results.json) · [Verification record](../manifests/cpu-de-q5-surrogate-audit-v1-verification.json) · [Original Experiment 2](cpu-de-q5-matched-v1.md)
