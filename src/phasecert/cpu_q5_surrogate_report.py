"""Summarize the cached-profile diagnostics and the existing measured comparison."""

from statistics import fmean, median
from time import perf_counter

from . import cpu_q5_matched as prior
from .cpu_final_extension import RESULTS as FINAL_RESULTS
from .cpu_q5_matched_report import old_matches
from .cpu_q5_surrogate_audit import EVIDENCE, PLAN, RESULTS, VERIFICATION
from .m2_protocol import read
from .m2_summary import atomic_text, table
from .manifest import now, sha256, write_json


def trace_summary(traces, reference):
    uniform = {r["map_sha256"] for r in traces if len(r["counts"]) == 1}
    mixed = {r["map_sha256"] for r in traces if len(r["counts"]) > 1}
    gaps = [r["objective_gap"] for r in traces]
    hits = [row["best_objective_history"].index(reference["objective"]) for row in traces if row["objective_gap"] == 0]
    return {"runs": len(traces), "uniform_returns": sum(len(row["counts"]) == 1 for row in traces),
            "mixed_returns": sum(len(row["counts"]) > 1 for row in traces), "uniform_map_ids": sorted(uniform),
            "mixed_map_ids": sorted(mixed), "exact_hits": gaps.count(0), "combined_gap_min": min(gaps),
            "combined_gap_max": max(gaps), "combined_gap_mean": fmean(gaps),
            "primary_gap_max_micro_kl": max(r["primary_micro_kl"]-reference["primary_micro_kl"] for r in traces),
            "hit_generation_median": median(hits) if hits else None,
            "hit_generation_range": [min(hits), max(hits)] if hits else None,
            "encoded_range": [min(r["encoded_bytes"] for r in traces), max(r["encoded_bytes"] for r in traces)],
            "bits_range": [min(r["effective_bits"] for r in traces), max(r["effective_bits"] for r in traces)],
            "optimizer_seconds": sum(r["seconds"] for r in traces),
            "fitness_calls": sum(r["fitness_evaluations"] for r in traces)}


def build(plan, cases):
    output = {"protocol_sha256": sha256(PLAN), "cases": {}, "totals": {}, "deployment": {}}
    for kind, draws in cases.items():
        summary = output["cases"][kind] = {}
        for draw, case in draws.items():
            milp = case["milp"]
            optimum, mixed, other, q5 = (milp[k] for k in ("optimum", "best_mixed", "best_distinct", "uniform_q5"))
            summary[draw] = {"milp": milp, "milp_seconds": case["milp_seconds"], "trace_sha256": case["sha256"],
                             "trace_path": case["receipt"], "q5_primary_optimal": q5["primary_micro_kl"] == optimum["primary_micro_kl"],
                             "mixed_primary_optimal": mixed["primary_micro_kl"] == optimum["primary_micro_kl"],
                             "primary_unique": other["primary_micro_kl"] > optimum["primary_micro_kl"],
                             "tie_break_decisive": other["primary_micro_kl"] == optimum["primary_micro_kl"]
                                                   and other["objective"] > optimum["objective"],
                             "combined_unique": other["objective"] > optimum["objective"],
                             "de": trace_summary(case["traces"], optimum)}
        values = [row["de"] for row in summary.values()]
        output["totals"][kind] = {k: sum(row[k] for row in values) for k in (
            "runs", "uniform_returns", "mixed_returns", "exact_hits", "optimizer_seconds", "fitness_calls")}
        output["totals"][kind]["milp_seconds"] = sum(row["milp_seconds"] for row in summary.values())
        for key in ("uniform_map_ids", "mixed_map_ids"):
            output["totals"][kind][key] = sorted({digest for row in values for digest in row[key]})

    old = read(prior.PLAN)
    previous = read(prior.RESULTS)
    verified = old_matches(old, read(FINAL_RESULTS), old["uniform"])
    for draw in plan["draws"]:
        exact = next(r for r in cases["serialized"][draw]["traces"] if r["seed"] == old["allocation"]["seed"])
        saved = previous["draws"][draw]["allocation"]
        if any(exact[k] != saved[k] for k in ("objective", "encoded_bytes", "map_sha256")):
            raise ValueError(f"Experiment 2's fixed-seed outcome differs on {draw}")
        candidate = next(r for r in cases["resident_derived"][draw]["traces"] if r["seed"] == plan["deployment"]["seed"])
        historical = verified[draw]
        if any(candidate[k] != historical["first_slot"][k] for k in ("allocation", "objective", "encoded_bytes")):
            raise ValueError(f"Original first-slot DE policy does not reproduce on {draw}")
        detail = {"candidate": {k: candidate[k] for k in ("map_sha256", "encoded_bytes", "counts", "effective_bits")},
                  "historical_fallback_slot": historical["selected_slot"],
                  "historical_selected_bytes": historical["selected"]["encoded_bytes"],
                  "historical_selected_mean_peak_bytes": historical["budget_only_peak_bytes"]["mean"],
                  "historical_comparison": None}
        if len(candidate["counts"]) == 1:
            detail["status"] = "uniform return"
        else:
            matched = historical["matched"]
            if matched is None or historical["selected_slot"] != 1:
                raise ValueError(f"Mixed draw {draw} requires a fresh, protocol-matched deployment")
            detail.update(status="matched archived pair", historical_comparison=matched)
        output["deployment"][draw] = detail
    output["q5_quality"] = previous["q5_quality"]
    output["new_deployments"] = 0
    output["new_quality_evaluations"] = 0
    return output


def format_count(counts):
    return "/".join(str(counts.get(fmt, 0)) for fmt in prior.FORMATS)


def render(plan, result):
    caps, cases, totals = plan["caps"], result["cases"], result["totals"]
    lines = ["# Experiment 2 supplementary Q5_K audit", "",
             "The serialized-cap experiment used one fixed first-slot DE seed per draw and capped encoded bytes at "
             "the verified uniform Q5_K file size. This held the byte budget constant across draws and avoided "
             "choosing a seed after seeing outcomes. The instructor's measured gate uses a 1,600,000,000-byte "
             "resident working-set ceiling on every visit and at most 5,000,000 bytes between the two arm means. "
             "The original accounting mechanism subtracts 190,827,488 bytes from the resident cap, giving "
             f"{caps['resident_derived']:,} encoded bytes, {caps['resident_derived']-caps['serialized']:,} bytes "
             "above the serialized control. Serialized-file size is an allocation bound. The measured gate uses actual peaks.",
             "", "## Exact TRAIN-surrogate optima", "",
             "The primary integer cost sums the rounded per-block TRAIN KL penalties in millionths. The implemented "
             "combined objective is 3,137 times the primary cost plus the ordered rank penalty. A no-good constraint "
             "certified the best distinct map. Excluding all four uniform maps certified the best mixed alternative. "
             "All MILP solves were independent diagnostics with matching objectives and dual bounds at zero solver gap. "
             "Format counts are Q4_K/Q5_K/Q6_K/Q8_0.", ""]
    exact_rows = []
    for kind, draws in cases.items():
        for draw, row in draws.items():
            optimum, mixed, q5 = (row["milp"][k] for k in ("optimum", "best_mixed", "uniform_q5"))
            exact_rows.append((kind, draw, format_count(optimum["counts"]), optimum["primary_micro_kl"], optimum["tie_term"],
                               q5["primary_micro_kl"], mixed["primary_micro_kl"], mixed["tie_term"],
                               mixed["primary_micro_kl"]-optimum["primary_micro_kl"],
                               "yes" if row["primary_unique"] else "no", "yes" if row["tie_break_decisive"] else "no"))
    lines += table(("Bound", "Draw", "MILP optimum counts", "Primary", "Tie term", "Q5_K primary", "Best mixed primary",
                    "Best mixed tie", "Mixed gap", "Unique primary optimum", "Tie-break decisive"), exact_rows)
    exact = cases["serialized"].values()
    relaxed = cases["resident_derived"].values()
    exact_uniform = sum(r["primary_unique"] and r["q5_primary_optimal"] for r in exact)
    relaxed_uniform = sum(r["primary_unique"] and r["q5_primary_optimal"] for r in relaxed)
    lines += ["", f"Uniform Q5_K is the unique primary optimum on {exact_uniform}/7 draws at the serialized cap "
              f"and {relaxed_uniform}/7 at the resident-derived cap. The extra encoded constraint changes two "
              "optima. The rank penalty changes none of the winning maps. The fixed first-slot DE seed reproduced "
              "the seven original serialized-cap returns."]
    lines += ["", "Near-optimality is reported as the certified gap in these objective units without a post-hoc "
              "cutoff. The raw diagnostic receipts include unrounded additive KL, encoded size, and effective bits. "
              "These are cached TRAIN-surrogate quantities. The measured comparison uses the frozen Option A panel.",
              "", "## Stochastic reproducibility", ""]
    de_rows = []
    for kind, draws in cases.items():
        for draw, row in draws.items():
            de = row["de"]
            de_rows.append((kind, draw, de["uniform_returns"], de["mixed_returns"],
                            f"{len(de['uniform_map_ids'])}/{len(de['mixed_map_ids'])}", de["exact_hits"],
                            f"{de['combined_gap_min']}–{de['combined_gap_max']}", f"{de['combined_gap_mean']:.1f}",
                            f"{de['hit_generation_median']:g} ({'–'.join(map(str, de['hit_generation_range']))})"
                            if de["hit_generation_range"] else "n/r",
                            "–".join(f"{x:,}" for x in de["encoded_range"]),
                            "–".join(f"{x:.6f}" for x in de["bits_range"]), f"{de['optimizer_seconds']:.3f}"))
    lines += table(("Bound", "Draw", "Uniform /30", "Mixed /30", "Unique uniform/mixed", "Exact /30", "Combined gap range",
                    "Mean gap", "First-hit generation median (range)", "Encoded byte range", "Effective bits range",
                    "Optimizer s"), de_rows)
    lines += ["", *table(("Bound", "Runs", "Uniform returns", "Mixed returns", "Distinct uniform/mixed", "Exact hits",
                           "Fitness calls", "DE s", "MILP s"),
                          [(k, v["runs"], v["uniform_returns"], v["mixed_returns"],
                            f"{len(v['uniform_map_ids'])}/{len(v['mixed_map_ids'])}", v["exact_hits"],
                            f"{v['fitness_calls']:,}", f"{v['optimizer_seconds']:.3f}", f"{v['milp_seconds']:.3f}")
                           for k, v in totals.items()]), "",
              "The same 30 optimizer seed IDs are nested within each of seven calibration draws. They describe "
              "search reproducibility on these profiles. First-hit generation refers to the certified combined "
              "optimum and includes the initialization at generation zero.", "", "## Measured comparison eligibility", ""]
    coverage = []
    for draw, detail in result["deployment"].items():
        candidate, match = detail["candidate"], detail["historical_comparison"]
        coverage.append((draw, format_count(candidate["counts"]), f"{candidate['encoded_bytes']:,}",
                         detail["historical_fallback_slot"], f"{detail['historical_selected_mean_peak_bytes']/1e6:.3f}",
                         f"{abs(match['mixed_minus_q5_bytes'])/1e6:.6f}" if match else "n/r", detail["status"]))
    lines += table(("Draw", "First-slot counts", "First-slot encoded bytes", "Old mixed slot", "Old mixed peak MB",
                    "Interleaved absolute RAM difference MB", "Eligibility"), coverage)
    lines += ["", "The original deployment policy takes the fixed first-slot DE proposal on every draw. The old mixed-"
              "only comparison skipped uniform maps and moved to the lower second-slot bound. Uniform returns count "
              "as valid outcomes here. Lower-budget historical mixed packs reached about 1,568 MB, around 29–30 MB "
              "below the separately measured Q5_K footprint. The two archived interleaved pairs already measure the "
              "genuine first-slot mixed candidates. Their identical artifact and panel receipts suffice for this "
              "conditional comparison. New deployments and new inference both total zero.", ""]
    conditional = []
    for draw, detail in result["deployment"].items():
        if match := detail["historical_comparison"]:
            delta = [match["quality"][task]["value"]-result["q5_quality"][task]["value"] for task in prior.TASKS]
            speeds = [match["arms"]["mixed"]["timing"][f"{phase}_decode_tokens_per_second"]["mean"]
                      - match["arms"]["q5_k"]["timing"][f"{phase}_decode_tokens_per_second"]["mean"]
                      for phase in ("short", "long")]
            peaks = [match["arms"][arm]["timing"]["peak_working_set_bytes"]["mean"]/1e6 for arm in ("mixed", "q5_k")]
            conditional.append((draw, *(f"{x:.3f}" for x in peaks), *(f"{x:+.4f}" for x in delta[:2]), *(f"{100*x:+.4f}" for x in delta[2:]),
                                *(f"{x:+.3f}" for x in speeds)))
    lines += table(("Archived draw", "Mixed peak MB", "Q5_K peak MB", "WikiText-2 ΔPPL", "C4 ΔPPL", "PIQA Δpp", "HellaSwag Δpp", "ARC-Easy Δpp",
                    "Short decode Δtok/s", "Long decode Δtok/s"), conditional)
    lines += ["", "Differences are mixed minus Q5_K. The two pairs are descriptive. The smallest exact two-sided "
              "signed-rank p-value with two nonzero paired differences is 0.5. The five same-artifact returns "
              "are structural quality ties and contribute no additional matched mixed deployment contrasts.", "",
              "The 20 mixed DE returns at the serialized cap were suboptimal. Extra stochastic exploration therefore "
              "finds alternative assignments, while the certified objective explains why the fixed-seed experiment "
              "selected uniform Q5_K. Under the resident-derived cap all 210 DE runs reached the exact combined optimum. "
              "The two archived mixed pairs support a trade-off discussion and leave population-level comparative "
              "quality or speed effects unresolved. This completes the Q5_K investigation under the frozen selection policy.", "",
              f"[Frozen plan](../manifests/{PLAN.name}) · [Results and trace hashes](../manifests/{RESULTS.name}) · "
              f"[Verification record](../manifests/{VERIFICATION.name}) · [Original Experiment 2](cpu-de-q5-matched-v1.md)", ""]
    return "\n".join(lines)


def publish(plan, cases, *, verify=False):
    start = perf_counter()
    result = build(plan, cases)
    doc = render(plan, result)
    if verify:
        if read(RESULTS) != result or EVIDENCE.read_text(encoding="utf-8") != doc:
            raise ValueError("Saved diagnostic summaries differ from independently verified evidence")
        write_json(VERIFICATION, {"verified_at": now(), "plan_sha256": sha256(PLAN), "results_sha256": sha256(RESULTS),
                                  "evidence_sha256": sha256(EVIDENCE), "certified_milps_recomputed": 3*sum(map(len, cases.values())),
                                  "traces_checked": sum(t["runs"] for t in result["totals"].values()),
                                  "raw_trace_sha256": {r["trace_path"]: r["trace_sha256"] for c in result["cases"].values()
                                                       for r in c.values()},
                                  "summary_replay_seconds": perf_counter()-start,
                                  "inference_calls": 0})
    else:
        write_json(RESULTS, result)
        atomic_text(EVIDENCE, doc)
    print(f"Verified {sum(t['runs'] for t in result['totals'].values())} cached DE traces and the historical matched receipts.")
