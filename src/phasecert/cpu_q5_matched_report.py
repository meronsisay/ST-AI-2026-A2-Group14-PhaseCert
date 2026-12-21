"""Verify the Q5_K allocation feasibility pass and replay the two historical matches."""

from collections import Counter
from pathlib import Path
from statistics import fmean
from time import perf_counter

from . import ram_pilot as pilot
from .config import ROOT
from .cpu_budget_protocol import file_caps
from .cpu_corrective import compact
from .cpu_corrective_report import metric_values, native_visit
from .cpu_de_study import problem_for
from .cpu_extension import JOURNAL as OLD_JOURNAL, PROTOCOL as OLD_PLAN, RAW as OLD_RAW
from .cpu_final_extension import RESULTS as FINAL_RESULTS, machine
from .cpu_final_extension_report import mean_sd, nfmt
from .cpu_q5_matched import (DEPLOYMENT, EVIDENCE, FORMATS, GPTQ_RESULTS, JOURNAL, PLAN, PREVIOUS_Q5,
                             RESULTS, SEEDS, TASKS, draw_name, manifest, relative)
from .discrete_de import optimize
from .m2_protocol import fingerprint, read
from .m2_summary import atomic_text, table
from .manifest import now, sha256, write_json
from .pack import verify


def check_uniform(plan, signed):
    q5 = plan["uniform"]
    path = Path(q5["path"])
    original = ROOT/signed["config"]["model"]["path"]
    if sha256(original) != signed["inputs"]["model_sha256"] or sha256(path) != q5["sha256"]:
        raise ValueError("Q5_K or pinned FP16 GGUF hash differs")
    inventory = verify(path, original, q5["unit_map"], signed["config"])
    bits = 8*sum(inventory["unit_bytes"].values())/signed["eligible_weight_elements"]
    if inventory["total_file_bytes"] != q5["total_file_bytes"] or bits != 5.5:
        raise ValueError("Q5_K readback differs from the serialized anchor")
    return {**inventory, "sha256": q5["sha256"], "map_sha256": q5["map_sha256"], "effective_bits": bits}


def old_matches(plan, final, q5):
    old = read(PREVIOUS_Q5)
    protocol = read(OLD_PLAN)
    journal = read(OLD_JOURNAL)
    historical = {}
    for seed in SEEDS:
        source = read(manifest(draw_name(seed)))
        proposals = source["proposals"][seed]["hard_verified"]
        first = proposals[0]
        selected = next((row for row in proposals if len(set(row["allocation"].values())) > 1), None)
        pack = source["competitive"][seed]["hard_verified"]["pack"]
        if selected is None or selected["allocation"] != pack["unit_map"]:
            raise ValueError(f"Historical encoded selection differs for {seed}")
        competitive = old["ablation"][seed]["hard_verified"]
        if competitive["sha256"] != pack["sha256"]:
            raise ValueError(f"Historical budget-only deployment differs for {seed}")
        row = {"source": relative(manifest(draw_name(seed))), "first_slot": first,
               "selected_slot": proposals.index(selected)+1, "selected": selected,
               "sha256": pack["sha256"], "matched": None,
               "budget_only_peak_bytes": competitive["timing"]["peak_working_set_bytes"]}
        if seed in old["matched_q5"]:
            arms = {}
            for method, artifact in (("mixed", pack), ("q5_k", q5)):
                saved = old["matched_q5"][seed]["arms"][method]
                if saved["sha256"] != artifact["sha256"]:
                    raise ValueError("Historical paired deployment hash differs")
                visits = []
                for position, label in enumerate(protocol["q5_orders"][seed], 1):
                    if label != method:
                        continue
                    name = f"q5-{seed}-{position}-{method}"
                    record = journal["visits"][name]
                    scoped = {**artifact, "path": record["gguf_path"]}
                    visit = native_visit(journal, name, scoped, archive=OLD_JOURNAL, raw_root=OLD_RAW)
                    if visit != next(v for v in saved["visits"] if v["name"] == name):
                        raise ValueError("Historical Q5_K visit does not replay")
                    visit["launch"] = journal["launch_conditions"].get(name, [])
                    visits.append(visit)
                arms[method] = {"visits": visits, "timing": metric_values(visits), "sha256": saved["sha256"],
                                "file_bytes": saved["file_bytes"], "bits": saved["effective_bits"]}
            mix = final["expanded_ablation"][seed]["hard_verified"]
            if mix["sha256"] != pack["sha256"]:
                raise ValueError("Historical expanded quality belongs to another artifact")
            delta = (fmean(v["peak_working_set_bytes"] for v in arms["mixed"]["visits"])
                     - fmean(v["peak_working_set_bytes"] for v in arms["q5_k"]["visits"]))
            qualifies = (all(v["peak_working_set_bytes"] <= plan["working_set_cap_bytes"]
                             for a in arms.values() for v in a["visits"]) and abs(delta) <= plan["tolerance_bytes"])
            if not qualifies or delta != old["matched_q5"][seed]["mean_peak_difference_bytes"]:
                raise ValueError("Historical match no longer satisfies the measured gates")
            row["matched"] = {"arms": arms, "mixed_minus_q5_bytes": delta, "quality": mix["quality"],
                              "quality_receipts": mix["added_receipts"], "order": protocol["q5_orders"][seed]}
        historical[seed] = row
    return historical


def validate_allocations(plan, state, signed):
    if list(state["draws"]) != list(SEEDS):
        raise ValueError("The execution journal lacks all scheduled draws")
    fixed = plan["uniform"]
    outcomes = {}
    for seed, recorded in state["draws"].items():
        loss = read(manifest(draw_name(seed)))["draw_losses"]
        rules = plan["allocation"]
        replay = optimize(problem_for(signed, loss, plan["encoded_cap_bytes"]), rules["seed"],
                          population=rules["population"], generations=rules["generations"])
        row = recorded["allocation"]
        if replay is None or row is None:
            if replay is not None or row is not None:
                raise ValueError(f"Missing or spurious cached allocation for {seed}")
            outcomes[seed] = "no encoded allocation"
            continue
        if compact(replay) != {key: row[key] for key in compact(replay)}:
            raise ValueError(f"Frozen DE allocation does not replay for {seed}")
        assignment = row["allocation"]
        counts = Counter(assignment.values())
        if row["counts"] != {fmt: counts[fmt] for fmt in FORMATS} or row["map_sha256"] != fingerprint(assignment):
            raise ValueError(f"Cached allocation identity differs for {seed}")
        outcomes[seed] = ("uniform Q5_K return" if assignment == fixed["unit_map"] else
                          "other uniform return" if len(counts) == 1 else "mixed allocation")
    return outcomes


def build(plan, state):
    signed = read(pilot.SIGNOFF)
    q5 = plan["uniform"]
    inventory = check_uniform(plan, signed)
    final = read(FINAL_RESULTS)
    historical = old_matches(plan, final, q5)
    scores = next(r for r in final["expanded_native"] if r["method"] == "q5_k")
    if scores["sha256"] != q5["sha256"]:
        raise ValueError("Expanded Q5_K score belongs to another model")
    quality = {task: scores["tasks"][task]["expanded"] for task in TASKS}
    for i, task in enumerate(TASKS):
        key, count = ("tokens", 8160) if i < 2 else ("items", 256)
        if quality[task][key] != count:
            raise ValueError(f"Expanded Q5_K denominator differs for {task}")
    references = read(manifest("cpu-de-budget-v1-results"))["historical_fixed"]["q5_k"][str(pilot.CAP)]
    if references["sha256"] != q5["sha256"] or not all(v["peak_working_set_bytes"] <= pilot.CAP for v in references["visits"]):
        raise ValueError("Uniform Q5_K reference visits differ from the pinned artifact or cap")
    outcomes = validate_allocations(plan, state, signed)
    if "mixed allocation" in outcomes.values():
        raise ValueError("The frozen allocation replay now contains a mixed output and requires a matched deployment run")
    vendor = read(GPTQ_RESULTS)
    if (vendor["outstanding_stages"] or vendor["rows"]["gptq_cpu"]["compatible_visits"] != 3
            or set(vendor["vendor"]["expanded"]) != set(TASKS)):
        raise ValueError("GPTQ completion evidence is incomplete")
    # An encoded example establishes that the byte bound itself does not mandate the uniform map.
    eligible = signed["encoded_block_bytes"]
    example = {**q5["unit_map"], "blk.0": "q4_k", "blk.1": "q4_k", "blk.2": "q4_k", "blk.3": "q8_0"}
    footprint = signed["fixed_tensor_bytes"] + signed["gguf_non_tensor_bytes"] + sum(
        eligible[unit][fmt] for unit, fmt in example.items())
    if footprint != plan["encoded_cap_bytes"]:
        raise ValueError("The equal-serialized-size mixed-map illustration differs from the byte budget")
    return {"protocol_sha256": sha256(PLAN), "q5_readback": inventory, "q5_reference": references,
            "q5_quality": quality, "q5_quality_source": scores, "outcomes": outcomes, "draws": state["draws"],
            "historical": historical, "historical_file_caps": file_caps(pilot.CAP, 3),
            "encoded_example_only": {"map": example, "bytes": footprint}, "matched_draws": [],
            "runtimes": {"optimizer_seconds": sum(x["optimizer_seconds"] for x in state["draws"].values()),
                         "execution": state["feasibility"], "new_pack_seconds": 0,
                         "new_timing_seconds": 0, "new_quality_seconds": 0},
            "quality_endpoints": {k: {"pairs": 0} for k in TASKS},
            "deployment_endpoints": {k: {"pairs": 0} for k in DEPLOYMENT},
            "new_packs": 0, "new_visits": 0, "new_score_panels": 0,
            "gptq": {"visits": 3, "tasks": list(TASKS), "manifest": relative(GPTQ_RESULTS)}}


def fmt_quality(q):
    return [nfmt(q[task]["value"]*(1 if task in TASKS[:2] else 100)) for task in TASKS]


def render(plan, result):
    outcomes = result["outcomes"]
    uniform = result["q5_reference"]
    quality = result["q5_quality"]
    q5_bytes = plan["uniform"]["total_file_bytes"]
    sims = result["historical"]
    lines = ["# Supplementary PhaseCert-DE versus uniform Q5_K feasibility", "",
             "One cached-profile PhaseCert-DE run per draw used the original first-slot optimizer seed, population, "
             "generations, and four formats. The new encoded budget is the smaller of the serialized Q5_K file and "
             "the prior resident-to-encoded upper bound. The rule and endpoint families were frozen before replay. "
             "Measured eligibility requires two fresh visits per method under 1,600 MB and mean peak separation "
             "at most 5 MB. The deployment schedule is interleaved and balanced in the frozen plan.", "",
             "All seven allocations returned the identical uniform Q5_K map. The one pinned file passed readback "
             "and both archived reference visits passed the cap. The allocation result adds seven structural quality "
             "ties with the fixed control. Running identical artifacts against themselves would leave the mixed-"
             "precision comparison untested. No new GGUFs, visits, or quality evaluations were necessary.", "",
             "## A. Per-draw allocation and memory matching", ""]
    lines += table(("Seed", "Q4_K / Q5_K / Q6_K / Q8_0 blocks", "Effective bits", "DE packed bytes", "Q5_K packed bytes",
                    "Mixed peak MB", "Q5_K peak MB", "Absolute paired peak difference MB", "Status"),
                   [(seed, " / ".join(str(draw["allocation"]["counts"][k]) for k in FORMATS), "5.500", f"{q5_bytes:,}",
                     f"{q5_bytes:,}", "n/r", mean_sd(uniform["metrics"]["peak_working_set_bytes"], 1e-6)+" (reference)",
                     "n/r", outcomes[seed]) for seed, draw in result["draws"].items()])
    lines += ["", "## B. Expanded quality", ""]
    lines += table(("Method or seed", "WikiText-2 PPL", "C4 PPL", "PIQA %", "HellaSwag %", "ARC-Easy %"),
                   [("Uniform Q5_K and all seven identical returns", *fmt_quality(quality)),
                    *((f"Historical matched mixed {s}", *fmt_quality(r["matched"]["quality"]))
                      for s, r in sims.items() if r["matched"])])
    lines += ["", "The fixed Q5_K result is one artifact scored on 32 windows per perplexity dataset and 256 "
              "items per accuracy task. The historical mixed rows reuse the same expanded panel. The added ARC-Easy "
              "receipts use five slots for the frozen five-choice item.", "", "## C. Deployment", ""]
    labels = ("Method or seed", "Peak MB", "Headroom MB", "Commit MB", "Short TTFT ms", "Short TPOT ms", "Short tok/s",
              "Long TTFT ms", "Long TPOT ms", "Long tok/s")
    lines += table(labels, [("Uniform Q5_K archived reference", *(mean_sd(uniform["metrics"][k], 1e-6 if k.endswith("bytes") else 1)
                                                                for k in DEPLOYMENT)),
                             *((f"Historical {s} {method}", *(mean_sd(arm["timing"][k], 1e-6 if k.endswith("bytes") else 1)
                                                               for k in DEPLOYMENT))
                               for s, entry in sims.items() if entry["matched"]
                               for method, arm in entry["matched"]["arms"].items())])
    lines += ["", "Resident memory is the Windows lifetime peak working set in decimal MB. Commit is separate. "
              "The CPU workload uses eight threads with 128- and 1,024-token inputs and 64 generated tokens. "
              "Each line reports the mean and sample SD across two technical visits.", "",
              "## D. Paired statistics", ""]
    lines += table(("Endpoint", "Eligible pairs", "Mean difference", "Median difference", "95% CI", "Win/Tie/Loss", "Exact p", "Holm p"),
                   [(k, 0, "n/r", "n/r", "n/r", "n/r", "n/r", "n/r") for k in (*TASKS, *DEPLOYMENT)])
    lines += ["", "No mixed draw qualified under the new encoded rule. The seven equal-hash quality returns yield "
              "0 wins, 7 structural ties, and 0 losses for each task. They supply zero nonzero rank differences. "
              "The two historical matched draws are descriptive. With two nonzero differences, the smallest possible "
              "two-sided exact signed-rank p-value is 0.5 before adjustment.", "", "## E. Coverage and historical matching", ""]
    lines += table(("Seed", "New outcome", "Old first-slot formats", "Old selected slot", "Old mixed bytes", "Old budget-only peak MB",
                    "Old absolute difference MB", "Old interleaved status"),
                   [(seed, outcomes[seed], ", ".join(sorted(set(r["first_slot"]["allocation"].values()))),
                     r["selected_slot"], f"{r['selected']['encoded_bytes']:,}", mean_sd(r["budget_only_peak_bytes"], 1e-6),
                     nfmt(abs(r["matched"]["mixed_minus_q5_bytes"])/1e6) if r["matched"] else "n/r",
                     "matched" if r["matched"] else "no historical Q5_K interleaving") for seed, r in sims.items()])
    lines += ["", "The prior first-slot cap was 1,409,172,512 bytes. The five uniform first-slot returns were skipped "
              "by that experiment's mixed-only eligibility rule, so their second-slot maps used 1,373,963,296 bytes. "
              "The two historical first-slot mixed packs are 365,568 and 731,136 bytes above the new serialized bound. "
              "The second-slot common-budget peaks are about 29–30 MB below the separately measured Q5_K reference. "
              "Only the two historical first-slot mixed packs have interleaved Q5_K comparisons. "
              "The accounting example with three Q4_K blocks, 24 Q5_K blocks and one Q8_0 block has the same "
              f"predicted {result['encoded_example_only']['bytes']:,} bytes as uniform Q5_K. Its measured RAM is unavailable.", "",
              "There were seven uniform returns, zero missing DE outputs, and zero new candidate measurements. "
              "The resident gate, OOM, and fallback therefore had no new mixed candidates to classify. The two "
              "historical matches offer mixed task outcomes and no consistent throughput advantage. Two matched "
              "draws cannot establish a general benefit from allocation or separate allocation effects from effective precision.", "",
              "## Costs and provenance", "",
              f"Seven optimizer calls took {result['runtimes']['optimizer_seconds']:.3f} seconds in total. "
              f"Artifact and evidence revalidation took {result['runtimes']['execution']['validation_wall_seconds']:.1f} seconds. "
              "One existing GGUF and one deterministic score panel serve the fixed reference and all seven returns. "
              "Verified archived controls are reused without treating the shared receipts as new observations. "
              "The archived per-visit records retain cap decisions, launch conditions, and raw command paths.", "",
              f"[Frozen protocol](../manifests/{PLAN.name}) · [Execution journal](../manifests/{JOURNAL.name}) · "
              f"[Results and raw receipt indexes](../manifests/{RESULTS.name}) · [Experiment 1](cpu-gptq-completion-v1.md)", ""]
    return "\n".join(lines)


def dispatch(mode, plan, state):
    started = perf_counter()
    if mode in ("run", "report") and "feasibility" not in state:
        state["feasibility"] = {"at": now(), "machine": machine(), "new_model_work_required": False,
                                "reason": "All predeclared allocations returned the pinned reference's format map"}
        if any(r["allocation"] is None or r["allocation"]["allocation"] != plan["uniform"]["unit_map"]
               for r in state["draws"].values()):
            raise ValueError("Expected the verified uniform returns from the frozen feasibility pass")
    result = build(plan, state)
    if mode != "verify" and "verified_at" not in state["feasibility"]:
        state["feasibility"].update(verified_at=now(), validation_wall_seconds=perf_counter()-started)
        write_json(JOURNAL, state)
    text = render(plan, result)
    if mode == "verify":
        if read(RESULTS) != result or EVIDENCE.read_text(encoding="utf-8") != text:
            raise ValueError("Q5_K comparison report differs from the verified evidence")
    else:
        write_json(RESULTS, result)
        atomic_text(EVIDENCE, text)
    print(f"Verified {len(state['draws'])} Q5_K allocation results and two historical matched deployment series.")
