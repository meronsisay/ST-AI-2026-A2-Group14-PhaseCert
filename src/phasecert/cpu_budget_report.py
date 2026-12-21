"""Replay resident-budget measurements and publish supplementary evidence."""

from collections import Counter
from datetime import datetime
from statistics import fmean
from types import SimpleNamespace

from scipy.stats import binomtest

from . import ram_pilot as pilot
from .config import ROOT
from .cpu_budget_protocol import CAPS, FORMATS, METHODS, OVERHEAD, accepted, activation_map, classify, eligibility, verify_visit
from .cpu_budget_study import (CAPS_TO_RUN, NAME, NEW_VALIDATION, NIGHT1, NIGHT1_RAW, NIGHT1_RESULTS,
                               OLD_VALIDATION, PLAN, RAW, RESULTS, SESSION, cap_path, cap_raw)
from .cpu_corrective import chosen_soft
from .cpu_corrective_report import effect, metric_values, native_visit
from .cpu_de_final import holm, paired, summary
from .cpu_extension import preflight
from .cpu_extension_report import archived_native
from .cpu_extension_validation import native_panel, panel_metrics, relative
from .cpu_prospective import draw_name
from .cpu_prospective_plan import manifest
from .cpu_study_validation import SPEC
from .m2_protocol import fingerprint, read
from .m2_summary import atomic_text, table
from .manifest import sha256, write_json
from .runtime import Runtime

EVIDENCE = ROOT/"runs/evidence"/f"{NAME}.md"
FIGURES = ROOT/"runs/evidence"
TASKS = ("wikitext2", "c4", "piqa", "hellaswag", "arc_easy")
SPEED = ("short_decode_tokens_per_second", "long_decode_tokens_per_second")
TIMING = ("short_ttft_ms", "short_tpot_ms", "long_ttft_ms", "long_tpot_ms")
LABELS = {"hard_verified": "Hard PhaseCert-DE", "penalty_only": "Penalty DE",
          "activation_adjusted": "Count-adjusted activation", "activation_original": "Original activation",
          "q4_k": "Uniform Q4_K", "q5_k": "Uniform Q5_K", "q8_0": "Uniform Q8_0",
          "fp16": "FP16", "gptq_cpu": "Optimized GPTQ"}


def reader(path, raw):
    data = read(path)
    return Runtime(data["config"], SimpleNamespace(data=data, raw=raw))


def replay_quality(receipt, pack, panel, tokens):
    source = receipt["source"]
    original = read(SPEC)
    if source.endswith("-scores.json"):
        record = panel[pack["sha256"]]
        if record["score"] != source:
            raise ValueError("Reused validation artifact does not match its historical receipt")
        scores = archived_native(record, original, tokens, read(NEW_VALIDATION))
        checked = {"source": source, "values": panel_metrics(
            {k: [{"measurement": row} for row in rows] for k, rows in scores.items()})}
    else:
        paths = {relative(NIGHT1): NIGHT1_RAW, **{relative(cap_path(c)): cap_raw(c) for c in CAPS_TO_RUN}}
        runtime = reader(ROOT/source, paths[source])
        pieces = native_panel(runtime, pack, original, tokens, verify_only=True)
        checked = {"source": source, "pieces": pieces, "values": panel_metrics(pieces)}
    if checked != receipt or any(value is None for value in checked["values"].values()):
        raise ValueError("Cached original-panel quality does not replay from raw commands")
    return {task: value["value"] for task, value in checked["values"].items()}


def observation(cap, pack, visits, quality, *, source, expected=2):
    metrics = metric_values(visits)
    outcomes = Counter(v["status"] for v in visits)
    return {"sha256": pack.get("sha256"), "map_sha256": pack.get("map_sha256"),
            "precision_map": pack.get("unit_map"), "source": source,
            "file_bytes": pack.get("total_file_bytes"), "effective_bits": pack.get("effective_bits"),
            "block_counts": {fmt: (list(pack["unit_map"].values()).count(fmt) if pack.get("unit_map") else None)
                             for fmt in FORMATS},
            "visits": visits, "outcomes": dict(outcomes), "metrics": metrics, "quality": quality,
            "status": ("no eligible output" if not pack else "complete" if len(visits) == expected else "incomplete"),
            "completed_both": len(visits) == expected and sum(outcomes[s] for s in pilot.DONE) == expected,
            "eligible": accepted(visits, cap, expected), "violation": bool(outcomes["completed over cap"]),
            "oom": bool(outcomes["confirmed OOM"])}


def artifact_identity(pack):
    return {key: value for key, value in pack.items() if key != "cache_hit"}


def check_pack(cap, pack, allocation, size):
    raw = cap_raw(cap)
    if (pack["unit_map"] != allocation or pack["total_file_bytes"] != size
            or pack["map_sha256"] != fingerprint(allocation) or pack["mismatches"]):
        raise ValueError("Artifact inventory disagrees with the proposed formats or byte budget")
    cache = raw/"gguf-cache"/f"{pack['cache_key']}.json"
    if cache.is_file() and artifact_identity(read(cache)["pack"]) != artifact_identity(pack):
        raise ValueError("Serialized pack differs from its verified reconstruction receipt")


def replay_screen(cap, case, measurements, protocol):
    group = case["proposals"]
    candidates = group["hard_verified"]
    bounds = protocol["scheduled"][str(cap)]["file_caps"]
    if (group["cap_bytes"] != cap or group["hard_file_caps"] != bounds
            or any(r["encoded_bytes"] > b for r, b in zip(candidates, bounds, strict=True))):
        raise ValueError("Hard schedule differs from the frozen encoded bounds")
    seen = set()
    encoded_only = next((r for r in candidates if eligibility(r, set()) == "mixed candidate"), None)
    proposed = None
    recovered = []
    for row, saved in zip(candidates, case["screening"]):
        slot = len(recovered)+1
        key = fingerprint(row["allocation"])
        kind = eligibility(row, seen)
        label = saved.get("visit")
        if kind == "mixed candidate":
            pack = case["artifacts"][label]["pack"]
            check_pack(cap, pack, row["allocation"], row["encoded_bytes"])
            r = measurements[label]
            chosen = accepted([r], cap, 1)
            proof = {"slot": slot, "map_sha256": key, "visit": label, "outcome": r["status"], "accepted": chosen}
            seen.add(key)
            recovered.append({**proof, "measurement": r, "artifact": pack})
            if chosen:
                proposed = row
        else:
            proof = {"slot": slot, "map_sha256": key, "outcome": kind}
            recovered.append(proof)
        if saved != proof:
            raise ValueError("Memorized screen differs from the ordered raw cap checks")
        if proposed:
            break
    if (len(recovered) != len(case["screening"])
            or ("hard_verified" in case["final"] and case["final"]["hard_verified"] != proposed)
            or ("penalty_only" in case["final"] and case["final"]["penalty_only"] != chosen_soft(group["penalty_only"]))):
        raise ValueError("Selected output disagrees with the verified proposal and fallback sequence")
    measured = [r for r in recovered if "visit" in r]
    if case["status"] == "complete" and not proposed and len(recovered) != len(candidates):
        raise ValueError("Completed hard search did not exhaust its fallback allowance")
    return {"initial": candidates[0], "initial_eligibility": eligibility(candidates[0], set()),
            "encoded_only": encoded_only, "hard_selected": proposed, "screening": recovered,
            "selection_changed": proposed != encoded_only if case["status"] == "complete" else None,
            "rejections": sum(not r["accepted"] and r["outcome"] == "completed over cap" for r in measured),
            "failed_screens": sum(r["outcome"] in ("another failure", "confirmed OOM") for r in measured),
            "uniform_skips": sum(r["outcome"] == "uniform proposal skipped" for r in recovered),
            "fallback_screens": sum(r["slot"] > 1 for r in measured),
            "screening_seconds": sum(r["measurement"].get("seconds", 0) for r in measured)}


def replay_draw(cap, seed, case, data, protocol, panel, tokens, eligible_elements):
    raw = cap_raw(cap)
    protocol_sha = sha256(PLAN)
    measurements = {label: verify_visit(data, raw, label, r["pack"], cap, protocol_sha)
                    for label, r in case["artifacts"].items() if label in data["visits"]}
    screen = replay_screen(cap, case, measurements, protocol)
    order = protocol["scheduled"][str(cap)]["order"][seed]
    hard = case["final"].get("hard_verified")
    if case["final"].get("activation_adjusted"):
        draw = read(manifest(draw_name(seed)))
        extra = case.get("extra_activation", {}).get("scores", {})
        scores = {b: {**v, **extra.get(b, {})} for b, v in draw["activation_scores"].items()}
        if case["final"]["activation_adjusted"]["allocation"] != activation_map(scores, hard["allocation"]):
            raise ValueError("Count-adjusted activation assignment differs from the frozen ranking")
    rows = {}
    for method in METHODS:
        candidate = case["final"].get(method)
        visits = case["visits"][method]
        correct_labels = [f"d-{seed}-{i}" for i, m in enumerate(order, 1) if m == method and candidate]
        if (visits != correct_labels[:len(visits)]
                or case["status"] == "complete" and visits != correct_labels):
            raise ValueError("Independent visit order or number differs from the frozen schedule")
        pack = {}
        for label in visits:
            current = case["artifacts"][label]["pack"]
            check_pack(cap, current, candidate["allocation"], candidate["encoded_bytes"])
            if pack and artifact_identity(pack) != artifact_identity(current):
                raise ValueError("Independent visits used different pack identities")
            pack = current
        quality = replay_quality(case["quality"][method], pack, panel, tokens) if method in case["quality"] else None
        if pack:
            pack = {**pack, "effective_bits": 8*sum(pack["unit_bytes"].values())/eligible_elements}
        row = observation(cap, pack, [measurements[v] for v in visits], quality, source=relative(cap_path(cap)))
        if case["status"] == "complete" and not candidate:
            row["status"] = "no eligible output" if method != "activation_adjusted" else "unavailable"
        elif case["status"] != "complete" and not candidate:
            row["status"] = "pending"
        row["proposed_encoded_bytes"] = candidate["encoded_bytes"] if candidate else None
        row["proxy_bytes"] = candidate["encoded_bytes"] + OVERHEAD if candidate else None
        row["max_peak_bytes"] = max((v["peak_working_set_bytes"] for v in row["visits"]
                                     if v.get("peak_working_set_bytes") is not None), default=None)
        if method == "hard_verified":
            row["eligible"] &= bool(hard and screen["screening"][-1].get("accepted"))
        rows[method] = row
    return {"arms": rows, "validation": case["status"], "proof": screen,
            "allocation_seconds": {method: case["proposals"][f"{arm}_seconds"]
                                   for method, arm in (("hard_verified", "hard"), ("penalty_only", "penalty"))},
            "activation_recomputed_seconds": case.get("extra_activation", {}).get("seconds", 0),
            "artifact_preparation_seconds": sum(p["preparation_seconds"] for p in case["artifacts"].values())}


def as_cap(visit, cap):
    copied = {**visit, "working_set_cap_bytes": cap}
    if visit["status"] in pilot.DONE:
        copied.update(classify(visit["peak_working_set_bytes"], cap))
    return copied


def historical(catalog, plan, signed):
    night1 = read(NIGHT1_RESULTS)
    original = read(manifest("cpu-de-prospective-analysis"))["draws"]
    archive = manifest("cpu-de-corrective")
    archive_data = read(archive)
    rows = read(manifest("cpu-de-corrective-results"))["rows"]
    fixed = {}
    for row in rows:
        if row["seed"] is not None:
            continue
        method = row["method"]
        pack = catalog.get(row["visits"][0].get("gguf_sha256"), {}).get("pack")
        if pack:
            for item in row["visits"]:
                if native_visit(archive_data, item["name"], pack) != item:
                    raise ValueError("Fixed-reference visit differs from its raw receipt")
        fixed[method] = {str(cap): observation(cap, {**(pack or {}), "total_file_bytes": row["bits"]["file_bytes"],
                            "effective_bits": row["bits"]["eligible"]}, [as_cap(v, cap) for v in row["visits"]],
                            row["quality"]["metrics"], source="historical fixed reference") for cap in CAPS}
    old = {}
    tokens = read(OLD_VALIDATION)
    night1_runtime = reader(NIGHT1, NIGHT1_RAW)
    panel = read(SPEC)
    for seed in plan["draws"]:
        old[seed] = {"validation": "complete", "arms": {}}
        for method, item in night1["ablation"][seed].items():
            pack = catalog[item["sha256"]]["pack"]
            if any(v["gguf_sha256"] != pack["sha256"] for v in original[seed]["ablation"][method]["visits"]):
                raise ValueError("Historical competitive visits refer to another artifact")
            scores = native_panel(night1_runtime, pack, panel, tokens, verify_only=True)
            if scores != item["score_receipts"] or panel_metrics(scores) != item["quality"]:
                raise ValueError("Historical competitive original-panel quality changed")
            old[seed]["arms"][method] = observation(pilot.CAP, {**pack, "effective_bits": item["effective_bits"]},
                [as_cap(v, pilot.CAP) for v in original[seed]["ablation"][method]["visits"]],
                {k: v["value"] for k, v in item["quality"].items()}, source=relative(NIGHT1_RESULTS))
        draw = read(manifest(draw_name(seed)))
        group = draw["proposals"][seed]["hard_verified"]
        first = next(row for row in group if eligibility(row, set()) == "mixed candidate")
        hard = original[seed]["ablation"]["hard_verified"]
        encoded_sha = fingerprint(first["allocation"])
        visits = hard["screening"]
        old[seed]["proof"] = {"encoded_only": first, "selection_changed": encoded_sha != hard["map"],
                              "initial": group[0], "initial_eligibility": eligibility(group[0], set()),
                              "rejections": hard["screening_rejections"], "failed_screens": 0,
                              "uniform_skips": int(eligibility(group[0], set()) == "uniform proposal skipped"),
                              "fallback_screens": sum(not v["name"].endswith("-1") for v in visits),
                              "screening": [{"outcome": v["status"], "visit": v["name"],
                                             "measurement": v} for v in visits],
                              "screening_seconds": hard["seconds"]["screening"]}
    matched = {}
    for seed in plan["draws"]:
        archived = original[seed]["observations"]
        matched[seed] = {}
        for old_method, label in (("activation", "activation_original"), ("phasecert_de", "hard_verified")):
            item = archived[old_method]
            pack = item["pack"]
            packed = {**pack, "effective_bits": 8*sum(pack["unit_bytes"].values())/signed["eligible_weight_elements"]}
            matched[seed][label] = {str(cap): observation(cap, packed, [as_cap(v, cap) for v in item["visits"]],
                        item["quality"], source="historical matched-footprint experiment") for cap in CAPS}
    return old, fixed, matched


def descriptives(cases, method, scheduled):
    rows = [d["arms"][method] for d in cases.values() if method in d["arms"]]
    returned = [r for r in rows if r["sha256"]]
    quality = {k: summary([r["quality"][k] for r in returned if r["quality"]]) for k in TASKS}
    deployment = {k: summary([r["metrics"][k]["mean"] for r in returned if r["completed_both"]])
                  for k in ("peak_working_set_bytes", "peak_commit_bytes", "working_set_headroom_bytes", *SPEED, *TIMING)}
    absent = sum(r["status"] == "no eligible output" for r in rows)
    ineligible = sum(r["status"] == "complete" and not r["eligible"] for r in returned)
    return {"scheduled": scheduled, "observed": len(rows), "returned": len(returned),
            "eligible": sum(r["eligible"] for r in rows), "over_cap": sum(r["violation"] for r in rows),
            "oom": sum(r["oom"] for r in rows), "no_output": absent,
            "ineligible_returned": ineligible, "no_eligible_output": absent + ineligible,
            "unavailable": sum(r["status"] == "unavailable" for r in rows),
            "confirmed_oom_visits": sum(r["outcomes"].get("confirmed OOM", 0) for r in rows),
            "measured_visits": sum(len(r["visits"]) for r in rows),
            "formats": {fmt: summary([r["block_counts"][fmt] for r in returned]) for fmt in FORMATS},
            "file_bytes": summary([r["file_bytes"] for r in returned]), "bits": summary([r["effective_bits"] for r in returned]),
            "quality": quality, "deployment": deployment}


def contrasts(cases, method, scheduled):
    def arm_values(name, endpoint, quality):
        values = {}
        for seed, case in cases.items():
            row = case["arms"].get(name)
            if row and quality and row["quality"]:
                values[seed] = row["quality"][endpoint]
            if row and not quality and row["completed_both"]:
                values[seed] = row["metrics"][endpoint]["mean"]
        return values

    output = {}
    for name, endpoints in (("quality", TASKS), ("deployment", ("working_set_headroom_bytes", *SPEED, *TIMING))):
        family = {}
        for k in endpoints:
            a, b = (arm_values(arm, k, name == "quality") for arm in ("hard_verified", method))
            test = paired(a, b, higher=k in TASKS[2:]+SPEED+("working_set_headroom_bytes",))
            if test["pairs"] != scheduled:
                test["p_exact_two_sided"] = None
            family[k] = {**test, "effect": effect(test)}
        holm(family)
        output[name] = family
    binaries = {}
    for event in ("eligible", "oom", "violation"):
        pairs = Counter()
        for case in cases.values():
            a, b = (case["arms"].get(arm) for arm in ("hard_verified", method))
            def known(row):
                if not row:
                    return False
                if event == "eligible" and row["status"] == "no eligible output":
                    return True
                terminal = sum(row["outcomes"].get(k, 0) for k in (*pilot.DONE, "confirmed OOM"))
                if event == "oom" and row["oom"]:
                    return True
                return terminal == 2
            if known(a) and known(b):
                pairs[a[event], b[event]] += 1
        n = sum(pairs.values())
        a, b = pairs[True, False], pairs[False, True]
        binaries[event] = {"pairs": n, "hard_only": a, "control_only": b,
                           "p_exact_two_sided": binomtest(a, a+b).pvalue if a+b else 1.0 if n else None}
    holm(binaries)
    output["binary"] = binaries
    return output


def footprint_comparisons(cases, original, tolerance):
    comparisons = []
    for cap in CAPS_TO_RUN:
        for seed, case in cases[str(cap)].items():
            arms = case["arms"]
            a, b = (arms[k] for k in ("hard_verified", "activation_adjusted"))
            means = [r["metrics"]["peak_working_set_bytes"]["mean"] for r in (a, b)]
            delta = means[0]-means[1] if all(v is not None for v in means) else None
            status = ("unavailable" if not a["sha256"] or not b["sha256"] else
                      "matched" if a["eligible"] and b["eligible"] and delta is not None and abs(delta) <= tolerance
                      else "unmatched")
            comparisons.append({"cap_bytes": cap, "draw": seed, "status": status, "peak_difference_bytes": delta,
                                "packed_equal": a["file_bytes"] == b["file_bytes"] if a["sha256"] and b["sha256"] else None})
    for seed, row in original.items():
        a, b = (row[key][str(pilot.CAP)] for key in ("hard_verified", "activation_original"))
        delta = a["metrics"]["peak_working_set_bytes"]["mean"] - b["metrics"]["peak_working_set_bytes"]["mean"]
        comparisons.append({"cap_bytes": pilot.CAP, "draw": seed, "status": "matched" if a["eligible"] and b["eligible"]
                            and abs(delta) <= tolerance else "unmatched", "peak_difference_bytes": delta,
                            "packed_equal": a["file_bytes"] == b["file_bytes"], "archived_matched_experiment": True})
    return comparisons


def operating_point_changes(cases):
    columns = ("file_bytes", "effective_bits", "peak_working_set_bytes", *TASKS, *SPEED)
    changes = {}
    for cap in CAPS_TO_RUN:
        for method in METHODS[:2]:
            row = {}
            for key in columns:
                pairs = {}
                for seed in cases[str(cap)].keys() & cases[str(pilot.CAP)].keys():
                    a, b = (cases[str(c)][seed]["arms"][method] for c in (cap, pilot.CAP))
                    if key in TASKS:
                        values = [r["quality"][key] if r["quality"] else None for r in (a, b)]
                    elif key in ("file_bytes", "effective_bits"):
                        values = [r[key] for r in (a, b)]
                    else:
                        values = [r["metrics"][key]["mean"] if r["completed_both"] else None for r in (a, b)]
                    if all(v is not None for v in values):
                        pairs[seed] = values[0]-values[1]
                row[key] = {"differences": pairs, **effect({"differences": pairs})}
            changes[f"{cap}/{method}"] = row
    return changes


def build():
    protocol = read(PLAN)
    for path, digest in protocol["sources"].items():
        if sha256(ROOT/path) != digest:
            raise ValueError(f"Protected source changed: {path}")
    signed, catalog, _, panel, _, _ = preflight()
    panel = {r["sha256"]: r for r in panel}
    tokens = read(OLD_VALIDATION)
    old, fixed, matched = historical(catalog, protocol, signed)
    cases = {str(pilot.CAP): old}
    for cap in CAPS_TO_RUN:
        path = cap_path(cap)
        data = read(path) if path.is_file() else {"cases": {}}
        cases[str(cap)] = {seed: replay_draw(cap, seed, case, data, protocol, panel, tokens, signed["eligible_weight_elements"])
                           for seed, case in data.get("cases", {}).items()}
    desc = {cap: {method: descriptives(draws, method, len(protocol["draws"])) for method in METHODS
                  if cap != str(pilot.CAP) or method != "activation_adjusted"} for cap, draws in cases.items()}
    stats = {cap: {method: contrasts(draws, method, len(protocol["draws"])) for method in METHODS[1:]
                   if cap != str(pilot.CAP) or method != "activation_adjusted"} for cap, draws in cases.items()}
    return {"protocol_sha256": sha256(PLAN), "cases": cases, "historical_fixed": fixed, "historical_matched": matched,
            "descriptive": desc, "statistics": stats, "footprint_matches": footprint_comparisons(cases, matched, 5_000_000),
            "paired_budget_changes": operating_point_changes(cases), "session": read(SESSION),
            "storage_raw_bytes": sum(p.stat().st_size for p in RAW.rglob("*") if p.is_file())}


def mean_sd(row, scale=1):
    if row["n"] == 0:
        return "n/r"
    text = f"{row['mean']*scale:.3f}"
    return text + (f" ± {row['sd']*scale:.3f}" if row["sd"] is not None else "")


def render(result):
    lines = ["# PhaseCert-DE transfer across resident-memory budgets", "",
             "This supplementary analysis reuses the seven frozen calibration draws. The 1,600 MB competitive ablation is the "
             "cross-budget anchor. Its separate matched-footprint experiment had a fixed six-Q4_K/22-Q5_K allocation and an "
             "activation control with the same packed bytes. The 1,500 and 1,700 MB competitive runs retain the same optimizer, "
             "penalty and fallback schedule as the 1,600 MB competitive run. Count-adjusted activation rows are common-budget "
             "controls. They require separate measured evidence for any match claim.", "",
             "## Common-budget results", "",
             "Means ± sample SD use the draw as the unit. Deployment means use draws with both observations completed. "
             "Quality includes all scored returned models, including over-cap completions. Cap status uses every independent visit. "
             "No eligible output combines no returned artifact with returned artifacts that failed independent verification. "
             "Unavailable controls and unfinished draws are separate.", ""]
    rows = []
    for cap in map(str, CAPS):
        for method, item in result["descriptive"][cap].items():
            rows.append((int(cap)//1_000_000, LABELS[method], f"{item['eligible']}/{item['scheduled']}", item["returned"],
                         item["over_cap"], item["oom"], item["no_output"], item["no_eligible_output"], item["unavailable"],
                         mean_sd(item["deployment"]["peak_working_set_bytes"], 1e-6),
                         mean_sd(item["deployment"]["peak_commit_bytes"], 1e-6),
                         mean_sd(item["deployment"]["working_set_headroom_bytes"], 1e-6),
                         *(mean_sd(item["quality"][k], 100 if k in TASKS[2:] else 1) for k in TASKS),
                         *(mean_sd(item["deployment"][k]) for k in SPEED)))
    lines += table(("Budget MB", "Method", "Within/scheduled", "Returned", "Over cap", "OOM", "No artifact", "No eligible", "Unavailable",
                    "Peak MB", "Commit MB", "Headroom MB", "Wiki PPL", "C4 PPL", "PIQA %", "HellaSwag %", "ARC-Easy %",
                    "Short tok/s", "Long tok/s"), rows)
    lines += ["", "## Reference measurements", "",
              "Fixed controls and the historical activation control are shown using the archived raw observations. "
              "Changing a cap reclassifies the same observations. It adds no repeated process visits.", ""]
    refs = []
    for cap in map(str, CAPS):
        for method, by_cap in result["historical_fixed"].items():
            row = by_cap[cap]
            refs.append((int(cap)//1_000_000, LABELS[method], len(row["visits"]), row["eligible"],
                         mean_sd(row["metrics"]["peak_working_set_bytes"], 1e-6),
                         *(f"{row['quality'][task]:.3f}" for task in TASKS[:2]),
                         *(mean_sd(row["metrics"][key]) for key in SPEED)))
        act = [x["activation_original"][cap] for x in result["historical_matched"].values()]
        refs.append((int(cap)//1_000_000, LABELS["activation_original"], sum(len(r["visits"]) for r in act),
                     f"{sum(r['eligible'] for r in act)}/{len(act)}", mean_sd(summary([
                         r["metrics"]["peak_working_set_bytes"]["mean"] for r in act]), 1e-6),
                     *(f"{fmean(r['quality'][task] for r in act):.3f}" for task in TASKS[:2]),
                     *(mean_sd(summary([r["metrics"][key]["mean"] for r in act])) for key in SPEED)))
    lines += table(("Budget MB","Archived reference","Visits","All within cap","Peak MB","Wiki PPL","C4 PPL","Short tok/s",
                    "Long tok/s"), refs)
    lines += ["", "## Allocation and request timing", ""]
    allocation = []
    for cap in map(str, CAPS):
        for method, row in result["descriptive"][cap].items():
            allocation.append((int(cap)//1_000_000, LABELS[method], *(mean_sd(row["formats"][k]) for k in FORMATS),
                               mean_sd(row["bits"]), mean_sd(row["file_bytes"], 1e-6),
                               *(mean_sd(row["deployment"][k]) for k in TIMING)))
    lines += table(("Budget MB","Method","Q4_K blocks","Q5_K blocks","Q6_K blocks","Q8_0 blocks","Bits","File MB",
                    "Short TTFT ms","Short TPOT ms","Long TTFT ms","Long TPOT ms"), allocation)
    lines += ["", "## Approximately matched footprints", "",
              "This separate descriptive check uses the historical 5 MB margin on the two-visit mean and requires "
              "every independent visit of both methods to fit. The new control has the selected hard-arm format "
              "counts when a two-format activation ranking is available.", ""]
    matches = [(r["cap_bytes"]//1_000_000, r["draw"], "original matched experiment" if
                r.get("archived_matched_experiment") else "adjusted activation control", r["status"],
                f"{r['peak_difference_bytes']/1e6:.6f}" if r["peak_difference_bytes"] is not None else "n/r",
                r["packed_equal"] if r["packed_equal"] is not None else "n/r") for r in result["footprint_matches"]]
    lines += table(("Budget MB", "Draw", "Comparison", "Match status", "Hard minus control MB", "Equal file bytes"), matches)
    lines += ["", "## Paired changes from the 1,600 MB competitive operating point", "",
              "Each difference uses the same calibration draw and competitive method. Coverage can vary by metric. "
              "Intervals are paired t intervals. These cross-cap contrasts are descriptive.", ""]
    budget_rows = []
    for group, values in result["paired_budget_changes"].items():
        cap, method = group.split("/")
        for metric, item in values.items():
            unit_scale = 1e-6 if metric.endswith("_bytes") else 100 if metric in TASKS[2:] else 1
            ci = item.get("normal_difference_95_ci")
            budget_rows.append((int(cap)//1_000_000, LABELS[method], metric, item["n"], mean_sd(item, unit_scale),
                                " to ".join(f"{x*unit_scale:.4f}" for x in ci) if ci else "n/r"))
    lines += table(("Budget MB", "Method", "Metric", "Pairs", "Mean change ± SD", "95% CI"), budget_rows)
    lines += ["", "## Contribution of measured verification", ""]
    checks = []
    for cap in map(str, CAPS):
        full = [v["proof"] for v in result["cases"][cap].values() if v["validation"] == "complete"]
        checks.append((int(cap)//1_000_000, len(full), sum(bool(v["selection_changed"]) for v in full),
                       sum(v["uniform_skips"] for v in full), sum(v["rejections"] for v in full),
                       sum(v["failed_screens"] for v in full), sum(v["fallback_screens"] for v in full),
                       f"{sum(v['screening_seconds'] for v in full):.2f}"))
    lines += table(("Budget MB","Complete draws","Changed selections","Uniform skips","Over-cap screens","Failed screens",
                    "Fallback screens","Screen seconds"), checks)
    lines += ["", "A uniform skip occurs before measurement. A verifier rejection in the over-cap column requires a measured "
              "completion above the threshold. The manifest records the encoded-only counterfactual, selected map and initial "
              "candidate identity for each draw, along with every screen and independent deployment receipt.", "",
              "## Exploratory paired results", "",
              "Hard minus control. Accuracy differences are percentage points and headroom differences are MB. Signed-rank "
              "tests use seven complete draws. Paired t intervals describe mean differences. Holm correction is applied within "
              "each cap, comparison and endpoint family.", ""]
    pairs, bins = [], []
    for cap in map(str, CAPS):
        for method, stats in result["statistics"][cap].items():
            for family in ("quality", "deployment"):
                for k, row in stats[family].items():
                    scale = 100 if k in TASKS[2:] else 1e-6 if k.endswith("_bytes") else 1
                    ci = row["effect"].get("normal_difference_95_ci")
                    pairs.append((int(cap)//1_000_000, LABELS[method], k, row["pairs"],
                                  mean_sd(row["effect"], scale), " to ".join(f"{x*scale:.4f}" for x in ci) if ci else "n/r",
                                  f"{row['wins']}/{row['ties']}/{row['losses']}",
                                  p_text(row["p_exact_two_sided"]), p_text(row.get("p_holm"))))
            for k, row in stats["binary"].items():
                bins.append((int(cap)//1_000_000, LABELS[method], k, row["pairs"], row["hard_only"],
                             row["control_only"], p_text(row["p_exact_two_sided"]), p_text(row.get("p_holm"))))
    lines += table(("Budget MB","Control","Endpoint","Pairs","Mean difference ± SD","95% CI","W/T/L","Exact p","Holm p"), pairs)
    lines += ["", *table(("Budget MB","Control","Binary outcome","Pairs","Hard only","Control only","Exact McNemar p","Holm p"), bins)]
    lines += ["", "All operating points reuse the same seven draws. The closed prospective tests keep their original results.", "",
              "## Execution counts", ""]
    ops = []
    for cap in CAPS_TO_RUN:
        cases = result["cases"][str(cap)]
        returned = {r["sha256"] for d in cases.values() for r in d["arms"].values() if r["sha256"]}
        screening = [r for d in cases.values() for r in d["proof"]["screening"] if "artifact" in r]
        seen = returned | {r["artifact"]["sha256"] for r in screening}
        ops.append((cap//1_000_000, sum(d["validation"] == "complete" for d in cases.values()), len(returned), len(seen),
                    len(screening), sum(len(r["visits"]) for d in cases.values() for r in d["arms"].values()),
                    f"{sum(sum(d['allocation_seconds'].values()) for d in cases.values()):.2f}",
                    f"{sum(d['activation_recomputed_seconds'] for d in cases.values()):.2f}",
                    f"{sum(d['artifact_preparation_seconds'] for d in cases.values()):.2f}"))
    lines += table(("Budget MB", "Completed draws", "Distinct returned GGUFs", "Distinct measured GGUFs", "Screens",
                    "Independent visits", "Allocation seconds", "Activation recompute seconds", "Preparation seconds"), ops)
    completed = [a for a in result["session"]["attempts"] if "finished_at" in a]
    if completed:
        seconds = sum((datetime.fromisoformat(a["finished_at"])-datetime.fromisoformat(a["started_at"])).total_seconds()
                      for a in completed)
        disk = min(a.get("guard", {}).get("minimum_free_bytes_at_admission", a["available_disk_bytes"])
                   for a in completed)
        lines += ["", f"Runner elapsed across {len(completed)} invocation(s) was {seconds/3600:.3f} h. "
                  f"The minimum free disk at admission was {disk/1e9:.3f} GB. "
                  "The journal records standby and AC checks, process durations, and any interrupted attempt."]
    lines += ["", "## Research properties", "",
              "The supplementary runner preserves the closed study's P1–P5 definitions. It reuses the derivative-free "
              "mixed-precision optimizer, objective, frozen sensitivity profiles, and runtime workload. The study records "
              "search and deployment costs by method. A hard-arm artifact is eligible only after a cap-bound screen and "
              "two independent within-cap process receipts. The 1,600 MB historical verifier remains the original replay path."]
    lines += ["",
              "## Replay artifacts", "", f"- Frozen protocol in `{relative(PLAN)}`.",
              f"- Verified draw, allocation and visit records in `{relative(RESULTS)}`.",
              "- Editable SVGs show the actual mean peak working set on the horizontal axis of the performance curves.", ""]
    return "\n".join(lines)


def p_text(value):
    return "n/r" if value is None else f"{value:.6f}"


def publish(*, verify_only=False):
    from .cpu_budget_figures import figures

    result = build()
    report = render(result)
    svgs = figures(result)
    if verify_only:
        saved = read(RESULTS)
        saved.pop("storage_raw_bytes")
        result.pop("storage_raw_bytes")
        if (result != saved or EVIDENCE.read_text(encoding="utf-8") != report
                or any(path.read_text(encoding="utf-8") != svg for path, svg in svgs.items())):
            raise ValueError("Published budget evidence or figures disagree with raw receipt replay")
        print("Verified all published budget data, source receipts, and four SVG figures.")
    else:
        write_json(RESULTS, result)
        atomic_text(EVIDENCE, report)
        for path, svg in svgs.items():
            atomic_text(path, svg)
        print(f"Published {relative(EVIDENCE)} and four editable SVG figures.")
