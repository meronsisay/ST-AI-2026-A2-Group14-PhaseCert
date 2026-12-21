"""Run the frozen seven-draw PhaseCert-DE resident-budget transfer."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from shutil import disk_usage
from time import perf_counter
from types import SimpleNamespace

from filelock import FileLock

from . import ram_pilot as pilot
from .calibration_cache import PackCache, pack_identity
from .config import ROOT, load_config
from .cpu_activation import profile
from .cpu_budget_protocol import (CAPS, FORMATS, METHODS, OVERHEAD, PENALTY, BudgetJournal,
                                  accepted, activation_map, balance_order, eligibility,
                                  file_caps, measure, proposals, verify_visit)
from .cpu_corrective import chosen_soft, validate_file
from .cpu_extension import (JOURNAL as NIGHT1, PROTOCOL as NIGHT1_PLAN, RAW as NIGHT1_RAW,
                            RESULTS as NIGHT1_RESULTS, active_workers, materialize, preflight)
from .cpu_extension_report import archived_native
from .cpu_extension_validation import native_panel, panel_metrics, relative
from .cpu_prospective import BatchRuntime, NightGuard, SessionPause, draw_name
from .cpu_prospective_plan import DISK_FLOOR, NIGHT_SECONDS, PLAN_PATH, manifest
from .cpu_study_validation import SPEC
from .m2_protocol import check_command, fingerprint, read, verify_inputs
from .m2_windows import PowerBlocked
from .manifest import now, sha256, write_json
from .runtime import Runtime

NAME = "cpu-de-budget-v1"
RAW = ROOT/"runs/raw"/NAME
PLAN = manifest(f"{NAME}-plan")
RESULTS = manifest(f"{NAME}-results")
SESSION = RAW/"session.json"
OLD_VALIDATION = manifest("cpu-study-validation")
NEW_VALIDATION = manifest("cpu-de-prospective-validation")
CAPS_TO_RUN = (CAPS[0], CAPS[-1])


def cap_name(cap):
    return f"{NAME}-{cap//1_000_000}"


def cap_path(cap):
    return manifest(cap_name(cap))


def cap_raw(cap):
    return RAW/str(cap//1_000_000)


def source_plan(state):
    signed, catalog, _, panel, _, sources = preflight()
    plan = read(PLAN_PATH)
    if read(NIGHT1_RESULTS)["protocol_sha256"] != sha256(NIGHT1_PLAN):
        raise ValueError("Night 1 results belong to another protocol")
    for name in (NIGHT1, NIGHT1_PLAN, NIGHT1_RESULTS, ROOT/"runs/evidence/cpu-de-extension-v1.md",
                 Path(__file__), Path(__file__).with_name("cpu_budget_protocol.py")):
        sources[relative(name)] = sha256(name)
    draws = [str(seed) for batch in plan["batches"] for seed in batch]
    rules = {k: plan["ablation"][k] for k in ("optimizer_seeds", "fitness_evaluations_per_arm_per_draw",
                                              "population", "generations", "crossover", "adaptive_mutation_range")}
    if (plan["training_proxy"]["overhead_bytes"] != OVERHEAD or plan["ablation"]["lambda"] != PENALTY
            or plan["ablation"]["hard_file_caps"] != file_caps(pilot.CAP, len(rules["optimizer_seeds"]))):
        raise ValueError("The closed competitive allocation rules differ")
    sources.update({relative(ROOT/read(manifest(draw_name(seed)))["activation_receipt"]["measurement"]["path"]):
                    read(manifest(draw_name(seed)))["activation_receipt"]["measurement"]["sha256"] for seed in draws})
    definition = {"schema": 1, "deadline_utc": state["deadline"], "sources": sources, "draws": draws, "pilot": draws[0],
                  "budgets_bytes": list(CAPS), "overhead_bytes": OVERHEAD, "penalty": PENALTY, "rules": rules,
                  "scheduled": {str(cap): {"file_caps": file_caps(cap, len(rules["optimizer_seeds"])),
                      "order": {draw: balance_order(i, cap) for i, draw in enumerate(draws)}} for cap in CAPS_TO_RUN},
                  "evidence": {"historical_anchor": "competitive memory ablation, not the matched-footprint arm",
                               "fixed_controls": "reuse verified original-panel quality and fixed visits; reclassify observed peaks",
                               "verifier": "screen first feasible mixed proposal in order; compare with first mixed encoded option",
                               "activation": "reuse original activation control as a reference; match selected hard-arm counts "
                                             "when two formats are present; rank low-minus-high activation-weighted errors",
                               "deployment": "fresh processes, balanced palindrome with rotating order, two visits per returned arm",
                               "pilot_gate": "validate real raw receipts, selection and scoring interoperability at both caps; "
                                             "no success, quality or fit-rate requirement",
                               "multiplicity": "Holm within each cap and contrast family; signed ranks on complete seven-draw "
                                               "contrasts, no imputation; McNemar on valid paired binary outcomes"}}
    if PLAN.exists():
        if definition != read(PLAN):
            raise ValueError("The supplementary protocol or protected inputs changed")
    else:
        write_json(PLAN, definition)
    return signed, catalog, panel, definition


def runtime_for(cap, signed, guard, environment):
    name = cap_name(cap)
    journal = BudgetJournal(signed["config"], sha256(pilot.SIGNOFF), signed["frozen_prompt_token_ids"],
                           name=name, raw=cap_raw(cap), path=cap_path(cap),
                           plan={"working_set_cap_bytes": cap, "budget_protocol_sha256": sha256(PLAN)})
    journal.guard = guard
    journal.data["inputs"] = environment.manifest.data["inputs"]
    journal.data["runtime_capabilities"] = environment.capabilities
    journal.save()
    runtime = BatchRuntime(signed["config"], journal)
    runtime.capabilities = environment.capabilities
    runtime._verified_inputs = environment._verified_inputs
    return runtime


class Study:
    def __init__(self, signed, catalog, panel, plan, guard, environment):
        self.signed, self.plan, self.guard = signed, plan, guard
        self.protocol_sha = sha256(PLAN)
        self.catalog = {v["pack"]["map_sha256"]: v for v in catalog.values() if "map_sha256" in v["pack"]}
        self.runtimes = {c: runtime_for(c, signed, guard, environment) for c in CAPS_TO_RUN}
        self.caches = {}
        self.original = read(SPEC)
        self.tokens = read(OLD_VALIDATION)
        self.new_validation = read(NEW_VALIDATION)
        self.old_panel = {row["sha256"]: row for row in panel}
        self.night1 = self.reader(NIGHT1_RAW, read(NIGHT1))
        self.night1_score_hashes = {r["sha256"] for d in read(NIGHT1_RESULTS)["ablation"].values() for r in d.values()}

    @staticmethod
    def reader(raw, data):
        return Runtime(data["config"], SimpleNamespace(raw=raw, data=data))

    def cache(self, cap):
        if cap not in self.caches:
            self.caches[cap] = PackCache(self.runtimes[cap], self.signed)
        return self.caches[cap]

    @contextmanager
    def artifact(self, cap, assignment, size):
        cache, runtime = self.cache(cap), self.runtimes[cap]
        key = fingerprint(assignment)
        if historical := self.catalog.get(key):
            packed = materialize(runtime, cache, historical)
            owned = not historical["retained"]
            timing = {"origin": "archived pack or exact reconstruction"}
        else:
            self.guard.admit()
            if disk_usage(ROOT).free < DISK_FLOOR + 2*size:
                raise SessionPause("Insufficient scratch space for one GGUF while preserving the disk floor")
            encoded = pack_identity(runtime.config, runtime.manifest.data["inputs"], assignment)
            cache_key = fingerprint(encoded)
            path = cache.stable_path(cache_key)
            known = next((read(receipt)["pack"] for other in CAPS_TO_RUN
                          if (receipt := cap_raw(other)/"gguf-cache"/f"{cache_key}.json").is_file()), None)
            if known and not path.is_file():
                path.with_suffix(".building").unlink(missing_ok=True)
            packed, timing = cache.obtain(assignment, known)
            owned = True
        if packed["total_file_bytes"] != size or packed["map_sha256"] != key:
            raise ValueError("Encoded allocation differs from packed inventory")
        validate_file(runtime, packed)
        yield packed, timing
        if owned:
            cache.evict_profile(packed)

    def ensure_visit(self, cap, case, label, row):
        runtime = self.runtimes[cap]
        data = runtime.manifest.data
        if label in case["artifacts"]:
            pack = case["artifacts"][label]["pack"]
            if (pack["unit_map"] != row["allocation"] or pack["total_file_bytes"] != row["encoded_bytes"]):
                raise ValueError("Saved visit artifact differs from its allocation")
            if label in data["visits"]:
                return verify_visit(data, runtime.manifest.raw, label, pack, cap, self.protocol_sha)
        started = perf_counter()
        with self.artifact(cap, row["allocation"], row["encoded_bytes"]) as (pack, build):
            case["artifacts"][label] = {"pack": pack, "build": build, "preparation_seconds": perf_counter()-started}
            runtime.manifest.save()
            return measure(runtime, label, pack, cap, self.protocol_sha)

    def activation(self, cap, case, hard, draw):
        assignment = hard["allocation"]
        selected = set(assignment.values())
        if len(selected) != 2:
            return None
        scores = draw["activation_scores"]
        extra = selected - set(next(iter(scores.values())))
        runtime = self.runtimes[cap]
        if extra and "extra_activation" not in case:
            self.guard.admit()
            start = perf_counter()
            measurement = draw["activation_receipt"]["measurement"]
            command = draw["commands"][draw["activation_receipt"]["command_id"]]
            check_command(command)
            if (draw["activation_receipt"]["sleep_events"] != [] or measurement["chunks"] != 20
                    or measurement["context"] != 512 or Path(command["argv"][command["argv"].index("-f")+1]).resolve()
                    != (ROOT/draw["draw"]["path"]).resolve()):
                raise ValueError("Activation statistics do not bind to the original calibration draw")
            stats = runtime.verify_input(measurement)
            model = runtime.verify_input(runtime.config["model"])
            sources = {fmt: runtime.verify_input(self.signed["uniform_packs"][fmt]) for fmt in FORMATS if fmt in extra}
            scores_extra = profile(model, sources, stats, runtime.config)
            case["extra_activation"] = {"scores": scores_extra, "seconds": perf_counter()-start,
                                        "source_sha256": measurement["sha256"]}
            runtime.manifest.save()
        if extra:
            scores = {block: {**v, **case["extra_activation"]["scores"][block]} for block, v in scores.items()}
        unit_map = activation_map(scores, assignment)
        bytes_ = hard["encoded_bytes"]
        if len(unit_map) != len(assignment):
            raise ValueError("Activation count allocation has the wrong number of blocks")
        return {"allocation": unit_map, "encoded_bytes": bytes_}

    def saved_scores(self, cap, pack):
        digest = pack["sha256"]
        if digest in self.old_panel:
            record = self.old_panel[digest]
            scores = archived_native(record, self.original, self.tokens, self.new_validation)
            return {"source": record["score"], "values": panel_metrics(
                {k: [{"measurement": row} for row in rows] for k, rows in scores.items()})}
        readers = ([(self.night1, NIGHT1)] if digest in self.night1_score_hashes else []) + [
            (self.runtimes[c], cap_path(c)) for c in (cap, *[c for c in CAPS_TO_RUN if c != cap])]
        for runtime, journal_path in readers:
            scores = native_panel(runtime, pack, self.original, self.tokens, verify_only=True)
            if all(all(pieces) for pieces in scores.values()):
                return {"source": relative(journal_path), "pieces": scores, "values": panel_metrics(scores)}
        return None

    def quality(self, cap, case, method, row):
        runtime = self.runtimes[cap]
        if method not in case["quality"]:
            pack = next(case["artifacts"][label]["pack"] for label in case["visits"][method])
            scores = self.saved_scores(cap, pack)
            if scores is None:
                with self.artifact(cap, row["allocation"], row["encoded_bytes"]) as (model, _):
                    pieces = native_panel(runtime, model, self.original, self.tokens)
                    scores = {"source": relative(cap_path(cap)), "pieces": pieces, "values": panel_metrics(pieces)}
            case["quality"][method] = scores
            runtime.manifest.save()

    def draw(self, cap, seed):
        journal = self.runtimes[cap].manifest
        old = read(manifest(draw_name(seed)))
        cases = journal.data.setdefault("cases", {})
        if seed not in cases:
            cases[seed] = {"proposals": proposals(self.signed, old["draw_losses"], cap, self.plan["rules"]),
                           "screening": [], "artifacts": {}, "final": {}, "visits": {m: [] for m in METHODS},
                           "quality": {}, "status": "running", "started_at": now()}
            journal.save()
        case = cases[seed]
        if case["status"] == "complete":
            return
        group = case["proposals"]
        if group["cap_bytes"] != cap or group["hard_file_caps"] != self.plan["scheduled"][str(cap)]["file_caps"]:
            raise ValueError("Saved proposals have a stale resident or encoded cap")
        if "hard_verified" not in case["final"]:
            seen = set()
            hard = None
            for index, row in enumerate(group["hard_verified"]):
                slot = index+1
                key = fingerprint(row["allocation"])
                kind = eligibility(row, seen)
                label = f"s-{seed}-{slot}"
                recorded = next((r for r in case["screening"] if r["slot"] == slot), None)
                if kind != "mixed candidate":
                    outcome = {"slot": slot, "map_sha256": key, "outcome": kind}
                else:
                    seen.add(key)
                    result = self.ensure_visit(cap, case, label, row)
                    outcome = {"slot": slot, "map_sha256": key, "visit": label,
                               "outcome": result["status"], "accepted": accepted([result], cap, 1)}
                if recorded is not None and recorded != outcome:
                    raise ValueError("Saved screen disagrees with raw deployment evidence")
                if recorded is None:
                    case["screening"].append(outcome)
                    journal.save()
                if outcome.get("accepted"):
                    hard = row
                    break
            case["final"]["hard_verified"] = hard
            journal.save()
        if "penalty_only" not in case["final"]:
            case["final"]["penalty_only"] = chosen_soft(group["penalty_only"])
            journal.save()
        if "activation_adjusted" not in case["final"]:
            hard = case["final"]["hard_verified"]
            case["final"]["activation_adjusted"] = self.activation(cap, case, hard, old) if hard else None
            journal.save()
        order = self.plan["scheduled"][str(cap)]["order"][seed]
        for position, method in enumerate(order, 1):
            row = case["final"][method]
            if row is None:
                continue
            label = f"d-{seed}-{position}"
            result = self.ensure_visit(cap, case, label, row)
            if label not in case["visits"][method]:
                case["visits"][method].append(label)
                journal.save()
            if result["status"] == "another failure":
                print(f"{cap//1_000_000} MB {seed} {method} {label} failed after the scheduled retry", flush=True)
        for method, row in case["final"].items():
            if row:
                self.quality(cap, case, method, row)
        case.update(status="complete", finished_at=now())
        journal.save()
        print(f"{cap//1_000_000} MB draw {seed} complete", flush=True)

    def pilot(self, seed):
        for cap in CAPS_TO_RUN:
            self.draw(cap, seed)
        for cap, runtime in self.runtimes.items():
            case = runtime.manifest.data["cases"][seed]
            artifacts = case["artifacts"]
            visits = {tag: verify_visit(runtime.manifest.data, runtime.manifest.raw, tag, row["pack"], cap, self.protocol_sha)
                      for tag, row in artifacts.items()}
            if (not visits or any(v["status"] == "another failure" for v in visits.values())
                    or set(case["quality"]) != {k for k, v in case["final"].items() if v}):
                raise SessionPause("Pilot could not verify deployment or validation instrumentation")
            if any(self.saved_scores(cap, row["pack"]) is None for tag, row in artifacts.items() if tag.startswith("d-")):
                raise SessionPause("Pilot could not replay the frozen validation records")
        write_json(RAW/"pilot.json", {"status": "passed", "draw": seed, "cap_bytes": list(CAPS_TO_RUN),
                                     "protocol_sha256": self.protocol_sha, "finished_at": now()})
        print(f"Pilot {seed} passed at both resident caps", flush=True)


def run():
    if workers := active_workers():
        raise SessionPause(f"Another experiment is active: {workers}")
    RAW.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RAW/"night.lock"), timeout=0):
        opened = datetime.now(timezone.utc)
        state = read(SESSION) if SESSION.exists() else {
            "opened_at": opened.isoformat(), "deadline": (opened+timedelta(seconds=NIGHT_SECONDS)).isoformat(),
            "attempts": []}
        current = {"started_at": now()}
        state["attempts"].append(current)
        write_json(SESSION, state)
        guard = NightGuard(datetime.fromisoformat(state["deadline"]))
        try:
            with guard:
                guard.admit()
                signed, catalog, panel, plan = source_plan(state)
                env = pilot.PilotJournal(load_config(), sha256(pilot.SIGNOFF), signed["frozen_prompt_token_ids"],
                                          name=f"{NAME}-environment", raw=RAW/"environment",
                                          path=manifest(f"{NAME}-environment"), plan={"budget_protocol_sha256": sha256(PLAN)})
                env.guard = guard
                runtime = BatchRuntime(env.data["config"], env)
                verify_inputs(runtime)
                if env.data["inputs"] != signed["inputs"]:
                    raise ValueError("Live hardware or input hashes differ from the frozen study")
                study = Study(signed, catalog, panel, plan, guard, runtime)
                study.pilot(plan["pilot"])
                for seed in plan["draws"][1:]:
                    for cap in CAPS_TO_RUN:
                        study.draw(cap, seed)
                current["status"] = "complete"
        except (PowerBlocked, SessionPause) as error:
            current.update(status="paused", reason=str(error))
            print(f"Paused: {error}", flush=True)
        except Exception as error:
            current.update(status="interrupted", reason=str(error))
            raise
        finally:
            current.update(finished_at=now(), guard=guard.record, available_disk_bytes=disk_usage(ROOT).free)
            write_json(SESSION, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "report", "verify"))
    args = parser.parse_args()
    if args.command == "run":
        run()
    else:
        from .cpu_budget_report import publish

        publish(verify_only=args.command == "verify")


if __name__ == "__main__":
    main()
