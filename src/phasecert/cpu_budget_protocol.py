"""Cap-scoped execution of the archived competitive CPU protocol."""

from collections import Counter
from pathlib import Path
from statistics import fmean
from time import perf_counter

import psutil

from . import ram_pilot as pilot
from .config import ROOT
from .cpu_corrective import CANDIDATE_OFFSET, PenaltyProblem, chosen_soft, compact
from .cpu_de_study import problem_for
from .discrete_de import Problem, optimize
from .m2_protocol import fingerprint, read, verified_command
from .m3_stream import MEASUREMENT, parse_visit, request_key
from .manifest import now

CAPS = (1_500_000_000, pilot.CAP, 1_700_000_000)
OVERHEAD = 190_827_488
PENALTY = 0.64
METHODS = ("hard_verified", "penalty_only", "activation_adjusted")
FORMATS = ("q4_k", "q5_k", "q6_k", "q8_0")


def file_caps(cap, slots):
    if type(cap) is not int or cap not in CAPS:
        raise ValueError("Unscheduled resident-memory cap")
    return [cap-OVERHEAD-i*CANDIDATE_OFFSET for i in range(slots)]


class ScopedPenalty(PenaltyProblem):
    def __init__(self, problem, cap):
        super().__init__(problem, OVERHEAD, PENALTY)
        self.cap = cap

    def objective(self, candidate):
        if self.cap == pilot.CAP:
            return super().objective(candidate)
        quality = Problem.objective(self, candidate)
        fraction = max(0, self.bytes(candidate)+self.overhead-self.cap)/self.cap
        integer_scale = (len(self.units)**2*len(self.formats)+1)*1_000_000
        return quality + round(self.penalty*fraction*integer_scale)


def proposals(signed, losses, cap, rules):
    seeds = rules["optimizer_seeds"]
    bounds = file_caps(cap, len(seeds))
    start = perf_counter()
    soft = [optimize(ScopedPenalty(problem_for(signed, losses, cap), cap), seed) for seed in seeds]
    soft_seconds = perf_counter()-start
    start = perf_counter()
    hard = [optimize(problem_for(signed, losses, bound), seed) for bound, seed in zip(bounds, seeds, strict=True)]
    hard_seconds = perf_counter()-start
    count = rules["fitness_evaluations_per_arm_per_draw"]
    if (any(r is None for r in hard+soft) or any(sum(r["fitness_evaluations"] for r in rows) != count
            for rows in (hard, soft)) or any(r["repair_steps"] or r["pre_repair_over_cap_candidates"] for r in soft)):
        raise ValueError("The scheduled comparison did not preserve the archived allocation budget")
    if any(r["encoded_bytes"] > bound for r, bound in zip(hard, bounds, strict=True)):
        raise ValueError("Hard proposal exceeded its encoded-byte bound")
    return {"cap_bytes": cap, "hard_file_caps": bounds, "hard_verified": [compact(r) for r in hard],
            "penalty_only": [compact(r) for r in soft], "hard_seconds": hard_seconds, "penalty_seconds": soft_seconds}


def eligibility(row, used):
    if len(set(row["allocation"].values())) <= 1:
        return "uniform proposal skipped"
    if fingerprint(row["allocation"]) in used:
        return "duplicate proposal skipped"
    return "mixed candidate"


def activation_map(scores, assignment):
    counts = Counter(assignment.values())
    pair = [fmt for fmt in FORMATS if counts[fmt]]
    if len(pair) != 2:
        return None
    lo, hi = pair
    order = sorted(scores, key=lambda b: (scores[b][lo]-scores[b][hi], int(b.split(".")[-1])))
    lower = set(order[:counts[lo]])
    return {block: lo if block in lower else hi for block in order}


def balance_order(index, cap):
    offset = (index + (cap == CAPS[-1])) % len(METHODS)
    rotation = METHODS[offset:]+METHODS[:offset]
    if index % 2:
        rotation = rotation[::-1]
    return [*rotation, *rotation[::-1]]


def classify(working_set, cap):
    file_caps(cap, 0)
    if type(working_set) is not int or working_set <= 0:
        raise ValueError("Invalid measured working set")
    headroom = cap-working_set
    return {"status": "completed within cap" if headroom >= 0 else "completed over cap",
            "working_set_headroom_bytes": headroom}


class BudgetJournal(pilot.PilotJournal):
    def save(self):
        if self.data["commands"]:
            command = self.data["commands"][-1]
            if "command_id" not in command and Path(command["argv"][0]).name == "llama-server.exe":
                command["working_set_cap_bytes"] = self.data["plan"]["working_set_cap_bytes"]
                command["budget_protocol_sha256"] = self.data["plan"]["budget_protocol_sha256"]
        super().save()


def check_scope(data, cap, protocol_sha):
    file_caps(cap, 0)
    plan = data["plan"]
    if (plan["working_set_cap_bytes"] != cap or plan["budget_protocol_sha256"] != protocol_sha
            or data["request_protocol"] != MEASUREMENT):
        raise ValueError("Resident cap, budget protocol, or workload belongs to a different run")


def visit_key(data, packed, label, cap, protocol_sha):
    check_scope(data, cap, protocol_sha)
    return request_key(data["inputs"], packed, f"pilot-{label}", data["frozen_prompt_token_ids"],
                       scope={"resident_cap_bytes": cap, "budget_protocol_sha256": protocol_sha})


def parse_scoped(command, packed, prompts, cap, protocol_sha, key):
    if (command.get("working_set_cap_bytes") != cap or command.get("budget_protocol_sha256") != protocol_sha
            or command.get("job_key") != key or Path(command["argv"][2]).resolve() != Path(packed["path"]).resolve()):
        raise ValueError("Raw resident-memory receipt is stale or belongs to another threshold or artifact")
    measured = pilot.visit_result(command, packed, prompts)
    if measured["status"] in pilot.DONE:
        measured.update(classify(measured["peak_working_set_bytes"], cap))
    return {"working_set_cap_bytes": cap, **measured}


def verify_visit(data, raw, label, packed, cap, protocol_sha):
    key = visit_key(data, packed, label, cap, protocol_sha)
    row = data["visits"][label]
    if row["status"] == "another failure":
        ids = row["command_ids"]
        if len(ids) != 2 or any(not (raw/"records"/f"{key}-invalid-{i}.json").is_file() for i in ids):
            raise ValueError("Unverified failed deployment")
        for i in ids:
            command = data["commands"][i]
            if (command["job_key"] != key or command["working_set_cap_bytes"] != cap
                    or command["budget_protocol_sha256"] != protocol_sha
                    or command != read(raw/"commands"/f"{i:06}.json")):
                raise ValueError("Failed deployment receipt belongs to a different cap or model")
        return row
    receipt = row["receipt"]
    i = receipt["command_id"]
    command = data["commands"][i]
    if (read(raw/"commands"/f"{i:06}.json") != command or receipt["key"] != key
            or receipt["sleep_events"] != [] or receipt["timing"] is not True or row["gguf_sha256"] != packed["sha256"]):
        raise ValueError("Deployment checkpoint does not match raw evidence")
    measured = parse_scoped(command, packed, data["frozen_prompt_token_ids"], cap, protocol_sha, key)
    if measured != receipt["measurement"] or any(row.get(k) != v for k, v in measured.items()):
        raise ValueError("Cached cap classification disagrees with the raw observation")
    if measured["status"] in pilot.DONE:
        requests = parse_visit(command, packed, data["frozen_prompt_token_ids"], require_commit_covers_file=False)["requests"]
        for work, summary in measured["workloads"].items():
            summary["decode_tokens_per_second"] = fmean(1000/r["tpot_ms"] for r in requests
                                                        if r["workload"] == work and not r["warmup"])
    return {**measured, "seconds": command["wall_seconds"], "gguf_sha256": packed["sha256"],
            "raw_receipt": (raw/"commands"/f"{i:06}.json").relative_to(ROOT).as_posix()}


def measure(runtime, label, packed, cap, protocol_sha):
    journal, data = runtime.manifest, runtime.manifest.data
    key = visit_key(data, packed, label, cap, protocol_sha)
    prompts = data["frozen_prompt_token_ids"]
    if label not in data["visits"]:
        def launch():
            free = psutil.virtual_memory().available
            data["launch_conditions"].setdefault(label, []).append({"at": now(), "available_physical_bytes": free})
            runtime.run_server(packed, f"pilot-{label}", prompts)

        def parse(command):
            return parse_scoped(command, packed, prompts, cap, protocol_sha, key)

        try:
            receipt = verified_command(runtime, key, launch, parse, timing=True)
            row = {**receipt["measurement"], "receipt": receipt, "gguf_sha256": packed["sha256"]}
        except RuntimeError as error:
            journal.guard.check()
            if not str(error).startswith(f"Two invalid attempts for {key}:"):
                raise
            row = {"status": "another failure", "reason": str(error), "working_set_cap_bytes": cap,
                   "command_ids": [c["command_id"] for c in journal.prior(key)], "gguf_sha256": packed["sha256"]}
        data["visits"][label] = row
        journal.save()
    return verify_visit(data, journal.raw, label, packed, cap, protocol_sha)


def accepted(visits, cap, expected):
    return len(visits) == expected and all(
        r.get("working_set_cap_bytes") == cap and r["status"] == "completed within cap"
        and classify(r["peak_working_set_bytes"], cap)["status"] == r["status"] for r in visits
    )
