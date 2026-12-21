"""Measure a matched, unconstrained CPU server visit for each pinned GGUF."""

import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import fmean
from time import perf_counter

import psutil
from filelock import FileLock

from .block_acceptance import PATH as SIGNOFF
from .config import ROOT, load_config
from .m2_protocol import Journal, M1_MANIFEST, raw_text, read, verified_command, verify_inputs
from .m2_summary import atomic_text, table, write_csv
from .m2_windows import Awake
from .m3_stream import GEN, MEASUREMENT, PROMPTS, RequestRuntime, parse_visit, request_key
from .manifest import Manifest, now, sha256
from .runtime import Runtime

NAME = "cpu-ram-pilot"
RAW = ROOT / "runs/raw" / NAME
PATH = ROOT / "runs/manifests" / f"{NAME}.json"
REPORT = ROOT / "runs/evidence" / f"{NAME}.md"
CSV = REPORT.with_suffix(".csv")
MB = 1_000_000
CAP = 1_600 * MB
ORDER = ("q5_k", "phasecert", "q4_k", "q8_0", "fp16")
WORKLOADS = ("short", "long")
MEMORY_TEXT = re.compile(r"\bout of memory\b|\bstd::bad_alloc\b|\bnot enough memory\b|"
                         r"\bpaging file is too small\b|\bcannot allocate memory\b", re.IGNORECASE)
WINDOWS_OOM_STATUS = {0xC0000017, 0xC000012D}
DONE = {"completed within cap", "completed over cap"}
PLAN = {"order": list(ORDER), "visits_per_method": 1, "cap_bytes": CAP, "cap_kind": "exploratory working set",
        "cap_basis": "1,600 decimal MB, rounded from the archived Q5_K peak working set of 1,597,530,112 bytes",
        "cap_enforcement": "post-exit classification only. An over-cap process is allowed to complete.",
        "validation": "Use archived prompt IDs and identical server argv. Check positive monotonic OS peaks. "
                      "Serialized file bytes are an independent measurement.",
        "retry": "One invalid-attempt retry per visit. Keep raw receipts. A confirmed OOM is a terminal outcome."}


def verify_runtime_cap(data):
    fields = {"cap_bytes", "working_set_cap_bytes"} & data["plan"].keys()
    if (not fields or any(type(data["plan"][key]) is not int or data["plan"][key] != CAP for key in fields)
            or data["request_protocol"] != MEASUREMENT):
        raise ValueError("The measured working-set threshold or workload differs from the frozen protocol")


class PilotJournal(Journal):
    def __init__(self, config, source, prompts, *, name=NAME, raw=RAW, path=PATH, plan=PLAN, pending_fields=()):
        self.receipts, self.results = raw / "commands", raw / "records"
        self.job_key = self.guard = None
        for directory in (self.receipts, self.results):
            directory.mkdir(parents=True, exist_ok=True)
        identity = {"config": config, "plan": plan, "archived_signoff_sha256": source,
                    "request_protocol": MEASUREMENT, "frozen_prompt_token_ids": prompts}
        previous = read(path) if path.is_file() else None
        if previous is not None:
            if any(previous.get(key) != item for key, item in identity.items()):
                raise ValueError("Pilot settings, source or prompts differ from the frozen checkpoint")
            previous["commands"] = [read(p) for p in sorted(self.receipts.glob("*.json"))]
            previous.update(dict.fromkeys(pending_fields))
        Manifest.__init__(self, name, config, raw_root=raw, previous=previous)
        self.data.update(identity)
        self.data.setdefault("visits", {})
        self.data.setdefault("launch_conditions", {})
        self.save()


def artifacts(signed, m1):
    final = signed["final_selection"]
    phasecert = signed["verified_maps"][final["map_id"]]
    if (signed["status"] != "complete" or signed["request_protocol"] != MEASUREMENT or
            final["eligible"] is not True or final["mode"] != "memory" or final["packed_sha256"] != phasecert["sha256"] or
            signed["config"]["model"] != m1["config"]["model"]):
        raise ValueError("The pilot requires the signed-off memory-eligible PhaseCert and its original FP16 input")
    fp16 = signed["config"]["model"]
    result = {"phasecert": phasecert, "fp16": {**fp16, "path": str(ROOT / fp16["path"]),
                                               "total_file_bytes": signed["fp16_file_bytes"]}}
    for fmt in ("q4_k", "q5_k", "q8_0"):
        item = signed["uniform_packs"][fmt]
        if (set(item["unit_map"].values()) != {fmt} or
                item["sha256"] != m1["foundation"]["packing"][fmt]["sha256"]):
            raise ValueError(f"{fmt} differs from the pinned uniform pack")
        result[fmt] = item
    return {key: {field: item[field] for field in ("path", "sha256", "total_file_bytes")}
            for key, item in result.items()}


def cap_result(working_set):
    headroom = CAP - working_set
    return {"status": "completed within cap" if headroom >= 0 else "completed over cap",
            "working_set_headroom_bytes": headroom}


def terminal_oom(command, logs):
    if (command.get("failure_stage") not in {"startup", "warmup", "measurement"}
            or not command.get("error") or not command.get("finished_at")
            or not command.get("ac_at_start") or not command.get("ac_at_end") or command.get("ac_losses")):
        return None
    code = command.get("native_exit_code")
    if type(code) is int and command.get("intentional_stop") is False and (code & 0xFFFFFFFF) in WINDOWS_OOM_STATUS:
        return f"Unexpected Windows process exit with memory status 0x{code & 0xFFFFFFFF:08X}"
    for line in [command["error"], *(line for log in logs for line in log.splitlines())]:
        if MEMORY_TEXT.search(line):
            return line.strip()
    return None


def decode_rates(trace):
    observed = {work: [] for work in WORKLOADS}
    for item in trace["requests"]:
        if item["warmup"]:
            continue
        payload = json.loads(item["frames"][-1][1].removeprefix("data: "))
        timing = payload["timings"]
        rate = timing["predicted_per_second"]
        if timing["predicted_n"] != GEN or not math.isfinite(rate) or rate <= 0:
            raise ValueError("Server terminal frame does not report a valid decode rate")
        observed[PROMPTS[item["prompt_id"]][0]].append(rate)
    return {work: fmean(rates) for work, rates in observed.items()}


def visit_result(command, packed, prompts):
    if command.get("error"):
        if reason := terminal_oom(command, raw_text(command)):
            trace = ROOT / command["trace"]
            if sha256(trace) != command["trace_sha256"]:
                raise ValueError("OOM attempt trace differs from its receipt")
            return {"status": "confirmed OOM", "reason": reason, "failure_stage": command["failure_stage"],
                    "peak_working_set_bytes": command.get("peak_working_set_bytes"),
                    "peak_commit_bytes": command.get("peak_commit_bytes")}
    result = parse_visit(command, packed, prompts, require_commit_covers_file=False)
    working_set = command["peak_working_set_bytes"]
    if not 0 < result["peak_working_set_bytes"] <= working_set:
        raise ValueError("Server working-set peaks are missing or decrease after exit")
    rates = decode_rates(read(ROOT / command["trace"]))
    return {**cap_result(working_set), "peak_working_set_bytes": working_set,
            "peak_commit_bytes": result["post_exit_peak_commit_bytes"],
            "workloads": {work: {"ttft_ms": result["workloads"][work]["ttft_ms"]["mean_ms"],
                                 "tpot_ms": result["workloads"][work]["tpot_ms"]["mean_ms"],
                                 "decode_tokens_per_second": rates[work]} for work in WORKLOADS}}


def collect(runtime, name, packed, prompts):
    journal = runtime.manifest
    key = request_key(journal.data["inputs"], packed, f"pilot-{name}", prompts)

    def launch():
        memory = psutil.virtual_memory()
        journal.data["launch_conditions"].setdefault(name, []).append(
            {"at": now(), "available_physical_bytes": memory.available, "total_physical_bytes": memory.total})
        journal.save()
        runtime.run_server(packed, f"pilot-{name}", prompts)

    try:
        result = verified_command(runtime, key, launch, lambda command: visit_result(command, packed, prompts), timing=True)
    except RuntimeError as error:
        journal.guard.check()
        if not str(error).startswith(f"Two invalid attempts for {key}:"):
            raise
        return {"status": "another failure", "reason": str(error),
                "command_ids": [command["command_id"] for command in journal.prior(key)]}
    if result.get("key") != key or result.get("timing") is not True or result.get("sleep_events") != []:
        raise ValueError("Deployment checkpoint does not certify the frozen request visit")
    return {**result["measurement"], "receipt": result,
            "command_ids": [*[row["command_id"] for row in result["invalid_attempts"]], result["command_id"]]}


def rows(data):
    result = []
    for name in ORDER:
        visit = data["visits"].get(name)
        if not visit:
            continue
        packed = data["artifacts"][name]
        ids = visit["command_ids"]
        command = data["commands"][ids[-1]]
        ws, commit = (visit.get(key) for key in ("peak_working_set_bytes", "peak_commit_bytes"))
        result.append({"model": name, "status": visit["status"], "reason": visit.get("reason", ""),
                       "gguf_path": Path(packed["path"]).relative_to(ROOT).as_posix(),
                       "gguf_sha256": packed["sha256"], "file_bytes": packed["total_file_bytes"],
                       "peak_working_set_bytes": ws, "peak_working_set_mb": ws/MB if ws is not None else None,
                       "exploratory_cap_bytes": CAP, "working_set_headroom_bytes": visit.get("working_set_headroom_bytes"),
                       "peak_commit_bytes": commit, "peak_commit_mb": commit/MB if commit is not None else None,
                       **{f"{work}_{metric}": visit.get("workloads", {}).get(work, {}).get(metric) for work in WORKLOADS
                          for metric in ("ttft_ms", "tpot_ms", "decode_tokens_per_second")},
                       "command_ids": ", ".join(map(str, ids)),
                       "server_seconds": sum(data["commands"][i].get("wall_seconds", 0) for i in ids),
                       "command_receipt": (RAW / "commands" / f"{ids[-1]:06}.json").relative_to(ROOT).as_posix(),
                       "stdout": command.get("stdout"), "stderr": command.get("stderr"), "trace": command.get("trace")})
    return result


def report(data, records):
    def number(value):
        return f"{value:,.2f}" if value is not None else "n/r"

    totals = ["", f"Total llama-server wall time {sum(row['server_seconds'] for row in records):.2f} s, "
              "including recorded retry time."]
    result = ["# PhaseCert matched CPU RAM pilot", "", f"Status **{data['status']}**.", "",
              f"The exploratory working-set cap is **{CAP:,} bytes ({CAP/MB:,.0f} MB)**. It was rounded "
              "from the archived Q5_K working-set peak before the pilot. It classifies completed runs after exit.",
              "Windows counters are process-lifetime peaks. Post-exit working set and commit are reported separately. "
              "The runs were unconstrained by the reporting cap.", "",
              "One fresh Windows CPU llama.cpp b12900 process per method, eight generation and batch threads, "
              "one slot, no mmap, no GPU layers, context 1,280, batch/microbatch 2,048/512, and F16 KV cache. "
              "Two synthetic prompts per workload, two full warm-ups per visit, two measured requests per prompt, "
              "and 64 generated tokens per request. The harness checks the signed-off prompt token IDs and settings.",
              "Each workload cell gives client TTFT in ms, client TPOT in ms/token, and mean server decode in tokens/s. "
              "Means use four measured requests. MB is decimal.", "",
              *table(("Model", "Outcome", "Peak WS B", "Peak WS MB", "Peak commit B", "Cap headroom B",
                       "128 TTFT / TPOT / tok/s", "1,024 TTFT / TPOT / tok/s", "Command", "Server s"),
                     ((r["model"], r["status"], number(r["peak_working_set_bytes"]), number(r["peak_working_set_mb"]),
                       number(r["peak_commit_bytes"]), number(r["working_set_headroom_bytes"]),
                       *(" / ".join(number(r[f"{w}_{m}"]) for m in ("ttft_ms","tpot_ms","decode_tokens_per_second"))
                         for w in WORKLOADS), r["command_ids"], number(r["server_seconds"])) for r in records)),
              *totals, "", "Exact artifact paths, hashes, arguments and raw log paths are in the comparison CSV "
              "and the run manifest. Failed and invalid attempts retain their separate receipts."]
    if data.get("blocker"):
        result += ["", f"Blocker {data['blocker']}."]
    return "\n".join([*result, ""])


def execute():
    signed = read(SIGNOFF)
    journal = PilotJournal(load_config(), sha256(SIGNOFF), signed["frozen_prompt_token_ids"])
    data = journal.data
    awake = journal.guard = Awake()
    data.setdefault("execution_state", []).append(awake.record)
    data.update(status="running", blocker=None)
    journal.save()
    try:
        with awake:
            start = perf_counter()
            m1, _ = verify_inputs(Runtime(data["config"], journal))
            if data["inputs"] != signed["inputs"] or "llama-server.exe" not in data["inputs"]["runtime_binaries"]:
                raise ValueError("Host, runtime or input provenance differs from the signed-off experiment")
            frozen = artifacts(signed, m1)
            if data.setdefault("artifacts", frozen) != frozen:
                raise ValueError("Pilot artifact list differs from the checkpoint")
            data.setdefault("preflight_seconds", []).append(perf_counter()-start)
            journal.save()
            runtime = RequestRuntime(data["config"], journal)
            for name in ORDER:
                awake.check()
                packed = frozen[name]
                path = runtime.verify_input(packed)
                if path.stat().st_size != packed["total_file_bytes"]:
                    raise ValueError(f"{name} file size differs from the pinned artifact")
                print(f"CPU RAM pilot: {name}", flush=True)
                data["visits"][name] = collect(runtime, name, packed, data["frozen_prompt_token_ids"])
                journal.save()
                print(f"{name}: {data['visits'][name]['status']}", flush=True)
        data["status"] = "complete"
        return 0
    except (Exception, KeyboardInterrupt) as error:
        data.update(status="blocked", blocker=str(error) or type(error).__name__)
        print(f"CPU RAM pilot stopped: {data['blocker']}", flush=True)
        return 2
    finally:
        data["finished_at"] = now()
        journal.save()
        records = rows(data)
        atomic_text(REPORT, report(data, records))
        if records:
            write_csv(CSV, records, ())


def verify():
    data, signed = read(PATH), read(SIGNOFF)
    if (data["status"] != "complete" or data["plan"] != PLAN or data["request_protocol"] != MEASUREMENT
            or data["archived_signoff_sha256"] != sha256(SIGNOFF) or data["inputs"] != signed["inputs"]
            or data["frozen_prompt_token_ids"] != signed["frozen_prompt_token_ids"]
            or data["artifacts"] != artifacts(signed, read(M1_MANIFEST)) or set(data["visits"]) != set(ORDER)):
        raise ValueError("Pilot manifest, scope or sign-off changed")
    for name, row in data["visits"].items():
        packed = data["artifacts"][name]
        path = Path(packed["path"])
        if path.stat().st_size != packed["total_file_bytes"] or sha256(path) != packed["sha256"]:
            raise ValueError(f"Saved artifact differs for {name}")
        key = request_key(data["inputs"], packed, f"pilot-{name}", data["frozen_prompt_token_ids"])
        commands = [data["commands"][i] for i in row["command_ids"]]
        if any(command["job_key"] != key or command != read(RAW / "commands" / f"{command['command_id']:06}.json")
               for command in commands):
            raise ValueError(f"Command provenance differs for {name}")
        if (receipt := row.get("receipt")) is not None:
            parsed = visit_result(commands[-1], packed, data["frozen_prompt_token_ids"])
            if (receipt["sleep_events"] or receipt["measurement"] != parsed or
                    row != {**parsed, "receipt": receipt, "command_ids": row["command_ids"]}):
                raise ValueError(f"Pilot receipt does not replay for {name}")
        else:
            invalid = [read(RAW / "records" / f"{key}-invalid-{command['command_id']}.json") for command in commands]
            if (row["status"] != "another failure" or len(invalid) != 2
                    or row["reason"] != f"Two invalid attempts for {key}: {invalid}"):
                raise ValueError(f"Failure evidence differs for {name}")
    records = rows(data)
    with CSV.open(encoding="utf-8", newline="") as stream:
        expected = [{key: str(value) if value is not None else "" for key, value in row.items()} for row in records]
        if list(csv.DictReader(stream)) != expected or REPORT.read_text(encoding="utf-8") != report(data, records):
            raise ValueError("Saved pilot summaries do not match the raw receipts")
    print(f"Verified {len(records)} artifact hashes, their pilot receipts and both saved summaries.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="replay saved pilot receipts without launching llama.cpp")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RAW / "runner.lock"), timeout=0):
        return verify() if args.verify else execute()


if __name__ == "__main__":
    raise SystemExit(main())
