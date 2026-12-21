"""Recover frozen Option A ARC-Easy scoring at five-choice capacity."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import cpu_extension_report as reports
from . import cpu_extension_validation as validation
from .config import ROOT
from .cpu_extension import PROTOCOL, RAW, active_workers
from .cpu_night1_resume import main as resume
from .cpu_quality import parse_choice
from .cpu_study import evaluation_key
from .cpu_study_validation import SPEC
from .m2_protocol import check_command, fingerprint, read, verified_command
from .manifest import sha256, write_json

AMENDMENT = RAW/"arc-capacity-recovery.json"
PROBE = RAW/"arc-capacity-parity.json"
CAPACITY = 5
ARC_SOURCE = ROOT/"tools/llama.cpp/b12900/source/perplexity.cpp"


def extended_arc(spec, frozen):
    return (spec["path"], spec["sha256"]) == (frozen["path"], frozen["sha256"])


def checked_score(runtime, artifact, spec, label, *, verify_only):
    validation.check_payload(spec)
    method = {"capacity": CAPACITY, "choice_scoring": validation.PLAN["choice_protocol"],
              "amendment_sha256": sha256(AMENDMENT)}
    identity = evaluation_key(artifact["sha256"], spec["sha256"],
                              runtime.manifest.data["inputs"]["runtime_archive_sha256"], method)
    path = RAW/"scores"/f"{identity}.json"
    model, payload = (ROOT/artifact["path"]).resolve(), ROOT/spec["path"]
    body = payload.read_bytes()
    input_flag = "--binary-file" if b"\x1a" in body or b"\r\n" in body else "-f"
    args = ["-m", str(model), input_flag, str(payload), "-c", "512", "-b", "512", "-ub", "512",
            "-t", "8", "-tb", "8", "-ngl", "0", "--load-mode", "none", "--offline", "--no-warmup",
            "--multiple-choice", "--multiple-choice-tasks", "0", "--parallel", str(CAPACITY)]

    def parse(command):
        out, _ = check_command(command)
        if (Path(command["argv"][0]) != runtime.directory/"llama-perplexity.exe"
                or command["argv"][1] != "-m" or command["argv"][3:] != args[2:]):
            raise ValueError("ARC-Easy recovery command differs from the recorded capacity")
        return parse_choice(out, spec["items"])

    if not path.is_file():
        if verify_only:
            return None
        runtime.verify_input(artifact)
        key = fingerprint({"method": method, "artifact": artifact["sha256"], "payload": spec["sha256"], "args": args})
        receipt = verified_command(runtime, key, lambda: runtime.run(
            "perplexity", args, label=f"heldout-{artifact['sha256'][:12]}-{label}", check=False), parse)
        command = runtime.manifest.data["commands"][receipt["command_id"]]
        write_json(path, {**receipt, "evaluation_key": identity, "artifact_sha256": artifact["sha256"],
                          "command_argv": command["argv"]})
    record = read(path)
    command = runtime.manifest.data["commands"][record["command_id"]]
    if (record["evaluation_key"] != identity or record["artifact_sha256"] != artifact["sha256"]
            or record["command_argv"] != command["argv"] or parse(command) != record["measurement"]):
        raise ValueError("ARC-Easy capacity receipt differs from raw output")
    return {"path": validation.relative(path), "sha256": sha256(path), "command_id": record["command_id"],
            "measurement": record["measurement"]}


def original_receipt(artifact, current):
    source = next(r for r in read(PROTOCOL)["comparison_panel"] if r["sha256"] == artifact["sha256"])
    data = read(ROOT/source["score"])
    record = data["results"]["arc_easy"]["receipts"][0]
    journal = ("cpu-study-validation" if record.get("cache_receipt", source["score"]).startswith(
        "runs/raw/cpu-study/") else "cpu-de-prospective-validation")
    saved = read(ROOT/f"runs/manifests/{journal}.json")["commands"][record["command_id"]]
    out, _ = check_command(saved)
    if parse_choice(out, current["items"]) != record["measurement"]:
        raise ValueError("Original ARC-Easy control differs from raw evidence")
    return record["measurement"]


def arc_piece(original, runtime, artifact, task, spec, tokenizer, *, verify_only=False):
    if task != "arc_easy" or not extended_arc(spec, read(PROTOCOL)["expanded_validation"]["datasets"]["arc_easy"]):
        return original(runtime, artifact, task, spec, tokenizer, verify_only=verify_only)
    if not PROBE.is_file():
        if verify_only:
            return None
        frozen = read(SPEC)["datasets"]["arc_easy"]
        prior = original_receipt(artifact, frozen)
        actual = checked_score(runtime, artifact, frozen, "arc-parity", verify_only=False)
        parity = {"sha256": artifact["sha256"], "items": len(frozen["items"]), "accepted": prior == actual["measurement"],
                  "original_correct": prior["correct"], "capacity_correct": actual["measurement"]["correct"],
                  "capacity_receipt": actual}
        write_json(PROBE, parity)
        print(f"ARC-Easy capacity parity: {parity['accepted']} on {parity['items']} original items", flush=True)
    parity = read(PROBE)
    evidence = parity["capacity_receipt"]
    frozen = read(SPEC)["datasets"]["arc_easy"]
    source = original_receipt({"sha256": parity["sha256"]}, frozen)
    output, _ = check_command(runtime.manifest.data["commands"][evidence["command_id"]])
    if (sha256(ROOT/evidence["path"]) != evidence["sha256"]
            or parse_choice(output, frozen["items"]) != evidence["measurement"]
            or parity["accepted"] != (source == evidence["measurement"])):
        raise ValueError("ARC-Easy capacity parity receipt changed")
    if not parity["accepted"]:
        return None
    return checked_score(runtime, artifact, spec, "arc_easy-added", verify_only=verify_only)


def freeze_amendment():
    protocol = read(PROTOCOL)
    arc = protocol["expanded_validation"]["datasets"]["arc_easy"]
    overflow = [{"source_id": item["source_id"], "choices": len(item["choices"])}
                for item in arc["items"] if len(item["choices"]) > 4]
    if not overflow or max(item["choices"] for item in overflow) != CAPACITY:
        raise ValueError("ARC-Easy scorer admission mismatch differs from the inspected input")
    identity = {"protocol_sha256": sha256(PROTOCOL), "recovery_code_sha256": sha256(Path(__file__)),
                "pinned_scorer_source_sha256": sha256(ARC_SOURCE), "frozen_input_sha256": arc["sha256"],
                "failed_command_ids": [189, 190], "overflow": overflow, "parallel": CAPACITY,
                "scope": "Option A native ARC-Easy only. Preserve the 128 added sample IDs, scoring formula, "
                         "per-sequence context, batch and other flags. Set the sequence capacity to five "
                         "after the four-sequence limit rejected the same frozen five-choice item twice.",
                "admission": "Require exact per-item correctness parity on the original 128 ARC-Easy items "
                             "using the first eligible PhaseCert-DE artifact. Leave added ARC scores unavailable if parity fails."}
    if AMENDMENT.is_file() and read(AMENDMENT) != identity:
        raise ValueError("The ARC-Easy recovery amendment changed")
    if not AMENDMENT.is_file():
        write_json(AMENDMENT, identity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify", "report"))
    args = parser.parse_args()
    if workers := active_workers():
        raise RuntimeError(f"Existing experimental processes: {workers}")
    freeze_amendment()
    original = validation.native_piece
    build = reports.build
    render = reports.render

    def piece(runtime, artifact, task, spec, tokenizer, *, verify_only=False):
        return arc_piece(original, runtime, artifact, task, spec, tokenizer, verify_only=verify_only)

    def revised_results():
        result = build()
        result["arc_capacity_recovery"] = {"amendment": validation.relative(AMENDMENT),
                                           "amendment_sha256": sha256(AMENDMENT),
                                           "parity": read(PROBE) if PROBE.is_file() else None}
        return result

    def revised_report(result):
        parity = result["arc_capacity_recovery"]["parity"]
        status = ("passed" if parity["accepted"] else "failed") if parity else "pending"
        return render(result) + (
            "\n## ARC-Easy sequence-capacity recovery\n\n"
            "The native scorer's default four sequence slots rejected frozen item "
            "`TIMSS_2003_4_pg29`, which has five options. Invalid commands 189 and 190 are retained. "
            "The added native ARC-Easy panel uses `--parallel 5` with the same per-sequence 512-token context "
            "and scoring procedure. The original 128 items were reused from their saved receipts. "
            f"Exact per-item correctness parity on the original panel {status}. "
            f"See `{validation.relative(AMENDMENT)}`.\n")

    with patch.object(validation, "native_piece", piece), patch.object(reports, "build", revised_results), patch.object(
            reports, "render", revised_report):
        if args.mode == "run":
            resume()
        else:
            reports.publish(verify_only=args.mode == "verify")


if __name__ == "__main__":
    main()
