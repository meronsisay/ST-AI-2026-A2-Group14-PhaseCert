"""Verify finished M3 artifacts against their raw SSE and TRAIN receipts."""

import csv
import os
import re
import subprocess
import sys
from pathlib import Path

from .config import ROOT
from .finalize import validate_map
from .manifest import now, sha256, write_json
from .m2 import decode_kl
from .m2_protocol import check_command, fingerprint
from .m3_report import export
from .m3_search import acceptance, select_candidate
from .m3_stream import parse_visit


def validate(data, manifest_path, raw, *, historical=False):
    if data["status"] not in ("complete", "blocked") or data["p6"] != "pending":
        raise ValueError("M3 validation requires a finished run with P6 pending")
    preserved = {"runs/evidence/m1-foundation.md": data.get("inputs", {}).get("m1_evidence_sha256"),
                 "runs/manifests/m1-foundation.json": data.get("inputs", {}).get("m1_manifest_sha256"),
                 "runs/evidence/m2.md": data.get("m2_hashes", {}).get("evidence"),
                 "runs/manifests/m2.json": data.get("m2_hashes", {}).get("manifest")}
    if not historical:
        preserved.update({name: digest for name, digest in data["source_sha256"].items()
                           if not Path(name).name.startswith("m3")})
    for name, digest in preserved.items():
        if digest is not None and sha256(ROOT / name) != digest:
            raise ValueError(f"Prior code or evidence changed: {name}")
    if any(item.get("started_at") and not item.get("restored") for item in data["execution_state"]):
        raise ValueError("A Windows wakefulness request was not restored")
    commands = data["commands"]
    if any("ref_test.kld" in arg or "wiki.test.raw" in arg for command in commands for arg in command["argv"]):
        raise ValueError("M3 used held-out quality inputs")
    packs = {entry["path"]: entry for entry in data.get("verified_maps", {}).values()}
    if data.get("uniform_pack"):
        pack = data["uniform_pack"]
        packs[pack["path"]] = pack
    for path, pack in packs.items():
        if (fingerprint(pack["unit_map"]) != pack["map_sha256"] or sha256(path) != pack["sha256"]
                or Path(path).stat().st_size != pack["total_file_bytes"]):
            raise ValueError(f"Verified map differs from its GGUF: {path}")
    for label, receipt in data.get("request_visits", {}).items():
        command = commands[receipt["command_id"]]
        parsed = parse_visit(command, packs[command["argv"][2]], data["frozen_prompt_token_ids"])
        if parsed != receipt["measurement"]:
            raise ValueError(f"Raw SSE result differs from saved visit {label}")
    for map_id, result in data.get("measured_quality", {}).items():
        command = commands[result["record"]["command_id"]]
        if decode_kl(check_command(command)) != result["metrics"] or fingerprint(result["pack"]["unit_map"]) != map_id:
            raise ValueError(f"Raw TRAIN KL differs from saved result {map_id}")
    if data.get("comparison"):
        settings = data["predeclared_rules"]
        for arm, history in data["arms"].items():
            if len(history) != data["effective_candidate_budget"]:
                raise ValueError(f"Logical budget mismatch for {arm}")
            for index, row in enumerate(history):
                expected = select_candidate(data["candidate_pool"], history[:index], arm, data["scenario"]["driver"],
                    data["effective_candidate_budget"], settings["decode_probes"])
                if expected != (row["candidate"], row["role"], row["ordering_signal"]):
                    raise ValueError(f"Candidate ordering does not replay for {arm}/{index+1}")
                result = data["request_visits"][row["timing"]["visit_label"]]["measurement"]
                if historical:
                    reasons = acceptance(result, row["measured_train_kl"], data["frozen_targets"],
                                         row["matched_size"], row["repeatability_flags"])
                else:
                    reasons = next(verdict["reasons"] for verdict in data["finalization"]
                                   if verdict["map_id"] == row["candidate"]["map_id"])
                if reasons != row["pass_reasons"] or row["pass"] != (not reasons):
                    raise ValueError(f"Acceptance does not replay for {arm}/{index+1}")
    if historical:
        print(f"Replayed historical M3 raw evidence for {len(packs)} GGUFs and "
              f"{len(data.get('request_visits', {}))} visits. Eligibility was not republished.")
        return
    from .block_report import kl_args
    model = ROOT / data["config"]["model"]["path"]
    for verdict in data["finalization"]:
        map_id = verdict["map_id"]
        packed = data["verified_maps"][map_id]
        matched = data["starting_allocation"]["pack"]["total_file_bytes"] if data["scenario"]["driver"] else None
        expected = validate_map(data, model, map_id, packed, dict.fromkeys(verdict["visits"], True),
                                mode="repair", quality_args=lambda path: kl_args(data, path), match_bytes=matched)
        if expected != verdict:
            raise ValueError(f"Final handoff validation does not replay for {map_id}")
    git = ["git", "-c", f"safe.directory={ROOT.as_posix()}"]
    env = {**os.environ, "GIT_CONFIG_COUNT": "0", "GIT_CONFIG_NOSYSTEM": "1"}
    checks = {"tests": [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
              "git_status": [*git, "status", "--short", "--branch", "--untracked-files=all"],
              "git_diff_check": [*git, "diff", "--check"]}
    logs = {}
    for label, argv in checks.items():
        run = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, check=False)
        path = raw / f"final-{label}.txt"
        path.write_bytes(run.stdout+run.stderr)
        if run.returncode:
            raise RuntimeError(f"{label} failed. See {path}")
        logs[label] = {"argv": argv, "path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path)}
    tests_log = (ROOT / logs["tests"]["path"]).read_text(encoding="utf-8")
    tests = int(re.search(r"Ran (\d+) tests?", tests_log).group(1))
    data["post_run_validation"] = {"request_receipts": len(data.get("request_visits", {})),
                                   "train_kl_receipts": len(data.get("measured_quality", {})), "tests_passed": tests,
                                   "unchanged_prior_artifacts": True, "checks": logs, "verified_at": now()}
    outputs = export(data)
    with outputs[0].open(encoding="utf-8", newline="") as stream:
        if sum(1 for _ in csv.DictReader(stream)) != sum(len(rows) for rows in data.get("arms", {}).values()):
            raise ValueError("Candidate CSV has the wrong number of logical evaluations")
    whitespace = [*outputs, *Path(__file__).parent.glob("m3*.py"), ROOT / "tests/test_m3.py", ROOT / "paper/draft.md"]
    for path in whitespace:
        content = path.read_text(encoding="utf-8")
        if not content.endswith("\n") or any(line.rstrip() != line for line in content.splitlines()):
            raise ValueError(f"Whitespace check failed for {path}")
    summary = [*outputs, ROOT / "paper/draft.md"]
    before = [sha256(path) for path in summary]
    export(data)
    if [sha256(path) for path in summary] != before:
        raise ValueError("M3 evidence regeneration is not byte-identical")
    write_json(manifest_path, data)
    print(f"M3 verified {len(packs)} GGUFs, {len(data.get('request_visits', {}))} SSE visits, "
          f"{len(data.get('measured_quality', {}))} TRAIN KL receipts and {tests} tests.")
