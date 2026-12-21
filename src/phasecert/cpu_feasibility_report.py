"""Verify feasibility receipts and render the saved descriptive results."""

import argparse
import json
from pathlib import Path

from filelock import FileLock

from . import ram_pilot as pilot
from .config import ROOT
from .cpu_activation import choose
from .cpu_feasibility import PATH, RAW, REPEATS
from .cpu_quality import INPUTS, parse_choice, parse_ppl
from .cpu_repair_smoke import decision, proposal_plan
from .m2_protocol import check_command, read
from .m2_summary import atomic_text, table
from .manifest import sha256
from .pack import verify as readback

REPORT = ROOT / "runs/evidence/cpu-feasibility.md"


def receipt_command(data, index):
    command = data["commands"][index]
    if command != read(RAW / "commands" / f"{index:06}.json"):
        raise ValueError(f"Manifest and raw command {index} differ")
    return command


def verify(data):
    prior = read(pilot.PATH)
    for path, digest in data["plan"]["pilot_sha256"].items():
        if sha256(ROOT/path) != digest:
            raise ValueError(f"Prior pilot artifact changed: {path}")
    if data["archived_signoff_sha256"] != sha256(pilot.SIGNOFF) or prior["artifacts"] != data["pilot_artifacts"]:
        raise ValueError("Saved source or pilot provenance differs")
    repeat_commands = []
    for label, model in REPEATS:
        if label in data["visits"]:
            visit = data["visits"][label]
            if visit["gguf_sha256"] != prior["artifacts"][model]["sha256"]:
                raise ValueError(f"Repeat {label} used a different model")
            repeat_commands.append(visit["command_ids"][0])
    if repeat_commands != sorted(set(repeat_commands)):
        raise ValueError("Fresh-process repeats did not follow the frozen order")
    packed = {item["sha256"]: item for item in prior["artifacts"].values()}
    if "activation_pack" in data:
        control = data["activation_pack"]
        packed[control["sha256"]] = control
        artifact = data["activation_calibration"]["imatrix"]["measurement"]
        if sha256(ROOT/artifact["path"]) != artifact["sha256"]:
            raise ValueError("Activation statistics differ from the saved receipt")
        expected = choose(data["activation_scores"], data["plan"]["activation_counts"]["q4_k"])
        if (control["unit_map"] != expected or any(control[key] != value for key, value in readback(
                Path(control["path"]), Path(prior["artifacts"]["fp16"]["path"]), expected, data["config"]).items())):
            raise ValueError("Activation allocation or tensor readback did not replay")
    verified = set()
    for label, visit in data["visits"].items():
        identity = packed[visit["gguf_sha256"]]
        path = Path(visit["gguf_path"])
        if (str(path) != identity["path"] or path.stat().st_size != identity["total_file_bytes"] or
                (path not in verified and sha256(path) != identity["sha256"])):
            raise ValueError(f"Saved model differs for {label}")
        verified.add(path)
        commands = [receipt_command(data, i) for i in visit["command_ids"]]
        saved = visit.get("receipt")
        if saved:
            parsed = pilot.visit_result(commands[-1], identity, data["frozen_prompt_token_ids"])
            if saved["sleep_events"] or saved["measurement"] != parsed or any(visit[key] != value for key, value in parsed.items()):
                raise ValueError(f"Saved memory/timing result differs for {label}")
    if data.get("repair_smoke", {}).get("status") == "complete":
        frozen = proposal_plan(read(pilot.SIGNOFF), data["pilot_artifacts"])
        if data["repair_smoke_plan"] != frozen:
            raise ValueError("Repair smoke plan differs from the pinned inputs")
        for arm in data["repair_smoke"]["arms"].values():
            for attempt in arm["search_visits"]:
                observed = data["visits"][attempt["visit"]]
                accepted, reason = decision(observed, frozen["cap_bytes"])
                if (attempt["verifier_rejected"], attempt["rejection_reason"], attempt["outcome"]) != (not accepted, reason, observed["status"]):
                    raise ValueError("Hard screen verdict does not replay from the raw visit")
            label = arm["deployment_visit"]
            status = "no eligible output" if label is None else data["visits"][label]["status"]
            if status != arm["deployment_status"]:
                raise ValueError("Independent smoke deployment outcome differs from the saved visit")
    if "heldout_inputs" not in data:
        return
    if sha256(INPUTS) != data["heldout_inputs"]["sha256"]:
        raise ValueError("Held-out protocol or manifest changed")
    for task, spec in read(INPUTS)["datasets"].items():
        if "error" in spec:
            continue
        for field in ("path", "source"):
            expected = spec["sha256" if field == "path" else "source_sha256"]
            if sha256(ROOT/spec[field]) != expected:
                raise ValueError(f"Held-out {task} file changed")
        ids = None
        if "items" not in spec:
            token = next(row for row in reversed(data["commands"]) if f"heldout-tokenize-{task}.stdout" in row["stdout"])
            out, _ = check_command(receipt_command(data, token["command_id"]))
            ids = json.loads(out.strip())
        for name in ("phasecert", "q5_k"):
            result = data.get("heldout_quality", {}).get(task, {}).get(name)
            if result:
                command = receipt_command(data, result["command_id"])
                out, err = check_command(command)
                parsed = parse_choice(out, spec["items"]) if "items" in spec else parse_ppl(out + "\n" + err, ids)
                if parsed != result["measurement"] or Path(command["argv"][2]) != Path(prior["artifacts"][name]["path"]):
                    raise ValueError(f"Held-out result failed replay for {task}/{name}")


def memory_rows(data):
    visits = []
    for label, row in data["visits"].items():
        result = [data["commands"][i] for i in row["command_ids"]]
        launches = data["launch_conditions"][label]
        heads = [str(point["available_physical_bytes"]) for point in launches]
        numbers = [row.get(field) for field in ("peak_working_set_bytes", "peak_commit_bytes", "working_set_headroom_bytes")]
        resident, commit, headroom = (f"{value:,}" if value is not None else "n/r" for value in numbers)
        if (value := row.get("peak_working_set_bytes")) is not None:
            resident += f" ({value/pilot.MB:.2f} MB)"
        workloads = [row.get("workloads", {}).get(w, {}) for w in pilot.WORKLOADS]
        timings = [" / ".join(f"{m[key]:.2f}" for key in ("ttft_ms", "tpot_ms", "decode_tokens_per_second")) if m else "n/r"
                   for m in workloads]
        visits.append((label, ", ".join(heads), resident, commit, headroom, *timings,
                       row["status"], ", ".join(str(c["command_id"]) for c in result),
                       f"{sum(c.get('wall_seconds', 0) for c in result):.2f}"))
    return visits


def quality_rows(data):
    for task, methods in data.get("heldout_quality", {}).items():
        for name in ("phasecert", "q5_k"):
            current = methods.get(name)
            if not current:
                yield (task, name, "n/r", "n/r", "n/r")
                continue
            score = current["measurement"]
            value = (f"{score['ppl']:.4f} PPL" if "ppl" in score else f"{score['correct']}/{len(score['items'])} correct")
            command = data["commands"][current["command_id"]]
            yield (task, name, value, current["command_id"], f"{command['wall_seconds']:.2f}")


def backend_result():
    path = RAW / "quant-backend/receipt.json"
    if not path.exists():
        return "CPU GPTQ/AWQ smoke evidence unavailable."
    result = read(path)
    failures = []
    for step in result["steps"]:
        for key in ("stdout", "stderr"):
            if sha256(ROOT/step[key]) != step[f"{key}_sha256"]:
                raise ValueError(f"Quantized backend log differs at {step['label']}")
        if step.get("exit_code") != 0:
            log = (ROOT/step["stderr"]).read_text(encoding="utf-8", errors="replace")
            tail = [line.strip() for line in log.splitlines() if line.strip()]
            cause = step.get("error") or (tail[-1] if tail else "see saved logs")
            if "timed out after" in cause:
                cause = f"timed out at the {step['timeout_seconds']} s limit"
            failures.append(f"{step['label']} ({cause})")
    recovery = path.parent / "recovery/fetch.json"
    if recovery.is_file():
        attempted = read(recovery)
        if attempted["status"] == "blocked":
            failures.append(f"Ranged recovery ({attempted['reason']})")
    errors = "\n" + "\n".join(f"- {item}" for item in failures) if failures else ""
    if result["status"] != "complete":
        return f"{result.get('blocker', result['status'])}.{errors}"
    step = result["steps"][-1]
    output = (ROOT/step["stdout"]).read_text(encoding="utf-8")
    decoded = json.loads(output[output.rindex('{\n  "status"'):])
    kernels = ", ".join(decoded["kernel_classes"])
    return (f"{decoded['repo']} at `{decoded['revision']}` generated {len(decoded['generated_tokens'])} tokens on CPU "
            f"with `{decoded['backend']}` and `{kernels}`. Setup and raw smoke evidence is in `runs/raw/cpu-feasibility/quant-backend/receipt.json`."
            f"{errors}")


def render(data):
    stages = [(stage, row["status"], f"{row.get('wall_seconds', 0):.2f}", row.get("reason", ""))
              for stage, attempts in data["stages"].items() for row in attempts]
    lines = ["# PhaseCert CPU benchmark feasibility", "",
             "The original pilot is preserved. The exploratory cap is 1,600,000,000 working-set bytes. "
             "Commit is a separate Windows lifetime counter. Passing or exceeding the cap is classified after exit.",
             "Each visit uses the pilot's CPU-only llama-server b12900 protocol, with eight threads and two 128-token and "
             "two 1,024-token prompts. Each prompt is measured twice after two full warm-ups per visit. Decode is 64 tokens.",
             "Initial repeat order is Q5_K, PhaseCert, PhaseCert, Q5_K. Each listed command points to a raw JSON receipt "
             "under `runs/raw/cpu-feasibility/commands/`, with hashes and the full paths of argv, stdout, stderr and SSE data.", "",
             *table(("Visit", "Available RAM at launch (B)", "Peak working set (B)", "Peak commit (B)", "Headroom (B)",
                     "128 TTFT / TPOT / tok/s", "1,024 TTFT / TPOT / tok/s", "Outcome", "Command IDs", "Server s"), memory_rows(data)),
             "", "## Held-out feasibility subsets", "",
             "WikiText-2 raw v1 validation and C4 English validation score four 512-token chunks each. Perplexity "
             "uses 255 targets per chunk. PIQA, HellaSwag and ARC-Easy use six validation items per task and zero examples. "
             "The native llama.cpp backend compares mean suffix-token likelihood and reports per-item correctness via cumulative accuracy. "
             "Expected IDs, revisions, files and task protocols are in `runs/raw/cpu-feasibility/heldout/inputs.json`.", "",
             *table(("Task", "Model", "Subset result", "Command ID", "Scoring s"), list(quality_rows(data))), "",
             "## Activation sensitivity", ""]
    if "activation_pack" in data:
        item = data["activation_pack"]
        lines += [f"Map `{item['map_sha256'][:12]}` has six Q4_K and 22 Q5_K blocks. It changed {item['blocks_changed']} blocks "
                  f"and its file has {item['total_file_bytes']:,} bytes ({item['size_delta_bytes']:+,} bytes relative to PhaseCert). "
                  "Activation scoring is diagonal, using verified TRAIN token IDs, and the GGUF pack uses data-free rounding."]
    lines += ["", "## CPU GPTQ/AWQ smoke", "", backend_result(), "", "## Memory-repair smoke", ""]
    for arm, result in data.get("repair_smoke", {}).get("arms", {}).items():
        lines.append(f"- **{arm}** considered {', '.join(result['considered'])}, returned {result['returned']}, "
                     f"and recorded independent deployment status {result.get('deployment_status', 'pending')}.")
    lines += ["", "## Stage time", "", *table(("Stage", "Status", "Wall s", "Reason"), stages), ""]
    lines += ["## Seed-level study", "",
              "Use the independent calibration draw as the paired unit. Build the calibration logits and score table "
              "for each draw. The pinned runtime, input definitions, encoded sizes, uniform packs, and identical data-free "
              "GGUFs can be reused. Key deterministic evaluation by exact artifact hash and identical task inputs. "
              "Run independent deployment checks on both arms' outputs in the same seed block.",
              "Use paired Wilcoxon on fresh deployment headroom for pairs with both numeric measurements. "
              "Use signed headroom differences for Win/Tie/Loss with a declared practical tie band, and exact McNemar "
              "for pairs with classifiable OOM outcomes. Report exclusions and no-output outcomes over all seed pairs. "
              "The one smoke pair and the repeated requests are descriptive.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="check the generated report without writing")
    args = parser.parse_args()
    with FileLock(str(RAW/"runner.lock"), timeout=0):
        data = read(PATH)
        verify(data)
        result = render(data)
        if args.verify:
            if result != REPORT.read_text(encoding="utf-8"):
                raise ValueError("Evidence report differs from the verified data")
        else:
            atomic_text(REPORT, result)
    print(f"Verified {len(data['visits'])} visit records and all saved quality results in {REPORT.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
