"""Rebuild the P1–P5 table from verified block-run records and raw receipts."""

import argparse
import csv
import io
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import fmean

from .block_acceptance import EVIDENCE, M2, M3, NAME, PATH, RAW
from .config import ROOT
from .finalize import quality_for, validate_map
from .m2 import decode_kl
from .m2_protocol import check_command, fingerprint, raw_text, read
from .m2_summary import atomic_text, table
from .m3_search import METRICS, WORKLOADS, value
from .manifest import sha256
from .pack import verify
from .quality import _output_pair

HEADERS = ("Model", "Method", "ΔPPL", "Avg bits / compression", "Calib. set", "Inference latency / throughput", "Source")
MODEL = "Qwen2.5-1.5B-Instruct"
UNIFORM_METHOD = "Uniform Q5_K reference"
UNIFORM_CALIBRATION = "WikiText-2 raw v1 TRAIN, 20 × 512 tokens for evaluation only. Data-free quantization."
BLOCK_CALIBRATION = "WikiText-2 raw v1 TRAIN, 20 × 512 tokens for allocation scoring and in-sample evaluation. Data-free quantization."
NOMINAL = {"q4_k": 4, "q5_k": 5, "q6_k": 6, "q8_0": 8}
CSV_PATH = EVIDENCE / f"{NAME}-comparison.csv"
EVIDENCE_PATH = EVIDENCE / f"{NAME}.md"
PAPER = ROOT / "paper/draft.md"
START_TAG = "<!-- PhaseCert P1–P5 block acceptance start -->"
END_TAG = "<!-- PhaseCert P1–P5 block acceptance end -->"


def kl_args(data, path):
    reference = data["references"]["train"]
    return list(map(str, ["-m", path, "-f", ROOT / data["config"]["quality"]["train"]["path"],
                          "-c", reference["context"], "--chunks", reference["chunks"], "-t", data["config"]["threads"],
                          "-ngl", 0, "--kl-divergence-base", ROOT / reference["path"], "--kl-divergence"]))


def report_metrics(data, artifact, result, logs, verdict):
    text = "\n".join(logs)
    fp16, measured = (_output_pair(text, name)["mean"] for name in (r"Mean PPL\(base\)", r"Mean PPL\(Q\)"))
    ppl_delta = Decimal(str(measured)) - Decimal(str(fp16))
    reported_delta = _output_pair(text, r"Mean PPL\(Q\)-PPL\(base\)")["mean"]
    if abs(ppl_delta - Decimal(str(reported_delta))) > Decimal("0.000001"):
        raise ValueError("ΔPPL computed from the printed means differs from the evaluator's difference")
    counts = Counter(artifact["unit_map"].values())
    nominal = sum(NOMINAL[fmt]*count for fmt, count in counts.items()) / len(artifact["unit_map"])
    packed_bytes = artifact["total_file_bytes"]
    observations = [data["request_visits"][label]["measurement"] for label in verdict["visits"]]
    means = {f"{work}_{metric}": fmean(value(visit, work, metric) for visit in observations)
             for work in WORKLOADS for metric in METRICS}
    return {"map_id": artifact["map_sha256"], "packed_sha256": artifact["sha256"], "packed_file_bytes": packed_bytes,
            "fp16_ppl": fp16, "method_ppl": measured, "delta_ppl_derived": str(ppl_delta),
            "train_kl": result["mean_kl"]["mean"], "nominal_mean_block_bits": nominal,
            "effective_eligible_weight_bits": 8*sum(artifact["unit_bytes"].values())/data["eligible_weight_elements"],
            "fp16_to_packed_file_ratio": data["fp16_file_bytes"]/packed_bytes, **means,
            "visits": ", ".join(verdict["visits"]), "peak_commit_bytes": verdict["peak_commit_bytes"],
            "peak_commit_cap_bytes": verdict["peak_commit_cap_bytes"],
            "packed_file_cap_bytes": data["frozen_targets"]["packed_file_bytes_cap"],
            "counts": ", ".join(f"{fmt} {counts[fmt]}" for fmt in NOMINAL),
            "memory_verified": verdict["eligible"], "reasons": " / ".join(verdict["reasons"])}


def rows(data):
    args = lambda path: kl_args(data, path)
    model = ROOT / data["config"]["model"]["path"]
    verify_profiles(data)
    if sha256(model) != data["inputs"]["model_sha256"]:
        raise ValueError("Pinned FP16 model changed")
    if check := data.get("four_format_readback"):
        packed = check["pack"]
        path = Path(packed["path"])
        inventory = verify(path, model, packed["unit_map"], data["config"])
        if (sha256(path) != packed["sha256"] or len(set(check["distinct_choices"].values())) != 4
                or any(packed["unit_map"][block] != fmt for block, fmt in check["distinct_choices"].items())
                or any(packed[k] != v for k, v in inventory.items())):
            raise ValueError("Four-format diagnostic does not replay")
    reference = data["uniform_packs"]["q5_k"]
    uniform = validate_map(data, model, reference["map_sha256"], reference,
                           {"uniform-1": False, "uniform-2": True}, mode="memory")
    if uniform != data["reference_finalization"]:
        raise ValueError("Uniform finalization does not replay")
    q5, logs = uniform_quality(data)
    yield {"method": UNIFORM_METHOD, **report_metrics(data, reference, q5, logs, uniform)}
    candidates = {verdict["map_id"]: verdict for verdict in data["finalization"]}
    for label, row in data["candidates"].items():
        map_id = row["map_id"]
        artifact = data["verified_maps"].get(map_id)
        quality = data["measured_quality"].get(map_id)
        if quality is None or not candidates.get(map_id, {}).get("visits"):
            continue
        verdict = validate_map(data, model, map_id, artifact, {f"{label}-1": True, f"{label}-2": True}, mode="memory")
        if verdict != candidates[map_id]:
            raise ValueError("Candidate finalization does not replay")
        metrics, logs = quality_for(data, artifact, quality, args(artifact["path"]))
        selected = data["final_selection"] == verdict
        method = "PhaseCert block-wise, memory-verified" if selected else "PhaseCert block-wise, rejected candidate"
        yield {"method": method, **report_metrics(data, artifact, metrics, logs, verdict)}


def verify_profiles(data):
    for path, expected in data["historical_sha256"].items():
        if sha256(ROOT / path) != expected:
            raise ValueError(f"Historical artifact changed: {path}")
    for index, command in enumerate(data["commands"]):
        if read(RAW / "commands" / f"{index:06}.json") != command:
            raise ValueError(f"Raw command journal differs at {index}")
        if any(Path(arg).name in {"ref_test.kld", "wiki.test.raw"} for arg in command["argv"]):
            raise ValueError("Unexpected held-out input in the command journal")
        argv = command["argv"]
        if Path(argv[0]).name == "llama-quantize.exe" and command.get("job_key"):
            if ("--pure" not in argv or "--imatrix" in argv or argv[argv.index("--token-embedding-type")+1] != "q8_0"
                    or argv[argv.index("--output-tensor-type")+1] != "q8_0"):
                raise ValueError("Quantizer argv differs from the fixed data-free packing rule")
    profile_base = dict.fromkeys(data["config"]["units"], "q8_0")
    for label, result in data["profiles"].items():
        unit, fmt = label.split("-", 1)
        expected = {**profile_base, unit: fmt}
        if result["pack"]["unit_map"] != expected or result["pack"]["map_sha256"] != fingerprint(expected):
            raise ValueError(f"Profile {label} differs from its planned intervention")
        quality_for(data, result["pack"], result, kl_args(data, result["pack"]["path"]))
    q8 = read(M2)["quality_baseline"]
    if decode_kl(raw_text(q8)) != data["profile_baseline"]["metrics"]:
        raise ValueError("Reused Q8_0 profile baseline differs from raw output")


def uniform_quality(data):
    reference = data["uniform_packs"]["q5_k"]
    old = read(M3)
    for name in ("m2-timing-table.csv", "m2-quality-table.csv"):
        if sha256(EVIDENCE / name) != old["m2_hashes"][name]:
            raise ValueError(f"Original M2 cost table changed: {name}")
    q5 = old["measured_quality"][old["uniform_pack"]["map_sha256"]]
    command = old["commands"][q5["record"]["command_id"]]
    logs = check_command(command)
    if (command["argv"][1:] != kl_args(data, reference["path"]) or q5["pack"]["sha256"] != reference["sha256"]
            or q5["reference_sha256"] != data["inputs"]["train_reference_sha256"]
            or decode_kl(logs) != q5["metrics"]):
        raise ValueError("Reused uniform quality receipt is incompatible")
    return q5["metrics"], logs


def comparison(records, source):
    body = []
    for row in records:
        ppl = (f"{row['fp16_ppl']:.6f} → {row['method_ppl']:.6f} "
               f"({Decimal(row['delta_ppl_derived']):+.6f}, derived), WikiText-2 TRAIN")
        bits = (f"{row['nominal_mean_block_bits']:.2f} nominal block-average bits ({row['counts']}). "
                f"{row['effective_eligible_weight_bits']:.3f} effective bits/eligible weight. "
                f"{row['fp16_to_packed_file_ratio']:.3f}× smaller GGUF vs FP16")
        timing = "; ".join(f"{WORKLOADS[w]} tokens: {row[f'{w}_ttft_ms']:.1f} ms TTFT, "
                           f"{row[f'{w}_tpot_ms']:.2f} ms/token TPOT" for w in WORKLOADS)
        calibration = UNIFORM_CALIBRATION if row["method"] == UNIFORM_METHOD else BLOCK_CALIBRATION
        body.append((MODEL, row["method"], ppl, bits, calibration, timing, source(row)))
    return table(HEADERS, body)


def memory(records):
    return table(("Map", "Packed bytes", "Packed cap bytes", "Peak commit bytes", "Commit cap bytes", "Commit headroom bytes"),
                 [(r["method"], r["packed_file_bytes"], r["packed_file_cap_bytes"], r["peak_commit_bytes"],
                   r["peak_commit_cap_bytes"], r["peak_commit_cap_bytes"]-r["peak_commit_bytes"]) for r in records])


def costs(data):
    command_groups = {"Packing subprocesses": "llama-quantize.exe", "TRAIN scoring subprocesses": "llama-perplexity.exe",
                      "Timing and commit subprocesses": "llama-server.exe"}
    rows = []
    for key, exe in command_groups.items():
        commands = [c for c in data["commands"] if Path(c["argv"][0]).name == exe and c.get("job_key")]
        rows.append((key, len(commands), f"{sum(c.get('wall_seconds', 0) for c in commands):.2f}"))
    jobs = list(data["candidates"].values())
    packs = [read(path) for path in (RAW / "maps").glob("*.json")]
    rows.append(("Successful packing with immediate readback", len(packs),
                 f"{sum(p['packing_seconds'] for p in packs):.2f}"))
    rows.append(("Allocation MILP calls", len(jobs), f"{sum(row['solver_seconds'] for row in jobs):.4f}"))
    if check := data.get("four_format_readback"):
        rows.append(("Diagnostic MILP call", 1, f"{check['solver_seconds']:.4f}"))
    return table(("Operation", "Attempts or calls", "Recorded seconds"), rows)


def export(data, records):
    buffer = io.StringIO(newline="")
    fields = list(records[0])
    writer = csv.DictWriter(buffer, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    atomic_text(CSV_PATH, buffer.getvalue())
    fixed = Counter(row[0] for row in data["fixed_tensors"].values())
    fixed_types = ", ".join(f"{kind} {n}" for kind, n in sorted(fixed.items()))
    artifacts = f"[Manifest](../manifests/{NAME}.json) and [comparison CSV]({CSV_PATH.name})"
    invalid_attempts = sum(len(result["record"]["invalid_attempts"]) for result in data["profiles"].values())
    invalid_attempts += sum(len(result["invalid_attempts"]) for result in data["request_visits"].values())
    ac_losses = sum(len(state["ac_losses"]) for state in data["execution_state"])
    considered = [(label, row["solver_packed_budget"], row["map_id"][:12], row.get("diagnostic_reason", "Measured"))
                  for label, row in data["candidates"].items()]
    diagnostic = []
    if check := data.get("four_format_readback"):
        choices = ", ".join(f"{block} {fmt.upper()}" for block, fmt in check["distinct_choices"].items())
        diagnostic = ["", f"A separate synthetic-objective readback check assigned {choices}. These blocks shared one former depth group. "
                       "GGUF readback verified all 196 eligible tensors. This check has no timing or quality result."]
    lines = ["# PhaseCert P1–P5 block-wise acceptance", "", f"Run status: **{data['status']}**. P6 remains pending.", "", artifacts,
             "", "## Quantitative development comparison", "", *comparison(records, lambda r: f"[CSV]({CSV_PATH.name}) `{r['map_id'][:12]}`"),
             "", *memory(records), "",
             "Nominal bits average the format labels equally over the 28 blocks. Effective bits equal eight times the sum of encoded bytes of the 196 eligible weight tensors divided by their original scalar count. Their encoded bytes include quantization block metadata such as scales. Fixed tensors, GGUF headers and file alignment are excluded from that numerator. The file ratio divides complete FP16 GGUF bytes by complete quantized GGUF bytes, including metadata, fixed tensors and alignment. Peak commit is a separate process measurement.",
             "", f"Each verified pack has {data['eligible_tensor_count']} eligible matrices. Fixed tensor inventory is {fixed_types}, totaling {data['fixed_tensor_bytes']:,} bytes. Q8_0 covers embedding and output weights, and F32 covers norms and the remaining fixed tensors. Non-tensor GGUF bytes total {data['gguf_non_tensor_bytes']:,}.",
             *diagnostic,
             "", "ΔPPL uses the printed FP16 reference and method means at evaluator precision. KL is recorded separately in the CSV. FP16 request timing and throughput are n/r.",
             "", "## Frozen protocol and selection", "",
             "The Windows laptop ran llama.cpp b12900 on the AMD Ryzen 7 8840HS with eight CPU threads, no GPU offload, no mmap, one slot and concurrency one. The batch and microbatch were 2048 and 512. Each model used two fresh server processes. Each visit ran two warm-ups and measured each of two fixed prompts per length twice. The table averages eight requests per length across the visits. The server reset the slot before each request. Greedy generation returned 64 tokens with fixed seed and cache reuse disabled. TTFT runs from the client POST boundary to its first observed token. TPOT divides first-to-last token time by 63 intervals. Peak commit is the maximum post-exit lifetime PeakPagefileUsage, checked against the live peak after the last response. It includes model loading.",
             "", "The memory-only winner is the first mixed map whose exact GGUF and both visits pass the frozen file and commit caps. The solver had at most four attempts, with predeclared packed-budget reductions of 0, 32, 64 and 96 MiB. Uniform Q5_K applies to the 196 eligible matrices. The M3 numeric caps and development request settings were reused. Peak commit was checked through process exit for this test. Latency and TRAIN quality are measured comparisons. The historical M3 latency result remains unchanged.",
             "", *table(("Allocation attempt", "Solver packed budget", "Map ID prefix", "Outcome"), considered),
             "", "## Numerical cost", "", *costs(data), "",
             *table(("Stage", "Active wall seconds", "Logged sleep/resume events"),
                    [(name, f"{sum(w.get('wall_seconds', 0) for w in step['windows']):.2f}",
                      sum(len(w.get("sleep_events", [])) for w in step["windows"])) for name, step in data["steps"].items()]),
             "", f"One-time profiling completed {len(data['profiles'])} isolated TRAIN measurements. Uniform Q8_0 and Q5_K TRAIN evaluations were reused from M2 and M3. Request measurements are new. Active stage windows exclude pauses between resumes. Subprocess durations are components of those windows. The successful packing total already includes its subprocesses. The profiling is an offline expense on this eight-thread laptop. The bounded allocation reuses those costs.",
             "", f"The wakefulness log recorded {ac_losses} AC loss event(s). The raw receipts retain {invalid_attempts} invalid measurement attempt(s). Completed verified profiles were reused on resume.",
             "", "## Provenance and limits", "",
             "The CSV identifies map and GGUF hashes, visit labels, exact packed bytes, TRAIN metrics, and memory decisions. The manifest maps visits and TRAIN records to commands and immutable raw output under `runs/raw/p1-p5-blocks/`. M1–M3 evidence hashes are recorded under `historical_sha256`. The block-mode paired repair and probe ordering were checked with fixtures. The hardware run evaluates block allocation and memory selection. Held-out TEST quality and prompts remain sealed.", ""]
    atomic_text(EVIDENCE_PATH, "\n".join(lines))
    section = ["#### P1–P5 block-wise acceptance", "",
               "A separate development run assigns one of four formats independently to each of the 28 transformer blocks. SciPy/HiGHS solves the byte-constrained integer program. PhaseCert defines the block assignments, scores them using measured isolated TRAIN KL changes, verifies the GGUF and applies the final memory check. The legacy M3 candidate-generation and phase-guided ordering rules remain available, with block-wise pairing covered by fixtures.",
               "", *comparison(records, lambda r: f"[Acceptance evidence](../runs/evidence/{NAME}.md), `{r['map_id'][:12]}`"),
               "", *memory(records), "",
               *diagnostic,
               "Latency is the mean across two fresh CPU server visits, with eight threads, one slot, 64 generated tokens, two warm-ups per visit and eight measured requests per workload across the visits. FP16 timing is n/r. Effective weight bits include quantization block metadata for the 196 eligible matrices. The file ratio includes fixed tensors and the entire GGUF. Peak commit includes model loading. This is a development memory-acceptance result with in-sample TRAIN quality. P6 remains pending."]
    update_paper(section)


def update_paper(section):
    paper = PAPER.read_text(encoding="utf-8")
    new = "\n".join([START_TAG, *section, END_TAG])
    if START_TAG in paper:
        start, end = paper.index(START_TAG), paper.index(END_TAG) + len(END_TAG)
        paper = paper[:start] + new + paper[end:]
    else:
        paper = paper.replace("\n## 5. Conclusion", f"\n{new}\n\n## 5. Conclusion", 1)
    atomic_text(PAPER, paper)


def interrupted(data, verify_only, *, check_paper=True):
    verify_profiles(data)
    _, logs = uniform_quality(data)
    text = "\n".join(logs)
    fp16 = _output_pair(text, r"Mean PPL\(base\)")["mean"]
    q5 = _output_pair(text, r"Mean PPL\(Q\)")["mean"]
    delta = Decimal(str(q5)) - Decimal(str(fp16))
    pack = data["uniform_packs"]["q5_k"]
    bits = 8*sum(pack["unit_bytes"].values())/data["eligible_weight_elements"]
    comparison_rows = table(HEADERS, [
        (MODEL, UNIFORM_METHOD, f"{fp16:.6f} → {q5:.6f} ({delta:+.6f}, derived), WikiText-2 TRAIN",
         f"5 nominal bits across 28 blocks. {bits:.3f} effective bits/eligible weight. "
         f"{data['fp16_file_bytes']/pack['total_file_bytes']:.3f}× FP16/packed GGUF", UNIFORM_CALIBRATION,
         "n/r for this run", "M3 `measured_quality` and this run `uniform_packs.q5_k`"),
        (MODEL, "PhaseCert block-wise, selection pending", "n/r", "n/r", BLOCK_CALIBRATION, "n/r", "No accepted map")])
    progress = (f"The run checkpointed {len(data['profiles'])} isolated TRAIN profiles before Windows stopped execution. "
                f"Recorded blocker: {data['blocker']}")
    paper = ["#### P1–P5 block-wise acceptance", "", progress, "",
             *comparison_rows, "", "Peak commit is n/r for this run. The block comparison and P6 remain pending."]
    if verify_only:
        expected = "\n".join(comparison_rows)
        paths = (EVIDENCE_PATH, PAPER) if check_paper else (EVIDENCE_PATH,)
        if any(expected not in path.read_text(encoding="utf-8") for path in paths):
            raise ValueError("Interrupted comparison differs from the verified evidence")
        print(f"Verified {len(data['profiles'])} completed TRAIN profiles and the interrupted comparison.")
        return
    lines = ["# PhaseCert P1–P5 block-wise acceptance", "", progress, "", "## Partial quantitative comparison", "",
             *comparison_rows, "", "The frozen cap is "
             f"{data['frozen_targets']['peak_commit_bytes']:,} bytes of peak commit and "
             f"{data['frozen_targets']['packed_file_bytes_cap']:,} packed bytes. Peak commit is n/r for this run. "
             "The Q5_K row reuses compatible TRAIN PPL and the verified uniform pack. Effective bits include "
             "quantization block metadata for eligible matrices. The file ratio uses complete GGUFs.", "",
             "## Recorded cost", "", *costs(data), "",
             f"[Manifest](../manifests/{NAME}.json) and raw receipts under `runs/raw/{NAME}/`. "
             "P6 remains pending. Resume on AC to finish the remaining profiles and the request visits.", ""]
    atomic_text(EVIDENCE_PATH, "\n".join(lines))
    update_paper(paper)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true", help="check the saved comparison and its original manuscript table")
    modes.add_argument("--verify-evidence-only", action="store_true",
                       help="check all archived evidence without requiring its table in the current manuscript")
    args = parser.parse_args()
    verify_only = args.verify or args.verify_evidence_only
    data = read(PATH)
    if data["status"] == "blocked" and data.get("profile_baseline"):
        interrupted(data, verify_only, check_paper=args.verify)
        return
    if data["status"] not in ("complete", "no eligible mixed candidate"):
        raise SystemExit(f"Acceptance run is {data['status']}. Resume it before publishing the comparison.")
    records = list(rows(data))
    if verify_only:
        with CSV_PATH.open(encoding="utf-8", newline="") as stream:
            if list(csv.DictReader(stream)) != [{k: str(v) for k, v in row.items()} for row in records]:
                raise ValueError("Persisted comparison differs from the verified measurements")
        evidence = EVIDENCE_PATH.read_text(encoding="utf-8")
        expected_evidence = comparison(records, lambda r: f"[CSV]({CSV_PATH.name}) `{r['map_id'][:12]}`")
        expected_memory = "\n".join(memory(records))
        if "\n".join(expected_evidence) not in evidence or expected_memory not in evidence:
            raise ValueError("Archived evidence tables differ from saved records")
        if args.verify:
            paper = PAPER.read_text(encoding="utf-8")
            expected_paper = comparison(records, lambda r: f"[Acceptance evidence](../runs/evidence/{NAME}.md), `{r['map_id'][:12]}`")
            if "\n".join(expected_paper) not in paper or expected_memory not in paper:
                raise ValueError("Original comparison table is absent or differs in the current manuscript")
        print(f"Verified {len(records)} comparison rows, {len(data['profiles'])} TRAIN profiles and prior evidence hashes.")
    else:
        export(data, records)


if __name__ == "__main__":
    main()
