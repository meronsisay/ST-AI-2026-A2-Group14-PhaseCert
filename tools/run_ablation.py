"""Run one count-matched format-average development control and save independent receipts."""

from collections import Counter
from decimal import Decimal
from pathlib import Path
from shutil import disk_usage
from statistics import fmean
from time import perf_counter
from uuid import uuid4

import numpy as np
from filelock import FileLock
from gguf import GGUFReader
from scipy.optimize import Bounds, LinearConstraint, milp

from phasecert.block_acceptance import BlockExperiment, verify_history
from phasecert.block_report import verify_profiles
from phasecert.config import ROOT, load_config
from phasecert.finalize import quality_for, validate_map
from phasecert.m2_protocol import Journal, fingerprint, read, verify_inputs
from phasecert.m2_windows import Awake
from phasecert.m3_search import file_bytes, initial_map, value
from phasecert.m3_stream import MEASUREMENT, RequestRuntime
from phasecert.manifest import Manifest, now, sha256
from phasecert.pack import pack, tensor_units, verify
from phasecert.quality import _output_pair
from phasecert.runtime import Runtime

NAME = "p1-p5-block-kl-ablation"
RAW = ROOT / "runs/raw" / NAME
PATH = ROOT / "runs/manifests" / f"{NAME}.json"
SOURCE = ROOT / "runs/manifests/p1-p5-blocks.json"


class AblationJournal(Journal):
    def __init__(self, config, plan):
        self.receipts, self.results = RAW / "commands", RAW / "records"
        self.guard = self.job_key = None
        for path in (self.receipts, self.results):
            path.mkdir(parents=True, exist_ok=True)
        previous = read(PATH) if PATH.is_file() else None
        if previous is not None:
            if previous["plan"] != plan or previous["config"] != config:
                raise ValueError("Saved ablation plan or pinned configuration differs")
            previous["commands"] = [read(path) for path in sorted(self.receipts.glob("*.json"))]
            previous.update(status="resume verification pending", control_finalization=None)
        Manifest.__init__(self, NAME, config, raw_root=RAW, previous=previous)
        self.data.setdefault("selection_run_id", uuid4().hex)
        self.data.update(plan=plan, frozen_targets=plan["memory_targets"], request_protocol=MEASUREMENT, p6="pending")
        self.save()


def count_matched_map(averages, encoded, fixed, overhead, budget, formats, counts):
    blocks = sorted(encoded)
    variables = [(block, fmt) for block in blocks for fmt in formats]
    ordinal = {block: i for i, block in enumerate(blocks, 1)}
    rank = {fmt: i for i, fmt in enumerate(formats)}
    scale = len(blocks)**2 * len(formats) + 1
    objective = [round(averages[fmt]*1_000_000)*scale + ordinal[block]*rank[fmt] for block, fmt in variables]
    matrix = [[int(owner == block) for owner, _ in variables] for block in blocks]
    matrix += [[int(choice == fmt) for _, choice in variables] for fmt in formats]
    matrix += [[encoded[block][fmt] for block, fmt in variables]]
    equalities = [1]*len(blocks) + [counts[fmt] for fmt in formats]
    result = milp(objective, integrality=np.ones(len(variables)), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix, [*equalities, -np.inf], [*equalities, budget-fixed-overhead]),
                  options={"mip_rel_gap": 0.0})
    if not result.success:
        raise RuntimeError(f"Matched-count HiGHS solve failed: {result.message}")
    assigned = {block: fmt for (block, fmt), val in zip(variables, result.x) if val > 0.5}
    if (set(assigned) != set(blocks) or sum(result.x > 0.5) != len(blocks)
            or any(Counter(assigned.values())[f] != counts[f] for f in formats)
            or file_bytes(assigned, encoded, fixed, overhead) > budget):
        raise ValueError("The solve returned an invalid control map")
    return assigned


def equal_fixed_tensors(source, control, config):
    eligible = tensor_units(config)
    inventories = [{t.name: t for t in GGUFReader(path).tensors if t.name not in eligible} for path in (source, control)]
    if inventories[0].keys() != inventories[1].keys():
        raise ValueError("Fixed tensor names differ")
    for name, a in inventories[0].items():
        b = inventories[1][name]
        if a.tensor_type != b.tensor_type or tuple(a.shape) != tuple(b.shape) or a.n_bytes != b.n_bytes:
            raise ValueError(f"Fixed tensor inventory differs: {name}")
        x, y = memoryview(a.data.ravel(order="K")).cast("B"), memoryview(b.data.ravel(order="K")).cast("B")
        step = 8 * 1024**2
        if any(x[i:i+step].tobytes() != y[i:i+step].tobytes() for i in range(0, len(x), step)):
            raise ValueError(f"Fixed tensor payload differs: {name}")
    return len(inventories[0])


def experiment(journal, source, config, plan):
    data = journal.data
    verify_profiles(source)
    original = Runtime(load_config(), journal)
    m1, model = verify_inputs(original)
    m2, m3 = verify_history(journal)
    if data["inputs"] != source["inputs"] or data["references"]["train"] != source["references"]["train"]:
        raise ValueError("Ablation inputs differ from signed-off provenance")
    runtime = RequestRuntime(config, journal)
    runtime.capabilities = original.capabilities
    runner = BlockExperiment(journal, runtime, m1, m2, m3, model)
    data["frozen_prompt_token_ids"] = source["frozen_prompt_token_ids"]
    selected = source["final_selection"]["map_id"]
    control_source = source["verified_maps"][selected]
    source_path = runtime.verify_input(control_source)
    if any(control_source[k] != v for k, v in verify(source_path, model, control_source["unit_map"], config).items()):
        raise ValueError("Signed-off GGUF readback differs from its manifest")
    source_verdict = validate_map(source, model, selected, control_source,
                                  dict.fromkeys(source["final_selection"]["visits"], True), mode="memory")
    if source_verdict != source["final_selection"] or not source_verdict["eligible"]:
        raise ValueError("Signed-off memory result did not replay")
    source_quality = source["measured_quality"][selected]
    quality_for(source, control_source, source_quality, runner.kl_args(control_source["path"]))
    data["signed_off_row"] = {"map_id": selected, "pack": control_source, "memory": source_verdict,
                              "quality": source_quality["metrics"], "train_command_id": source_quality["record"]["command_id"]}
    baseline = source["profile_baseline"]["metrics"]["mean_kl"]["mean"]
    encoded, fixed, overhead = (source[k] for k in ("encoded_block_bytes", "fixed_tensor_bytes", "gguf_non_tensor_bytes"))
    loss = {block: {fmt: (0 if fmt == "q8_0" else
                         source["profiles"][f"{block}-{fmt}"]["metrics"]["mean_kl"]["mean"]-baseline)
                    for fmt in config["formats"]} for block in sorted(encoded)}
    averages = {fmt: fmean(row[fmt] for row in loss.values()) for fmt in config["formats"]}
    with runner.stage("allocation") as pending:
        if pending:
            if initial_map(loss, encoded, fixed, overhead, plan["solver_budget_bytes"], config["formats"]) != control_source["unit_map"]:
                raise ValueError("Signed-off block-specific solve did not replay")
            tick = perf_counter()
            assigned = count_matched_map(averages, encoded, fixed, overhead, plan["solver_budget_bytes"],
                                         config["formats"], plan["format_counts"])
            data["control_assignment"] = {"map_id": fingerprint(assigned), "unit_map": assigned, "mean_delta_kl_by_format": averages,
                                          "seconds": perf_counter()-tick,
                                          "blocks_changed": sum(fmt != control_source["unit_map"][u] for u, fmt in assigned.items()),
                                          "predicted_file_bytes": file_bytes(assigned, encoded, fixed, overhead)}
            journal.save()
    assignment = data["control_assignment"]
    if assignment["map_id"] == selected:
        data.update(status="same map", control_pack=control_source, control_finalization=source_verdict,
                    control_train_quality=source_quality["metrics"], new_request_visits=0)
        return
    with runner.stage("pack") as pending:
        if pending:
            if disk_usage(RAW).free < 3*model.stat().st_size:
                raise RuntimeError("Insufficient workspace disk for a verified control GGUF")
            with journal.job(f"pack-{assignment['map_id']}"):
                packed = pack(assignment["unit_map"], RAW/"models"/f"{assignment['map_id']}.gguf",
                              runtime=runtime, cache_enabled=False)
            packed.update(unit_map=assignment["unit_map"], fixed_tensors_equal=equal_fixed_tensors(source_path, packed["path"], config))
            actual = packed["total_file_bytes"]
            if actual>plan["solver_budget_bytes"] or actual>plan["memory_targets"]["packed_file_bytes_cap"]:
                raise ValueError("Verified control exceeds the frozen solver or deployment file budget")
            data["control_pack"] = packed
            data["realized_file_difference_bytes"] = actual - control_source["total_file_bytes"]
            journal.save()
    packed = data["control_pack"]
    with runner.stage("development_requests") as pending:
        if pending:
            runner.ensure_visits(packed, "format-average")
    with runner.stage("train_quality") as pending:
        if pending:
            data["control_train_quality"] = runner.measure_quality("format-average", packed)
            journal.save()
    labels = {"format-average-1": True, "format-average-2": True}
    verdict = validate_map(data, model, assignment["map_id"], packed, labels, mode="memory")
    metrics, logs = quality_for(data, packed, data["control_train_quality"], runner.kl_args(packed["path"]))
    fp16 = _output_pair("\n".join(logs), r"Mean PPL\(base\)")["mean"]
    request_means = {work: {metric: fmean(value(data["request_visits"][label]["measurement"], work, metric) for label in labels)
                           for metric in ("ttft_ms", "tpot_ms")} for work in ("short", "long")}
    data.update(status="complete" if verdict["eligible"] else "complete; exceeded memory cap",
                control_finalization=verdict, fp16_ppl=fp16, new_request_visits=2, request_means=request_means,
                delta_ppl_from_printed_means=str(Decimal(str(metrics["ppl_q"]["mean"]))-Decimal(str(fp16))))


def main():
    source = read(SOURCE)
    config = load_config(ROOT/"configs/phasecert.blocks.json")
    selected = source["candidates"]["candidate-1"]
    if source["status"] != "complete" or source["p6"] != "pending" or config != source["config"]:
        raise ValueError("Missing compatible signed-off development baseline")
    if selected["map_id"] != source["final_selection"]["map_id"]:
        raise ValueError("Signed-off result differs from the prespecified candidate-1 baseline")
    plan = {"objective": "replace every block-format KL delta with the unweighted mean of that format over all blocks",
            "tie_break": "original integer-scaled objective and rank-weighted lexically sorted block position; no block KL",
            "design": "one fresh control map; impose the signed-off format counts as equalities and keep the original reduced budget",
            "format_counts": {fmt: Counter(selected["unit_map"].values())[fmt] for fmt in config["formats"]},
            "solver_budget_bytes": selected["solver_packed_budget"], "memory_targets": source["frozen_targets"],
            "request_visits_per_new_map": 2, "quality_split": "train", "source_manifest": SOURCE.relative_to(ROOT).as_posix(),
            "source_manifest_sha256": sha256(SOURCE), "runner_sha256": sha256(__file__)}
    RAW.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RAW/"runner.lock"), timeout=0):
        journal = AblationJournal(config, plan)
        awake = journal.guard = Awake()
        data = journal.data
        data.update(status="running", control_finalization=None)
        data.pop("blocker", None)
        data.setdefault("execution_state", []).append(awake.record)
        journal.save()
        print(f"Frozen matched-count plan saved to {PATH}", flush=True)
        try:
            with awake:
                experiment(journal, source, config, plan)
                awake.check()
            return 0
        except (Exception, KeyboardInterrupt) as error:
            data.update(status="blocked", blocker=str(error) or type(error).__name__)
            print(f"Ablation blocked: {data['blocker']}", flush=True)
            return 2
        finally:
            data["finished_at"] = now()
            journal.save()


if __name__ == "__main__":
    raise SystemExit(main())
