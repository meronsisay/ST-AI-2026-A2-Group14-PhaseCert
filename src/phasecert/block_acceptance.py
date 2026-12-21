"""Run the block-wise P1–P5 acceptance test on the pinned Windows development setup."""

import argparse
import shutil
from math import prod
from pathlib import Path
from time import perf_counter, sleep
from uuid import uuid4

from filelock import FileLock
from gguf import GGUFReader

from .config import CONFIG, ROOT, load_config
from .finalize import publish, quality_for, scope_for, validate_map
from .m2 import Runner, decode_kl
from .m2_protocol import Journal, check_command, fingerprint, raw_text, read, verify_inputs
from .m2_windows import Awake
from .m3_search import file_bytes, initial_map, predicted_kl
from .m3_stream import MEASUREMENT, RequestRuntime, measure
from .manifest import Manifest, now, sha256, write_json
from .pack import _inventory, pack, tensor_units, verify
from .quality import _output_pair
from .runtime import Runtime

NAME = "p1-p5-blocks"
RAW = ROOT / "runs/raw" / NAME
PATH = ROOT / "runs/manifests" / f"{NAME}.json"
PROTOCOL = ROOT / "configs" / f"{NAME}.json"
EVIDENCE = ROOT / "runs/evidence"
M2 = ROOT / "runs/manifests/m2.json"
M3 = ROOT / "runs/manifests/m3.json"


def protocol():
    settings = read(PROTOCOL)
    targets = settings["targets"]
    if (settings["selection_mode"] != "memory" or settings["reference_format"] != "q5_k"
            or settings["quality_profile_base_format"] != "q8_0"
            or settings["candidate_budget"] != len(settings["packed_budget_reductions_bytes"])
            or settings["required_visits_per_map"] != 2 or targets["commit_observation"] != "post_exit_lifetime_max"
            or settings["packed_budget_reductions_bytes"][0] != 0
            or sorted(set(settings["packed_budget_reductions_bytes"])) != settings["packed_budget_reductions_bytes"]):
        raise ValueError("Invalid block acceptance protocol")
    return settings


class BlockJournal(Journal):
    def __init__(self, config, settings):
        self.receipts, self.results = RAW / "commands", RAW / "records"
        self.guard = self.job_key = None
        for directory in (self.receipts, self.results):
            directory.mkdir(parents=True, exist_ok=True)
        previous = read(PATH) if PATH.is_file() else None
        if previous is not None:
            if (previous["config"], previous["plan"], previous["request_protocol"], previous["frozen_targets"]) != (
                    config, settings, MEASUREMENT, settings["targets"]):
                raise ValueError("Frozen block checkpoint configuration or measurement protocol changed")
            previous["commands"] = [read(path) for path in sorted(self.receipts.glob("*.json"))]
            # Manifest.__init__ saves immediately. Only the finalizer may restore eligibility.
            if (selection := previous.get("final_selection")) is not None:
                previous["previous_selection"] = {key: value for key, value in selection.items() if key != "eligible"}
            previous.update(status="resume verification pending", final_selection=None, finalization=[],
                            candidate_map_ids_for_protocol_freeze=[])
            previous.pop("reference_finalization", None)
        Manifest.__init__(self, NAME, config, raw_root=RAW, previous=previous)
        self.data.setdefault("selection_run_id", uuid4().hex)
        self.data.update(plan=settings, frozen_targets=settings["targets"], request_protocol=MEASUREMENT, p6="pending")
        self.save()


def verify_history(journal):
    m2, m3 = read(M2), read(M3)
    paths = ["runs/manifests/m1-foundation.json", "runs/evidence/m1-foundation.md",
             "runs/manifests/m2.json", "runs/evidence/m2.md", "runs/manifests/m3.json", "runs/evidence/m3.md"]
    hashes = {path: sha256(ROOT / path) for path in paths}
    prior = [m3["inputs"]["m1_manifest_sha256"], m3["inputs"]["m1_evidence_sha256"],
             m3["m2_hashes"]["manifest"], m3["m2_hashes"]["evidence"]]
    targets = journal.data["frozen_targets"]
    cap_fields = ("packed_file_bytes_cap", "peak_commit_bytes")
    if ([hashes[path] for path in paths[:4]] != prior or m2["inputs"] != journal.data["inputs"]
            or m3["inputs"] != journal.data["inputs"] or m3["request_protocol"] != MEASUREMENT
            or any(m3["frozen_targets"][key] != targets[key] for key in cap_fields)
            or any(item["status"] != "complete" or item["p6"] != "pending" for item in (m2, m3))):
        raise ValueError("Original M1–M3 evidence, inputs, protocol or memory caps differ")
    if journal.data.get("historical_sha256", hashes) != hashes:
        raise ValueError("Historical evidence changed during block acceptance")
    journal.data["historical_sha256"] = hashes
    journal.save()
    return m2, m3


class BlockExperiment(Runner):
    def __init__(self, journal, runtime, m1, model, m2, m3):
        super().__init__(journal, runtime, m1, model)
        self.m2, self.m3 = m2, m3
        for name in ("verified_maps", "request_visits", "profiles", "candidates", "uniform_packs", "measured_quality"):
            self.data.setdefault(name, {})

    def classify(self, packed, unit_map, path):
        return self.bytes_by_category({**packed, "unit_map": unit_map, "path": str(path),
                                      "map_sha256": fingerprint(unit_map)})

    def uniform_packs(self):
        names = tensor_units(self.config)
        original = _inventory(self.model)
        reader = GGUFReader(self.model)
        home = reader.fields[f"{self.config['model']['metadata']['architecture']}.block_count"]
        if (int(home.parts[home.data[0]][0]) != len(self.config["units"])
                or not set(names) <= original.keys()):
            raise ValueError("FP16 block count or eligible matrix inventory differs from the block config")
        for fmt in self.config["formats"]:
            units = self.base(fmt)
            historical = self.m1["foundation"]["packing"][fmt]
            path = self.runtime.verify_input(historical)
            inventory = verify(path, self.model, units, self.config)
            result = self.classify({**inventory, "sha256": historical["sha256"]}, units, path)
            self.data["uniform_packs"][fmt] = result
        records = self.data["uniform_packs"]
        self.encoded = {unit: {fmt: records[fmt]["unit_bytes"][unit] for fmt in self.config["formats"]}
                        for unit in self.config["units"]}
        ref = records["q5_k"]
        self.fixed, self.overhead = ref["fixed_tensor_bytes"], ref["gguf_non_tensor_bytes"]
        all_fixed = {fmt: {name: (kind, size, list(shape)) for name, (kind, size, shape) in _inventory(p["path"]).items()
                           if name not in names} for fmt, p in records.items()}
        if (any(value != all_fixed["q5_k"] for value in all_fixed.values())
                or any(item["gguf_non_tensor_bytes"] != self.overhead for item in records.values())
                or ref["total_file_bytes"] != self.data["frozen_targets"]["packed_file_bytes_cap"]):
            raise ValueError("M1 uniform blocks disagree on fixed tensors, overhead or the frozen cap")
        self.data.update(encoded_block_bytes=self.encoded, fixed_tensors=all_fixed["q5_k"],
                         fixed_tensor_bytes=self.fixed, gguf_non_tensor_bytes=self.overhead,
                         eligible_weight_elements=sum(prod(original[name][2]) for name in names),
                         eligible_tensor_count=len(names), fp16_file_bytes=self.model.stat().st_size)
        self.journal.save()

    def verify_pack(self, packed):
        path = self.runtime.verify_input(packed)
        if self.classify({**verify(path, self.model, packed["unit_map"], self.config), "sha256": packed["sha256"]},
                         packed["unit_map"], path) != {k: v for k, v in packed.items() if k != "packing_seconds"}:
            raise ValueError("Saved block pack differs from GGUF readback")

    def temporary_pack(self, label, units, *, allow_size_mismatch=False):
        self.journal.guard.check()
        key = fingerprint(units)
        raw = self.journal.raw
        path = raw / "models" / f"{key}.gguf"
        receipt = raw / "maps" / f"{key}.json"
        if receipt.is_file() and path.is_file():
            packed = read(receipt)
            self.verify_pack(packed)
            return packed
        if shutil.disk_usage(raw).free < 3*self.model.stat().st_size:
            raise RuntimeError("Insufficient free disk space for block packing")
        self.announce(f"Packing {label}")
        start = perf_counter()
        with self.journal.job(f"pack-{key}"):
            packed = pack(units, path, runtime=self.runtime, cache_enabled=False)
        packed.pop("cache_hit")
        packed.update(unit_map=units, packing_seconds=perf_counter()-start)
        packed = self.bytes_by_category(packed)
        expected = file_bytes(units, self.encoded, self.fixed, self.overhead)
        if ((not allow_size_mismatch and packed["total_file_bytes"] != expected)
                or packed["fixed_tensor_bytes"] != self.fixed) or any(
                packed["unit_bytes"][name] != self.encoded[name][fmt] for name, fmt in units.items()):
            raise ValueError("Actual mixed GGUF bytes differ from the uniform-derived accounting")
        names = tensor_units(self.config)
        fixed = {name: (kind, size, list(shape)) for name, (kind, size, shape) in _inventory(path).items() if name not in names}
        if fixed != self.data["fixed_tensors"]:
            raise ValueError("A mixed pack changed the verified fixed tensor inventory")
        if receipt.exists() and read(receipt)["sha256"] != packed["sha256"]:
            raise ValueError("Rebuilt GGUF differs from its earlier pack receipt")
        write_json(receipt, packed)
        return packed

    def uniform_quality(self, fmt):
        packed = self.data["uniform_packs"][fmt]
        if fmt == "q8_0":
            historical = self.m2["quality_baseline"]
            if (historical["argv"][1:] != self.kl_args(packed["path"]) or historical["pack"]["sha256"] != packed["sha256"]
                    or historical["reference_sha256"] != self.inputs["train_reference_sha256"]):
                raise ValueError("Q8_0 baseline is incompatible with the block profiling protocol")
            logs = raw_text(historical)
        else:
            earlier = self.m3["measured_quality"]
            historical = earlier[self.m3["uniform_pack"]["map_sha256"]]
            command = self.m3["commands"][historical["record"]["command_id"]]
            if (command["argv"][1:] != self.kl_args(packed["path"]) or historical["pack"]["sha256"] != packed["sha256"]
                    or historical["reference_sha256"] != self.inputs["train_reference_sha256"]):
                raise ValueError("Q5_K comparison quality is incompatible with the block protocol")
            logs = check_command(command)
        metrics = decode_kl(logs)
        if metrics != historical["metrics"]:
            raise ValueError("Uniform TRAIN metrics do not match their original raw receipt")
        return {"metrics": metrics, "ppl_fp16": _output_pair("\n".join(logs), r"Mean PPL\(base\)"),
                "source": f"{fmt}: {'M2 quality_baseline' if fmt == 'q8_0' else 'M3 measured_quality / uniform_pack'}",
                "reference_sha256": self.inputs["train_reference_sha256"]}

    def profile(self):
        baseline = self.uniform_quality("q8_0")
        self.data["profile_baseline"] = baseline
        self.data["uniform_train_quality"] = self.uniform_quality("q5_k")
        self.journal.save()
        base = self.base("q8_0")
        for unit in base:
            for fmt in self.config["formats"][:-1]:
                label = f"{unit}-{fmt}"
                units = {**base, unit: fmt}
                key = fingerprint(units)
                result = self.data["profiles"].get(label)
                if result is None:
                    packed = self.temporary_pack(label, units)
                    result = self.measure_quality(label, packed)
                    self.data["profiles"][label] = result
                    self.journal.save()
                packed = result["pack"]
                if packed["unit_map"] != units:
                    raise ValueError(f"Profile checkpoint map differs for {label}")
                quality_for(self.data, packed, result, self.kl_args(packed["path"]))
                validated = (RAW / "models" / f"{key}.gguf").resolve()
                if (validated != Path(packed["path"]).resolve() or validated.parent != (RAW / "models").resolve()):
                    raise ValueError("Disposable profile path escaped the run model directory")
                for attempt in range(10):
                    try:
                        validated.unlink(missing_ok=True)
                        break
                    except PermissionError:
                        if attempt == 9:
                            raise
                        sleep(0.05 * (attempt + 1))

    def loss_table(self):
        baseline = self.data["profile_baseline"]["metrics"]["mean_kl"]["mean"]
        base = self.base("q8_0")
        loss = {}
        for unit in self.config["units"]:
            loss[unit] = {"q8_0": 0.0}
            for fmt in self.config["formats"][:-1]:
                result = self.data["profiles"][f"{unit}-{fmt}"]
                expected = {**base, unit: fmt}
                if result["pack"]["unit_map"] != expected or result["pack"]["map_sha256"] != fingerprint(expected):
                    raise ValueError(f"The saved loss profile does not isolate {unit} → {fmt}")
                metrics, _ = quality_for(self.data, result["pack"], result, self.kl_args(result["pack"]["path"]))
                loss[unit][fmt] = metrics["mean_kl"]["mean"] - baseline
        return loss, baseline

    def ensure_visits(self, packed, prefix, *, uniform=False):
        for index in (1, 2):
            label = f"{prefix}-{index}"
            prompts = None if uniform and index == 1 else self.data["frozen_prompt_token_ids"]
            self.journal.guard.check()
            self.runtime.verify_input(packed)
            self.announce(f"Streaming {label}")
            result = measure(self.runtime, packed, label, prompts, scope=scope_for(self.data))
            self.data["request_visits"][label] = result
            if prompts is None:
                self.data["frozen_prompt_token_ids"] = result["measurement"]["prompt_ids"]
                if self.data["frozen_prompt_token_ids"] != self.m3["frozen_prompt_token_ids"]:
                    raise ValueError("Development prompt token IDs differ from M3")
            self.journal.save()

    def run(self):
        self.uniform_packs()
        with self.stage("block_profiles") as pending:
            if pending:
                self.profile()
        loss, baseline = self.loss_table()
        with self.stage("uniform_requests") as pending:
            if pending:
                self.ensure_visits(self.data["uniform_packs"]["q5_k"], "uniform", uniform=True)
        for index, reduction in enumerate(self.data["plan"]["packed_budget_reductions_bytes"]):
            label = f"candidate-{index}"
            with self.stage(label) as pending:
                if pending:
                    self.candidate(label, reduction, loss, baseline)
            chosen = self.finalize()
            if chosen is not None:
                return chosen
        return None

    def candidate(self, label, reduction, loss, baseline):
        row = self.data["candidates"].get(label)
        if row is None:
            start = perf_counter()
            cap = self.data["frozen_targets"]["packed_file_bytes_cap"] - reduction
            units = initial_map(loss, self.encoded, self.fixed, self.overhead, cap, self.config["formats"])
            row = {"map_id": fingerprint(units), "unit_map": units, "solver_seconds": perf_counter()-start,
                   "solver_packed_budget": cap, "estimated_train_kl": predicted_kl(units, loss, baseline)}
            self.data["candidates"][label] = row
            self.journal.save()
        formats = set(row["unit_map"].values())
        if len(formats) == 1:
            row["diagnostic_reason"] = "The allocated map is uniform. The proposed mixed selection requires multiple formats."
            self.data["verified_maps"][row["map_id"]] = self.data["uniform_packs"][next(iter(formats))]
            self.journal.save()
            return
        packed = self.temporary_pack(label, row["unit_map"])
        self.data["verified_maps"][row["map_id"]] = packed
        self.journal.save()
        self.ensure_visits(packed, label)
        result = self.measure_quality(label, packed)
        self.data["measured_quality"][row["map_id"]] = result
        self.journal.save()

    def readback_check(self):
        """Exercise independent choices on the hardware without adding a comparison model."""
        with self.stage("four_format_readback") as pending:
            if not pending:
                return
            desired = self.base("q4_k")
            probes = {f"blk.{index}": fmt for index, fmt in enumerate(self.config["formats"])}
            desired.update(probes)
            objective = {unit: {fmt: int(fmt != preferred) for fmt in self.config["formats"]}
                         for unit, preferred in desired.items()}
            budget = self.data["frozen_targets"]["packed_file_bytes_cap"]
            start = perf_counter()
            selected = initial_map(objective, self.encoded, self.fixed, self.overhead, budget, self.config["formats"])
            solver_seconds = perf_counter() - start
            if selected != desired:
                raise ValueError("Four-format diagnostic did not choose independently preferred blocks")
            packed = self.temporary_pack("four-format-readback", selected)
            self.data["four_format_readback"] = {"pack": packed, "distinct_choices": probes,
                                                 "solver_seconds": solver_seconds,
                                                 "purpose": "Synthetic objective for capability readback only"}
            self.journal.save()

    def finalize(self):
        reference = self.data["uniform_packs"]["q5_k"]
        try:
            self.data["reference_finalization"] = validate_map(
                self.data, self.model, reference["map_sha256"], reference, {"uniform-1": False, "uniform-2": True}, mode="memory")
        except (OSError, KeyError, IndexError, TypeError, ValueError, RuntimeError) as error:
            self.data["reference_finalization"] = {"eligible": False, "reasons": [str(error)]}
        candidates = [(row["map_id"], self.data["verified_maps"].get(row["map_id"], {}),
                       {f"{label}-{index}": True for index in (1, 2)}, None)
                      for label, row in self.data["candidates"].items() if not row.get("diagnostic_reason")]
        return publish(self.data, self.journal.save, self.model, candidates, mode="memory")


def execute():
    config, settings = load_config(ROOT / "configs/phasecert.blocks.json"), protocol()
    journal = BlockJournal(config, settings)
    awake = journal.guard = Awake()
    data = journal.data
    if (previous_blocker := data.pop("blocker", None)) is not None:
        windows = [window for stage in data["steps"].values() for window in stage["windows"]
                   if window.get("error") == previous_blocker]
        finished = max((window["finished_at"] for window in windows), default=data.get("finished_at"))
        data.setdefault("interruptions", []).append({"finished_at": finished, "reason": previous_blocker})
    data.update(status="running", final_selection=None, candidate_map_ids_for_protocol_freeze=[])
    data.setdefault("execution_state", []).append(awake.record)
    journal.save()
    try:
        with awake:
            pinned = load_config(CONFIG)
            changed_fields = [key for key, value in pinned.items() if key != "units" and config[key] != value]
            if changed_fields:
                raise ValueError(f"Block configuration changed the pinned fields {changed_fields}")
            original = Runtime(pinned, journal)
            m1, model = verify_inputs(original)
            m2, m3 = verify_history(journal)
            if "llama-server.exe" not in data["inputs"]["runtime_binaries"]:
                raise ValueError("The streaming server is missing from the pinned release")
            runtime = RequestRuntime(config, journal)
            runtime.capabilities = original.capabilities
            runner = BlockExperiment(journal, runtime, m1, model, m2, m3)
            chosen = runner.run()
            if chosen and len(set(data["verified_maps"][chosen["map_id"]]["unit_map"].values())) < 3:
                runner.readback_check()
            data["status"] = "complete" if chosen else "no eligible mixed candidate"
        return 0 if chosen else 2
    except (Exception, KeyboardInterrupt) as error:
        data.update(status="blocked", blocker=str(error) or type(error).__name__)
        print(f"Block acceptance stopped: {data['blocker']}", flush=True)
        return 2
    finally:
        data["finished_at"] = now()
        journal.save()


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RAW / "runner.lock"), timeout=0):
        return execute()


if __name__ == "__main__":
    raise SystemExit(main())
