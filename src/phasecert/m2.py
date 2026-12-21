"""Run PhaseCert M2 in order, regenerating summaries from verified records."""

import argparse
import os
import random
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter, sleep

from filelock import FileLock

from .config import ROOT, load_config
from .manifest import now, sha256, write_json
from .m2_protocol import (MANIFEST, PHASES, PROMPTS, PROTOCOL, RAW, Journal, M2Runtime,
                          bench_args, check_command, fingerprint, parse_bench, raw_text, read,
                          verified_command, verify_inputs)
from .m2_windows import Awake, sleep_events
from .pack import pack, verify
from .quality import _output_pair, _validate_ref, kl


def decode_kl(logs):
    text = "\n".join(logs)
    return {"mean_kl": _output_pair(text, r"Mean\s+KLD"), "ppl_q": _output_pair(text, r"Mean PPL\(Q\)"),
            "same_top_p_percent": _output_pair(text, r"Same top p", percent=True)}


class Runner:
    def __init__(self, journal, runtime, m1, model):
        self.journal, self.runtime, self.m1, self.model = journal, runtime, m1, model
        self.data = journal.data
        self.config = runtime.config
        self.inputs = self.data["inputs"]
        self.data.setdefault("packs_m2", {})
        self.data.setdefault("visits", {})
        self.data.setdefault("gates_m2", {})

    def announce(self, message):
        print(f"[{now()}] {message}", flush=True)

    @contextmanager
    def stage(self, name):
        stage = self.data["steps"].setdefault(name, {"state": "pending", "windows": []})
        if stage["state"] == "complete":
            yield False
            return
        self.journal.guard.check()
        self.announce(name)
        start = perf_counter()
        window = {"started_at": now(), "state": "running"}
        stage["state"] = "running"
        stage["windows"].append(window)
        self.journal.save()
        try:
            yield True
            self.journal.guard.check()
            window["state"] = stage["state"] = "complete"
        except BaseException as error:
            window.update(state="interrupted", error=str(error))
            stage["state"] = "interrupted"
            raise
        finally:
            window.update(finished_at=now(), wall_seconds=perf_counter()-start)
            self.journal.save()
            try:
                window["sleep_events"] = sleep_events(window["started_at"], window["finished_at"])
            except Exception as error:
                window["event_query_error"] = str(error)
                if stage["state"] == "complete":
                    stage["state"] = "interrupted"
                    raise
            finally:
                self.journal.save()

    def base(self, fmt):
        return dict.fromkeys(self.config["units"], fmt)

    def m1_pack(self, label):
        unit_map = self.m1["unit_maps"][label]
        record = self.m1["foundation"]["packing"][label]
        path = self.runtime.verify_input(record)
        inventory = verify(path, self.model, unit_map, self.config)
        if any(record[key] != inventory[key] for key in inventory):
            raise ValueError(f"M1 GGUF inventory changed for {label}")
        packed = {**inventory, "path": str(path), "sha256": record["sha256"], "unit_map": unit_map,
                  "map_sha256": fingerprint(unit_map), "origin": "M1", "created_by_m2": False}
        self.data["packs_m2"][label] = packed
        self.journal.save()
        return packed

    def visit(self, label, packed, stage):
        self.journal.guard.check()
        path = self.runtime.verify_input(packed)
        self.announce(f"Timing {label}")
        visit = self.data["visits"].setdefault(label, {"stage": stage, "packed_sha256": packed["sha256"],
                                                       "map_sha256": packed["map_sha256"], "phases": {}})
        for prompt in PROMPTS:
            for phase in PHASES:
                args = bench_args(path, prompt, phase)
                identity = {"kind": "timing", "visit": label, "inputs": self.inputs,
                            "model": packed["sha256"], "map": packed["map_sha256"],
                            "protocol": PROTOCOL, "phase": phase, "prompt": prompt}
                key = fingerprint(identity)

                def parse(command):
                    if command["argv"][1:] != list(map(str, args)):
                        raise ValueError("Benchmark receipt arguments differ from phase identity")
                    return parse_bench(command, prompt, phase, packed, self.inputs["runtime_commit"])

                def execute():
                    tag = "pp" if phase == PHASES[0] else "tg"
                    self.runtime.run_benchmark(args, f"{label}-{tag}{prompt}")

                record = verified_command(self.runtime, key, execute, parse, timing=True)
                visit["phases"].setdefault(str(prompt), {})[phase] = record
                self.journal.save()
        return visit

    @staticmethod
    def memory_gate(controls):
        issues = []
        affected = set()
        diagnostics = {}
        for prompt in PROMPTS:
            for phase in PHASES:
                rows = [(fmt, visit["phases"][str(prompt)][phase]["measurement"]) for fmt, visit in controls.items()]
                gaps = [result["peak_commit_minus_file_bytes"] for _, result in rows]
                diagnostics[f"{prompt}/{phase}"] = {"min_bytes": min(gaps), "max_bytes": max(gaps),
                                                       "spread_bytes": max(gaps)-min(gaps)}
                for fmt, result in rows:
                    if result["peak_commit_minus_file_bytes"] < 0:
                        affected.add(fmt)
                        issues.append(f"{prompt}/{phase}: {fmt} peak commit below file size")
                for (left, a), (right, b) in zip(rows, rows[1:]):
                    if a["file_bytes"] >= b["file_bytes"] or a["peak_commit_bytes"] >= b["peak_commit_bytes"]:
                        affected.update([left, right])
                        issues.append(f"{prompt}/{phase}: file bytes or peak commit do not increase from {left} to {right}")
        return {"passes": not issues, "issues": issues, "affected": sorted(affected), "diagnostics": diagnostics}

    def stage0(self):
        with self.stage("stage0_measurement") as pending:
            if not pending:
                return
            packs = {fmt: self.m1_pack(fmt) for fmt in self.config["formats"]}
            mixed = {seed: self.m1_pack(f"mixed-seed-{seed}") for seed in (0, 1)}
            control_names = {fmt: f"s0-uniform-{fmt}" for fmt in packs}
            controls = {fmt: self.visit(control_names[fmt], packed, 0) for fmt, packed in packs.items()}
            initial = self.memory_gate(controls)
            report = {"initial": initial, "final": initial, "control_visits": control_names}
            self.data["gates_m2"]["memory"] = report
            self.journal.save()
            if not initial["passes"]:
                self.runtime.recheck_memory()
                for fmt in initial["affected"]:
                    control_names[fmt] = f"s0-recheck-{fmt}"
                    controls[fmt] = self.visit(control_names[fmt], packs[fmt], 0)
                report["final"] = self.memory_gate(controls)
                self.journal.save()
                if not report["final"]["passes"]:
                    raise RuntimeError(f"Measurement gate unresolved: {report['final']['issues']}")
            visits = []
            for visit_no, seed in enumerate((0, 1, 0, 1), 1):
                name = f"s0-mixed-{visit_no}-seed-{seed}"
                result = self.visit(name, mixed[seed], 0)
                visits.append({"visit": name, "seed": seed,
                               "decode_1024": result["phases"]["1024"][PHASES[1]]["measurement"]["mean"]})
            difference = [visits[i+1]["decode_1024"] - visits[i]["decode_1024"] for i in (0, 2)]
            unit_changes = [{"unit": unit, "seed0": fmt, "seed1": mixed[1]["unit_map"][unit]}
                            for unit, fmt in mixed[0]["unit_map"].items() if fmt != mixed[1]["unit_map"][unit]]
            self.data["gates_m2"]["anomaly"] = {"visits": visits, "seed1_minus_seed0_ms_per_token": difference,
                                                   "reproduces": all(value > 0 for value in difference),
                                                   "unit_differences": unit_changes}
            self.journal.save()

    def train_check(self, *, rehash=False):
        self.journal.guard.check()
        source = self.config["quality"]["train"]
        raw = self.runtime.verify_input(source)
        ref = self.data["references"]["train"]
        path = self.runtime.verify_input(ref)
        if rehash and (sha256(raw) != source["sha256"] or sha256(path) != ref["sha256"]):
            raise ValueError("TRAIN data or reference SHA256 differs at a batch boundary")
        _validate_ref(path, ref["context"], ref["vocab"], ref["chunks"])

    def stage_capacity(self, name, wanted):
        disk = shutil.disk_usage(self.model.parent)
        reserve = self.model.stat().st_size
        capacity = min(wanted, (disk.free-reserve)//reserve)
        entry = {"checked_at": now(), "free_bytes": disk.free, "per_gguf_upper_budget_bytes": reserve,
                 "reserve_bytes": reserve, "capacity": capacity, "wanted": wanted}
        self.data.setdefault("disk_checks", {}).setdefault(name, []).append(entry)
        self.journal.save()
        if capacity < 1:
            raise RuntimeError("Insufficient disk space for one M2 temporary GGUF plus reserve")
        return capacity

    def temporary_pack(self, label, unit_map):
        self.journal.guard.check()
        config = self.config
        # The M1 packer uses this cache key. Packing straight to that path uses one copy.
        identity = {"unit_map": unit_map, "units": config["units"], "packing": config["packing"],
                    "model": config["model"]["sha256"], "runtime": config["runtime"]["sha256"],
                    "threads": config["threads"]}
        key = fingerprint(identity)
        path = ROOT / "models/.phasecert-cache" / f"{key}.gguf"
        receipt_path = RAW / "packs" / f"{key}.json"
        if receipt_path.exists():
            receipt = read(receipt_path)
            if receipt["identity"] != identity or Path(receipt["path"]) != path:
                raise ValueError("M2 pack receipt differs from its cache identity")
        else:
            receipt = {"identity": identity, "path": str(path), "created_by_m2": not path.exists(), "started_at": now()}
            write_json(receipt_path, receipt)
        if "pack" in receipt and path.exists():
            built = receipt["pack"]
            self.runtime.verify_input(built)
        else:
            if not path.exists() and shutil.disk_usage(path.parent).free < 2*self.model.stat().st_size:
                raise RuntimeError("Insufficient disk space to pack the next M2 GGUF")
            if not path.exists():
                self.announce(f"Packing {label}")
            with self.journal.job(f"pack-{key}"):
                inventory = pack(unit_map, path, runtime=self.runtime)
            built = {**inventory, "path": str(path), "unit_map": unit_map, "map_sha256": fingerprint(unit_map),
                     "created_by_m2": receipt["created_by_m2"], "origin": "M2 cache",
                     "pack_receipt": receipt_path.relative_to(ROOT).as_posix()}
            if "pack" in receipt and receipt["pack"]["sha256"] != built["sha256"]:
                raise ValueError("Rebuilt M2 GGUF differs from the verified pack SHA256")
            receipt.update(pack=built, verified_at=now())
            write_json(receipt_path, receipt)
        self.data["packs_m2"][label] = built
        self.journal.save()
        return built

    def cleanup(self, label, packed, records):
        if not packed["created_by_m2"]:
            return
        path = Path(packed["path"])
        receipt = read(ROOT / packed["pack_receipt"])
        if (path.resolve().parent != (ROOT / "models/.phasecert-cache").resolve()
                or path.suffix != ".gguf" or not receipt["created_by_m2"] or receipt["pack"] != packed):
            raise ValueError(f"Refusing cleanup outside verified M2 ownership: {path}")
        if not records:
            raise ValueError("A verified measurement is required before M2 pack cleanup")
        for record in records:
            if self.journal.saved(record["key"]) != record:
                raise ValueError("Cleanup attempted without a durable measurement checkpoint")
            raw_text(self.data["commands"][record["command_id"]])
        if path.exists():
            self.runtime.verify_input(packed)
            for index in range(10):
                try:
                    path.unlink()
                    break
                except PermissionError:
                    if index == 9:
                        raise
                    sleep(0.025*(index+1))
        cleanup = {"path": str(path), "sha256": packed["sha256"], "removed_by": "M2",
                   "measurements": [record["key"] for record in records], "at": now()}
        write_json(RAW / "cleanup" / f"{label.replace('@','-')}.json", cleanup)
        self.data.setdefault("cleanup", {})[label] = cleanup
        self.journal.save()

    @staticmethod
    def visit_records(visit):
        return [row for phases in visit["phases"].values() for row in phases.values()]

    def complete_visit(self, label):
        visit = self.data["visits"].get(label, {})
        records = self.visit_records({"phases": visit.get("phases", {})})
        if len(records) != len(PROMPTS)*len(PHASES):
            return False
        for record in records:
            if self.journal.saved(record["key"]) != record:
                raise ValueError(f"Completed visit has an inconsistent checkpoint: {label}")
            check_command(self.data["commands"][record["command_id"]])
        return True

    def timing_batch(self, stage, entries, base):
        batch = {"visits": [entry["visit"] for entry in entries], "packing_started_at": now(),
                 "train_reference_sha256": self.data["references"]["train"]["sha256"]}
        self.data.setdefault("timing_batches", {}).setdefault(str(stage), []).append(batch)
        self.journal.save()
        self.train_check(rehash=True)
        packed = {}
        for entry in entries:
            label = entry["visit"]
            if entry["kind"] != "base" and not self.complete_visit(label):
                packed[label] = self.temporary_pack(label, entry["unit_map"])
        self.train_check(rehash=True)
        batch.update(packing_finished_at=now(), timing_started_at=now())
        self.journal.save()
        # Every pack in this batch is closed and verified before timing begins.
        for entry in entries:
            label = entry["visit"]
            if not self.complete_visit(label):
                self.visit(label, base if entry["kind"] == "base" else packed[label], stage)
        batch["timing_finished_at"] = now()
        self.journal.save()
        for entry in entries:
            label = entry["visit"]
            if entry["kind"] == "base" or entry.get("retain_for_quality"):
                continue
            if label not in self.data.get("cleanup", {}):
                self.cleanup(label, self.data["packs_m2"][label], self.visit_records(self.data["visits"][label]))
        batch["cleanup_finished_at"] = now()
        self.journal.save()

    def stage1(self):
        with self.stage("stage1_timing_costs") as pending:
            if not pending:
                return
            order = [(matrix, fmt) for matrix in self.config["matrix_types"] for fmt in self.config["formats"][1:]]
            random.Random(0).shuffle(order)
            base = self.base("q4_k")
            variants = []
            for matrix, fmt in order:
                units = [unit for unit in base if self.config["units"][unit]["matrix"] == matrix]
                variants.append({"visit": f"s1-{matrix}-{fmt}", "kind": "variant", "format": fmt,
                                 "units": units, "unit_map": {**base, **dict.fromkeys(units, fmt)}})
            controls = [{"visit": f"s1-base-{position}", "kind": "base"} for position in ("start", "middle", "end")]
            plan = [controls[0], *variants[:10], controls[1], *variants[10:], controls[2]]
            if "timing_plan" in self.data and self.data["timing_plan"] != plan:
                raise ValueError("Stage 1 plan differs from the checkpoint")
            self.data["timing_plan"] = plan
            capacity = self.stage_capacity("stage1", len(plan))
            q4 = self.m1_pack("q4_k")
            for start in range(0, len(plan), capacity):
                self.timing_batch(1, plan[start:start+capacity], q4)

    def stage2(self):
        with self.stage("stage2_timing_additivity") as pending:
            if not pending:
                return
            if self.data["steps"]["stage1_timing_costs"]["state"] != "complete":
                raise ValueError("Timing additivity requires the complete Stage 1 cost table")
            plan = []
            for seed in range(10, 20):
                rng = random.Random(seed)
                unit_map = {unit: rng.choice(self.config["formats"]) for unit in self.config["units"]}
                plan.append({"visit": f"s2-seed-{seed}", "seed": seed, "kind": "random", "unit_map": unit_map,
                             "retain_for_quality": seed <= 12})
            self.data["additivity_plan"] = plan
            capacity = self.stage_capacity("stage2", len(plan))
            for start in range(0, len(plan), capacity):
                self.timing_batch(2, plan[start:start+capacity], None)

    def bytes_by_category(self, packed):
        return {**packed, "fixed_tensor_bytes": packed["tensor_bytes"]-sum(packed["unit_bytes"].values()),
                "gguf_non_tensor_bytes": packed["total_file_bytes"]-packed["tensor_bytes"]}

    def kl_args(self, path):
        ref = self.data["references"]["train"]
        return list(map(str, ["-m", path, "-f", ROOT / self.config["quality"]["train"]["path"], "-c", ref["context"],
                              "--chunks", ref["chunks"], "-t", 8, "-ngl", 0, "--kl-divergence-base", ROOT / ref["path"],
                              "--kl-divergence"]))

    def quality_base(self):
        packed = self.m1_pack("q8_0")
        try:
            previous = self.m1["foundation"]["quality"]["q8_0"]
            if previous["reference_sha256"] != self.data["references"]["train"]["sha256"] or previous["path"] != packed["path"]:
                raise ValueError("M1 Q8_0 quality baseline differs from the verified inputs")
            argv = self.kl_args(packed["path"])
            command = next(c for c in self.m1["commands"] if c["argv"][1:] == argv and c.get("exit_code") == 0)
            raw_hashes = {field: sha256(ROOT / command[field]) for field in ("stdout", "stderr")}
            metrics = decode_kl(raw_text({**command, "raw_sha256": raw_hashes}))
            if any(previous[key] != value for key, value in metrics.items()):
                raise ValueError("M1 Q8_0 quality summary differs from its raw output")
        except (KeyError, StopIteration, OSError, ValueError, RuntimeError) as error:
            reason = str(error) or type(error).__name__
            return {**self.measure_quality("s3-q8-baseline", packed), "provenance": "M2 measured TRAIN Q8_0",
                    "m1_baseline_reuse_issue": reason}
        return {"metrics": metrics, "pack": self.bytes_by_category(packed), "reference_sha256": previous["reference_sha256"],
                "provenance": "M1 verified TRAIN Q8_0", "argv": command["argv"], "raw_sha256": raw_hashes,
                "stdout": command["stdout"], "stderr": command["stderr"]}

    def measure_quality(self, name, packed):
        self.train_check()
        args = self.kl_args(packed["path"])
        key = fingerprint({"kind": "TRAIN KL", "inputs": self.inputs, "map": packed["map_sha256"],
                           "pack_sha256": packed["sha256"], "args": args})

        def parse(command):
            if command["argv"][1:] != args:
                raise ValueError("KL receipt arguments differ from the verified TRAIN protocol")
            return decode_kl(check_command(command))

        def execute():
            if not Path(packed["path"]).exists():
                self.temporary_pack(name, packed["unit_map"])
            self.runtime.verify_input(packed)
            try:
                kl(packed["path"], "train", runtime=self.runtime)
            except RuntimeError:
                # The receipt distinguishes incomplete/invalid output from a valid saved evaluator result.
                if not self.journal.prior(key):
                    raise

        self.announce(f"TRAIN KL {name}")
        measurement = verified_command(self.runtime, key, execute, parse)
        return {"metrics": measurement["measurement"], "pack": self.bytes_by_category(packed),
                "reference_sha256": self.data["references"]["train"]["sha256"], "record": measurement}

    def quality_profile(self, name, packed):
        result = self.measure_quality(name, packed)
        baseline = self.data["quality_baseline"]["pack"]
        if result["pack"]["fixed_tensor_bytes"] != baseline["fixed_tensor_bytes"]:
            raise ValueError("A quality candidate changed fixed tensor payload bytes")
        return result

    def stage3(self):
        with self.stage("stage3_quality_costs") as pending:
            if not pending:
                return
            self.stage_capacity("stage3", 1)
            self.train_check()
            quality_base = self.quality_base()
            self.data["quality_baseline"] = quality_base
            profiles = self.data.setdefault("quality_profiles", {})
            checks = self.data.setdefault("quality_validation", {})
            base = self.base("q8_0")
            for unit in base:
                for fmt in ("q4_k", "q5_k", "q6_k"):
                    label = f"s3-{unit}-{fmt}"
                    if label in profiles and label in self.data.get("cleanup", {}):
                        continue
                    packed = self.data["packs_m2"].get(label) or self.temporary_pack(label, {**base, unit: fmt})
                    result = self.quality_profile(label, packed)
                    # All units except the isolated change must preserve baseline payload bytes.
                    if any(size != quality_base["pack"]["unit_bytes"][other]
                           for other, size in packed["unit_bytes"].items() if other != unit):
                        raise ValueError(f"Isolated quality pack changed unrelated unit bytes: {label}")
                    profiles[label] = result
                    self.journal.save()
                    self.cleanup(label, packed, [result["record"]])
            for seed in (10, 11, 12):
                label = f"s2-seed-{seed}"
                if str(seed) in checks and label in self.data.get("cleanup", {}):
                    continue
                packed = self.data["packs_m2"][label]
                result = self.quality_profile(label, packed)
                checks[str(seed)] = result
                self.journal.save()
                self.cleanup(label, packed, [result["record"], *self.visit_records(self.data["visits"][label])])

    def stage4(self):
        with self.stage("stage4_evidence") as pending:
            if not pending:
                return
            from .m2_summary import export
            root_text = ROOT.as_posix()
            env = {**os.environ, "GIT_CONFIG_COUNT": "0", "GIT_CONFIG_NOSYSTEM": "1"}
            checks = {"tests": [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                      "git_status": ["git", "-c", f"safe.directory={root_text}", "status", "--short", "--branch", "--untracked-files=all"],
                      "git_diff_check": ["git", "-c", f"safe.directory={root_text}", "diff", "--check"]}
            records = self.data.setdefault("final_checks", {})
            for name, argv in checks.items():
                start = perf_counter()
                result = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, check=False)
                out = RAW / f"stage4-{name}.txt"
                out.write_bytes(result.stdout+result.stderr)
                records[name] = {"argv": argv, "output": out.relative_to(ROOT).as_posix(), "sha256": sha256(out),
                                 "exit_code": result.returncode, "wall_seconds": perf_counter()-start}
                self.journal.save()
                if result.returncode:
                    raise RuntimeError(f"Stage 4 {name} failed. See {out}")
            outputs = export(self.data)
            generated = [*outputs, *Path(__file__).parent.glob("m2*.py"), ROOT / "tests/test_m2.py"]
            for path in generated:
                content = path.read_text(encoding="utf-8")
                if not content.endswith("\n") or any(line.rstrip() != line for line in content.splitlines()):
                    raise RuntimeError(f"Whitespace check failed for {path}")
            hashes = {path.relative_to(ROOT).as_posix(): sha256(path) for path in outputs}
            if hashes != {path.relative_to(ROOT).as_posix(): sha256(path) for path in export(self.data)}:
                raise RuntimeError("Regenerated M2 evidence differs from the saved records")
            preserved = {name: digest for name, digest in self.data["source_sha256"].items()
                         if not Path(name).name.startswith("m2")}
            if any(sha256(ROOT / name) != digest for name, digest in preserved.items()):
                raise ValueError("A pre-existing source file changed during M2")
            records.update(whitespace="pass", deterministic_regeneration="pass", pre_existing_sources_unchanged=True)
            self.journal.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, choices=range(5), default=4)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RAW / "runner.lock"), timeout=0):
        return run(args)


def run(args):
    if args.summarize:
        from .m2_summary import export
        export(read(MANIFEST))
        return 0
    config = load_config()
    journal = Journal(config)
    runtime = M2Runtime(config, journal)
    awake = Awake()
    journal.guard = awake
    data = journal.data
    data.update(status="running", runner_pid=os.getpid(), p6="pending")
    if os.environ.get("PHASECERT_M2_OPERATOR_APPS_CLOSED") == "1":
        data["operator_confirmed_other_apps_closed"] = True
    data.pop("blocker", None)
    data.setdefault("execution_state", []).append(awake.record)
    journal.save()
    try:
        with awake:
            m1, model = verify_inputs(runtime)
            runner = Runner(journal, runtime, m1, model)
            runner.stage0()
            from .m2_summary import export
            export(data)
            journal.save()
            for stage in range(1, args.through+1):
                getattr(runner, f"stage{stage}")()
                export(data)
                journal.save()
        data["status"] = "complete" if args.through == 4 else f"stage {args.through} complete"
        return 0
    except (Exception, KeyboardInterrupt) as error:
        data.update(status="blocked", blocker=str(error) or type(error).__name__)
        print(f"M2 stopped: {data['blocker']}", file=sys.stderr, flush=True)
        return 2
    finally:
        data["finished_at"] = now()
        journal.save()
        try:
            from .m2_summary import export
        except ModuleNotFoundError as error:
            if error.name != "phasecert.m2_summary":
                raise
        else:
            export(data)
            journal.save()


if __name__ == "__main__":
    raise SystemExit(main())
