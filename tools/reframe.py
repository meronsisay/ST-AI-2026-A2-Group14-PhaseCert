"""Memory-overhead tests (Part A) and llama.cpp's own mixed formats (Part B).

    python -B tools/reframe.py batch1    A1 builds and visits, Part B builds, visits and scores, switch-off visits
    python -B tools/reframe.py batch2    A3 builds and visits, then A2 visits
    python -B tools/reframe.py a2        A2 visits alone, for when the 3B download is late. batch2 then skips them.

Each batch saves after every step. Run the same command again to continue where it stopped.
Measurement, retry and scoring logic comes from src/phasecert. Everything is written to
runs/reframe_2026_12/, except the new model files, which go to models/reframe_2026_12/.
"""

import argparse
import os
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

import psutil
from filelock import FileLock
from gguf import GGUFReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phasecert import cpu_night1_arc as arc
from phasecert import m3_stream as stream
from phasecert import ram_pilot as pilot
from phasecert.config import ROOT, load_config
from phasecert.cpu_extension_validation import native_piece
from phasecert.cpu_feasibility import measure
from phasecert.cpu_prospective import BatchRuntime, NightGuard, SessionPause
from phasecert.cpu_study_validation import SPEC
from phasecert.m2_protocol import fingerprint, read, verify_inputs
from phasecert.m2_windows import PowerBlocked
from phasecert.manifest import now, sha256, write_json
from phasecert.pack import unit_regex

FOLDER = "reframe_2026_12"
OUT = ROOT / "runs" / FOLDER
RAW = OUT / "raw"
MODELS = ROOT / "models" / FOLDER
PLAN = OUT / "PLAN.md"
SWITCH = "GGML_CPU_TILED_MM"
SESSION_HOURS = 11
RAM_WAIT_SECONDS = 1800
RAM_FLOOR, RAM_MARGIN = 3_000_000_000, 1_250_000_000
MATRICES = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]

DRAW = ROOT / "runs/raw/cpu-de-prospective/cpu-de-prospective-seed-2026121603"
IMATRIX = {"path": DRAW / "draw-activation.gguf",
           "sha256": "019c5163cafd1ee7e4762860edd766c913394fcfac846d8475640708f10715e4"}
QWEN3B = ROOT / "models/qwen2.5-3b-instruct-fp16"
SHARDS = {"qwen2.5-3b-instruct-fp16-00001-of-00002.gguf": "abfbd7569b55de1549c95b052a8e933556e28676607dee3e4ee87920c005ac71",
          "qwen2.5-3b-instruct-fp16-00002-of-00002.gguf": "f54c631133d77afa1b5e206cca90196652269be3e8992adb8289c6297afdd476"}

UNIFORM = ("q4_k", "q5_k", "q6_k", "q8_0")
SMALL, LARGE = 28, 36
MIDDLE = 14


def alternate(first, second, blocks):
    return [first if i % 2 == 0 else second for i in range(blocks)]


def single(base, other, blocks=SMALL, at=MIDDLE):
    return [other if i == at else base for i in range(blocks)]


# New files. "map" lists one format per block; "type" is a llama.cpp mixture.
A1_NEW = {"alt-q4_k-q8_0": {"map": alternate("q4_k", "q8_0", SMALL)},
          "one-q5_k-in-q4_k": {"map": single("q4_k", "q5_k")},
          "one-q6_k-in-q8_0": {"map": single("q8_0", "q6_k")}}
A3_NEW = {**{f"3b-{fmt}": {"map": [fmt] * LARGE, "model": "3b"} for fmt in UNIFORM},
          "3b-alt-q4_k-q5_k": {"map": alternate("q4_k", "q5_k", LARGE), "model": "3b"}}
B_NEW = {"q4_k_m-imatrix": {"type": "Q4_K_M", "imatrix": True}, "q5_k_m-imatrix": {"type": "Q5_K_M", "imatrix": True},
         "q3_k_l-imatrix": {"type": "Q3_K_L", "imatrix": True}, "iq4_xs-imatrix": {"type": "IQ4_XS", "imatrix": True},
         "q4_k_m-plain-q8": {"type": "Q4_K_M", "imatrix": False}, "q5_k_m-plain-q8": {"type": "Q5_K_M", "imatrix": False}}
NEW = {**A1_NEW, **B_NEW, **A3_NEW}
A1_FILES = ["q4_k", "q8_0", "q5_k", "q6_k", *A1_NEW]


def rounds(files, count):
    """Interleaved visits: forward, reversed, then rotated by half the list."""
    half = len(files) // 2
    orders = [files, files[::-1], files[half:] + files[:half]][:count]
    return [{"visit": f"{name}-{r}", "file": name, "round": r} for r, order in enumerate(orders, 1) for name in order]


GROUPS = {"a1": {"rows": rounds(A1_FILES, 3)},
          "b": {"rows": rounds(list(B_NEW), 2)},
          "switch": {"rows": rounds(["q5_k", "q4_k"], 3), "env": {SWITCH: "0"}},
          "a3": {"rows": rounds(list(A3_NEW), 3)},
          "a2": {"rows": rounds(["q4_k", "q5_k"], 3), "context": 4096}}


@contextmanager
def conditions(group):
    """Only the switch group sets an environment variable. Only A2 changes the context size."""
    extra = GROUPS[group].get("env", {})
    context = GROUPS[group].get("context", stream.CONTEXT)
    clean = {k: v for k, v in os.environ.items() if not k.startswith("GGML_")}
    with (patch.dict(os.environ, {**clean, **extra}, clear=True), patch.object(stream, "CONTEXT", context),
          patch.dict(stream.MEASUREMENT, {"context": context})):
        yield


class Guard(NightGuard):
    """Wait up to 30 minutes for enough free RAM instead of ending an unattended batch at once."""

    floor = RAM_FLOOR

    def admit(self):
        start = monotonic()
        while psutil.virtual_memory().available < self.floor:
            self.check()
            waited = monotonic() - start
            if waited > RAM_WAIT_SECONDS:
                raise SessionPause(f"Free RAM stayed below {self.floor / 1e9:.2f} GB for 30 minutes")
            if waited < 1:
                print(f"Waiting for {self.floor / 1e9:.2f} GB of free RAM", flush=True)
                self.record.setdefault("ram_waits", []).append({"at": now(), "floor_bytes": self.floor})
            sleep(15)
        super().admit()


# --- files

def source(spec):
    """The FP16 input. The 3B model comes as two shards, which the quantizer reads through the first one."""
    if spec.get("model") == "3b":
        return [{"path": str(QWEN3B / name), "sha256": digest} for name, digest in SHARDS.items()]
    return [load_config(ROOT / "configs/phasecert.blocks.json")["model"]]


def quantize_args(spec, model, target):
    fixed = ["--token-embedding-type", "q8_0", "--output-tensor-type", "q8_0"]
    if "map" in spec:
        args = ["--pure", *fixed]
        units = {f"blk.{i}": fmt for i, fmt in enumerate(spec["map"])}
        for name, fmt in sorted(units.items()):
            if fmt != "q4_k":
                unit = {"matrices": MATRICES, "layers": [int(name[4:])]}
                args += ["--tensor-type", f"{unit_regex(unit)}={fmt}"]
        return [*args, model, target, "Q4_K_M", 8]
    options = ["--imatrix", IMATRIX["path"]] if spec["imatrix"] else fixed
    return [*options, model, target, spec["type"], 8]


def tensors(paths):
    found = [t for path in paths for t in GGUFReader(path).tensors]
    rows = {t.name: [t.tensor_type.name, int(t.n_bytes), [int(x) for x in t.shape]] for t in found}
    if len(rows) != len(found):
        raise ValueError("Duplicate tensor names")
    return rows


def check_tensors(spec, original, packed):
    if {k: v[2] for k, v in original.items()} != {k: v[2] for k, v in packed.items()}:
        raise ValueError("Tensor names or shapes differ from the FP16 input")
    eligible = {f"blk.{i}.{m}.weight" for i in range(LARGE if spec.get("model") == "3b" else SMALL) for m in MATRICES}
    if not eligible <= packed.keys():
        raise ValueError("The model has an unexpected number of blocks")
    for name, (kind, _, _) in packed.items():
        if name in ("token_embd.weight", "output.weight"):
            if ("map" in spec or not spec["imatrix"]) and kind != "Q8_0":
                raise ValueError(f"{name} is {kind}, expected Q8_0")
        elif name in eligible:
            if "map" in spec and kind != spec["map"][int(name.split(".")[1])].upper():
                raise ValueError(f"{name} is {kind}, which differs from the planned map")
        elif kind != original[name][0]:
            raise ValueError(f"{name} changed from {original[name][0]} to {kind}")


def used_imatrix(path):
    # Return a plain bool. A reader field keeps the file mapped, and Windows then refuses to rename it.
    return "quantize.imatrix.entries_count" in GGUFReader(path).fields


def build(runtime, name):
    """Quantize once and record the format of every tensor. Later runs only recheck the SHA-256."""
    receipt = OUT / "files" / f"{name}.json"
    if receipt.is_file():
        saved = read(receipt)
        runtime.verify_input(saved["pack"])
        return saved["pack"]
    spec, target = NEW[name], MODELS / f"{name}.gguf"
    inputs = [runtime.verify_input(item) for item in source(spec)]
    if spec.get("imatrix") and sha256(IMATRIX["path"]) != IMATRIX["sha256"]:
        raise ValueError("The importance matrix differs from its record")
    MODELS.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".building")
    temporary.unlink(missing_ok=True)
    print(f"Building {name}", flush=True)
    args = quantize_args(spec, inputs[0], temporary)
    runtime.run("quantize", args, label=f"quantize-{name}")
    packed = tensors([temporary])
    check_tensors(spec, tensors(inputs), packed)
    if used_imatrix(temporary) != bool(spec.get("imatrix")):
        raise ValueError("The file's importance-matrix record differs from the plan")
    temporary.replace(target)
    pack = {"path": str(target), "sha256": sha256(target), "total_file_bytes": target.stat().st_size,
            "map_sha256": fingerprint(packed)}
    write_json(receipt, {"name": name, "spec": spec, "arguments": list(map(str, args)),
                         "imatrix_sha256": IMATRIX["sha256"] if spec.get("imatrix") else None,
                         "pack": pack, "tensors": packed})
    return pack


def existing(name):
    return read(pilot.SIGNOFF)["uniform_packs"][name]


def pack_for(name):
    if name in UNIFORM:
        return existing(name)
    path = OUT / "files" / f"{name}.json"
    return read(path)["pack"] if path.is_file() else None


# --- journals, visits and scores

def journal_for(name, plan, guard, config=None):
    # Manifest writes to runs/manifests/<name>.json, so the name itself must lead to this folder.
    journal = pilot.PilotJournal(config or load_config(ROOT / "configs/phasecert.blocks.json"), sha256(pilot.SIGNOFF),
                                 read(pilot.SIGNOFF)["frozen_prompt_token_ids"], name=f"../{FOLDER}/{name}",
                                 raw=RAW / name, path=OUT / f"{name}.json", plan=plan)
    if journal.path.resolve() != (OUT / f"{name}.json").resolve():
        raise ValueError("Journal would be written outside the results folder")
    journal.guard = guard
    return journal


def runtime_for(name, plan, guard, env):
    journal = journal_for(name, plan, guard)
    journal.data.setdefault("inputs", env.manifest.data["inputs"])
    if journal.data["inputs"] != env.manifest.data["inputs"]:
        raise ValueError("The machine, runtime or inputs changed since this journal began")
    journal.data.setdefault("sessions", []).append(guard.record)
    runtime = BatchRuntime(journal.data["config"], journal)
    runtime.capabilities, runtime._verified_inputs = env.capabilities, env._verified_inputs
    return runtime


def visit_plan(group):
    return {"working_set_cap_bytes": pilot.CAP, "group": group, "schedule": GROUPS[group]["rows"],
            "environment": GROUPS[group].get("env", {}), "plan_md_sha256": sha256(PLAN)}


def one_visit(runtime, label, pack):
    path = runtime.verify_input(pack)
    if "unit_map" not in pack and fingerprint(tensors([path])) != pack["map_sha256"]:
        raise ValueError(f"Tensor formats differ before {label}")
    runtime.manifest.guard.floor = max(RAM_FLOOR, pack["total_file_bytes"] + RAM_MARGIN)
    try:
        return measure(runtime, label, pack)
    finally:
        runtime.manifest.guard.floor = RAM_FLOOR


def run_visits(session, group, visit=one_visit):
    with conditions(group):
        runtime = session.runtime(f"visits-{group}", visit_plan(group))
        for row in GROUPS[group]["rows"]:
            pack = pack_for(row["file"])
            if pack and row["visit"] not in runtime.manifest.data["visits"]:
                session.attempt(f"visit {group} {row['visit']}", lambda: visit(runtime, row["visit"], pack))
        runtime.manifest.save()


def panels():
    """The expanded panel is the original half plus the added half. Each half has its own token receipts."""
    return {"original": (read(SPEC)["datasets"], read(ROOT / "runs/manifests/cpu-study-validation.json")),
            "option_a": (read(arc.PROTOCOL)["expanded_validation"]["datasets"],
                         read(ROOT / "runs/manifests/cpu-de-extension-v1.json"))}


def score_file(session, runtime, name, parts, *, verify_only=False):
    pack, result = pack_for(name), {}
    for part, (datasets, tokens) in parts.items():
        for task, data in datasets.items():
            for i, spec in enumerate(data.get("spans", [data])):
                def piece():
                    if part == "option_a" and task == "arc_easy":
                        with patch.object(arc, "RAW", runtime.manifest.raw):
                            return arc.checked_score(runtime, pack, spec, "arc_easy-added", verify_only=verify_only)
                    return native_piece(runtime, pack, task, spec, tokens, verify_only=verify_only)
                result.setdefault(part, {}).setdefault(task, []).append(
                    session.attempt(f"score {name} {part} {task} {i}", piece))
    return result


def run_scores(session):
    runtime, parts = session.runtime("scoring", {"files": list(B_NEW), "plan_md_sha256": sha256(PLAN)}), panels()
    result = {}
    for name in B_NEW:
        if pack_for(name):
            print(f"Scoring {name}", flush=True)
            result[name] = score_file(session, runtime, name, parts)
            write_json(OUT / "scores.json", result)


def run_builds(session, names):
    runtime = session.runtime("builds", {"files": {k: v for k, v in NEW.items()}, "plan_md_sha256": sha256(PLAN)})
    for name in names:
        session.attempt(f"build {name}", lambda: build(runtime, name))


# --- batches

class Session:
    def __init__(self, guard, env):
        self.guard, self.env = guard, env
        self.problems = OUT / "problems.json"

    def runtime(self, name, plan):
        return runtime_for(name, plan, self.guard, self.env)

    def attempt(self, what, action):
        """Record a failed step and carry on. Loss of power, low RAM and Ctrl+C still stop the batch."""
        try:
            return action()
        except (PowerBlocked, SessionPause):
            raise
        except Exception as error:
            self.guard.check()
            rows = read(self.problems) if self.problems.is_file() else []
            write_json(self.problems, [*rows, {"at": now(), "step": what, "error": f"{type(error).__name__}: {error}"}])
            print(f"PROBLEM in {what}: {error}", flush=True)
            return None


BATCHES = {"batch1": (lambda s: run_builds(s, A1_NEW), lambda s: run_visits(s, "a1"),
                      lambda s: run_builds(s, B_NEW), lambda s: run_visits(s, "b"),
                      run_scores, lambda s: run_visits(s, "switch")),
           "batch2": (lambda s: run_builds(s, A3_NEW), lambda s: run_visits(s, "a3"), lambda s: run_visits(s, "a2")),
           "a2": (lambda s: run_visits(s, "a2"),)}


def require_committed(*paths):
    for path in paths:
        name = path.relative_to(ROOT).as_posix()
        done = subprocess.run(["git", "-c", f"safe.directory={ROOT.as_posix()}", "show", f"HEAD:{name}"],
                              cwd=ROOT, capture_output=True, check=False)
        if done.returncode or done.stdout != path.read_bytes():
            raise ValueError(f"{name} must be committed unchanged before the first visit")


def run(batch):
    require_committed(PLAN, Path(__file__).resolve())
    guard = Guard(datetime.now(timezone.utc) + timedelta(hours=SESSION_HOURS))
    with guard:
        if any((p.info["name"] or "").lower().startswith("llama-") for p in psutil.process_iter(("name",))):
            raise SessionPause("A llama.cpp process is already active")
        guard.admit()
        env = BatchRuntime(load_config(), journal_for("environment", {}, guard, load_config()))
        verify_inputs(env)
        if env.manifest.data["inputs"] != read(pilot.SIGNOFF)["inputs"]:
            raise ValueError("The machine, runtime or inputs differ from the original protocol")
        session = Session(guard, env)
        for step in BATCHES[batch]:
            step(session)
    print(f"{batch} finished", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("batch", choices=BATCHES)
    batch = parser.parse_args().batch
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / "runner.lock"), timeout=0):
        try:
            run(batch)
        except (PowerBlocked, SessionPause) as error:
            print(f"Paused: {error}\nRun the same command again to continue.", flush=True)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
