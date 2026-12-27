"""Final experiments before submission. See runs/final_2026_12/PLAN.md.

    python -B tools/final_runs.py

One resumable command: Experiment 1, 2 and 3, then the optional 1,600 MB scores if time allows. It saves after every
step, waits when power is lost or RAM is short, continues by itself, and starts nothing after the deadline.
Building, visiting and scoring functions are those of tools/reframe.py, pointed at new folders.
"""

import re
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import sleep
from types import SimpleNamespace
from unittest.mock import patch

import psutil
from filelock import FileLock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reframe as base

from phasecert import m3_stream as stream
from phasecert.calibration_cache import PackCache
from phasecert.config import ROOT, load_config
from phasecert.cpu_prospective import BatchRuntime, SessionPause
from phasecert.m2_protocol import read, verify_inputs
from phasecert.m2_windows import PowerBlocked, on_ac
from phasecert.manifest import now, write_json

FOLDER = "final_2026_12"
OUT = ROOT / "runs" / FOLDER
LOCAL = timezone(timedelta(hours=3))
DEADLINE = datetime(2026, 12, 26, 12, 0, tzinfo=LOCAL)
OPTIONAL_LATEST = DEADLINE - timedelta(hours=2)
SEEDS = (2026121603, 2026121604, 2026121605, 2026121606, 2026121607, 2026121609, 2026121610)
THREADS = (4, 8, 16)
Q5_K_M = "q5_k_m-imatrix"

BUDGET = read(ROOT / "runs/manifests/cpu-de-budget-v1-results.json")["cases"]
MAPS = read(OUT / "maps.json") if (OUT / "maps.json").is_file() else {"draws": {}}


def saved_case(cap, seed):
    return BUDGET[str(cap * 1_000_000)][str(seed)]["arms"]["hard_verified"]


def saved_files(cap):
    """The distinct saved mixed files at one cap: first draw that uses it, SHA-256, size and map."""
    found = {}
    for seed in SEEDS:
        case = saved_case(cap, seed)
        found.setdefault(case["sha256"], {"first_draw": seed, "sha256": case["sha256"], "file_bytes": case["file_bytes"],
                                          "precision_map": case["precision_map"]})
    return list(found.values())


def block_list(precision_map):
    return [precision_map[f"blk.{i}"] for i in range(base.SMALL)]


def spec(block_map, embedding="q8_0", output="q8_0"):
    return {"map": block_map, "imatrix": True, "embedding": embedding, "output": output}


def matched_specs():
    """Group B. A map shared by several draws is built once, under its first draw."""
    found = {}
    for seed in SEEDS:
        row = MAPS["draws"].get(str(seed))
        if row:
            found.setdefault(row["map_sha256"], (f"b-{seed}", spec(row["map"], MAPS["embedding"], MAPS["output"])))
    return dict(found.values())


GROUP_A = {f"a-{row['first_draw']}": spec(block_list(row["precision_map"])) for row in saved_files(1500)}
GROUP_B = matched_specs()
GROUP_C = {"c-uniform-q5_k": spec(["q5_k"] * base.SMALL, MAPS.get("embedding"), MAPS.get("output"))}
OPTIONAL = {f"o-{row['first_draw']}": spec(block_list(row["precision_map"])) for row in saved_files(1600)}
EXPERIMENT_1 = {**GROUP_A, **GROUP_B, **GROUP_C}
NEW = {**EXPERIMENT_1, **OPTIONAL}


def file_for(group, seed):
    """The built file that stands for one draw. Duplicate maps lead to the same file."""
    if group == "b":
        digest = MAPS["draws"][str(seed)]["map_sha256"]
        return next(f"b-{s}" for s in SEEDS if MAPS["draws"][str(s)]["map_sha256"] == digest)
    cap = {"a": 1500, "o": 1600}[group]
    return next(f"{group}-{s}" for s in SEEDS if saved_case(cap, s)["sha256"] == saved_case(cap, seed)["sha256"])


def thread_rows():
    """Three interleaved rounds. Thread counts rotate, and the first format alternates."""
    rows = []
    for r in range(3):
        for i, t in enumerate(THREADS[r:] + THREADS[:r]):
            for name in (("q4_k", "q5_k") if (r + i) % 2 == 0 else ("q5_k", "q4_k")):
                rows.append({"visit": f"{name}-t{t}-{r + 1}", "file": name, "round": r + 1, "threads": t})
    return rows


GROUPS = {"exp1": {"rows": base.rounds([Q5_K_M, *EXPERIMENT_1], 2)}, "exp2": {"rows": thread_rows()}}


# --- differences from tools/reframe.py

class ThreadRuntime(BatchRuntime):
    """The usual server launch, with both thread counts taken from the visit."""

    threads = 8

    def open_server(self, argv, **options):
        for flag in ("-t", "-tb"):
            argv[argv.index(flag) + 1] = str(self.threads)     # the same list is saved in the receipt
        return super().open_server(argv, **options)


def launched_threads(command):
    argv = command["argv"]
    counts = {argv[argv.index(flag) + 1] for flag in ("-t", "-tb")}
    if len(counts) != 1:
        raise ValueError("Generation and batch thread counts differ")
    return int(counts.pop())


raw_check = stream.check_command


def check_threads(command):
    """The original parser accepts only a log that shows eight threads. Confirm the launched count in the log first,
    then show the parser the text it expects. All its other checks stay as they are."""
    out, err = raw_check(command)
    count = launched_threads(command)
    line = "n_threads = {0} (n_threads_batch = {0})"
    if set(re.findall(r"n_threads = \d+ \(n_threads_batch = \d+\)", out + err)) != {line.format(count)}:
        raise ValueError(f"The server log does not confirm {count} threads")
    return [text.replace(line.format(count), line.format(8)) for text in (out, err)]


def quantize_args(item, model, target):
    args = ["--pure", "--imatrix", base.IMATRIX["path"], "--token-embedding-type", item["embedding"],
            "--output-tensor-type", item["output"]]
    for i, fmt in enumerate(item["map"]):
        if fmt != "q4_k":
            args += ["--tensor-type", f"{base.unit_regex({'matrices': base.MATRICES, 'layers': [i]})}={fmt}"]
    return [*args, model, target, "Q4_K_M", 8]


def check_tensors(item, original, packed):
    if {k: v[2] for k, v in original.items()} != {k: v[2] for k, v in packed.items()}:
        raise ValueError("Tensor names or shapes differ from the FP16 input")
    expected = {f"blk.{i}.{m}.weight": fmt for i, fmt in enumerate(item["map"]) for m in base.MATRICES}
    expected |= {"token_embd.weight": item["embedding"], "output.weight": item["output"]}
    if len(item["map"]) != base.SMALL or not expected.keys() <= packed.keys():
        raise ValueError("The model has an unexpected number of blocks")
    for name, (kind, _, _) in packed.items():
        wanted = expected[name].upper() if name in expected else original[name][0]
        if kind != wanted:
            raise ValueError(f"{name} is {kind}, expected {wanted}")


def pack_for(name):
    if name in base.UNIFORM:
        return base.existing(name)
    folder = ROOT / "runs/reframe_2026_12" if name == Q5_K_M else base.OUT
    path = folder / "files" / f"{name}.json"
    return read(path)["pack"] if path.is_file() else None


def redirected():
    """Settings that point the functions of tools/reframe.py at this check."""
    return dict(FOLDER=FOLDER, OUT=OUT, RAW=OUT / "raw", PLAN=OUT / "PLAN.md", MODELS=ROOT / "models" / FOLDER, NEW=NEW,
                GROUPS=GROUPS, BatchRuntime=ThreadRuntime, quantize_args=quantize_args, check_tensors=check_tensors,
                pack_for=pack_for)


@contextmanager
def configured(**changes):
    with patch.multiple(base, **{**redirected(), **changes}), patch.object(stream, "check_command", check_threads):
        yield


# --- experiments

def one_visit(runtime, label, pack):
    match = re.search(r"-t(\d+)-\d+$", label)
    runtime.threads = int(match[1]) if match else 8
    try:
        return base.one_visit(runtime, label, pack)
    finally:
        runtime.threads = 8


def scores(session, journal, names, target):
    """Score on the full expanded panel. Saved receipts are reused after a pause."""
    runtime = session.runtime(journal, {"files": list(names), "plan_md_sha256": base.sha256(base.PLAN)})
    result = {}
    for name in names:
        if pack_for(name):
            print(f"Scoring {name}", flush=True)
            result[name] = base.score_file(session, runtime, name, base.panels())
            write_json(base.OUT / target, result)


def experiment_1(session):
    base.run_builds(session, EXPERIMENT_1)
    base.run_visits(session, "exp1", one_visit)
    scores(session, "scoring-exp1", EXPERIMENT_1, "scores-exp1.json")


def experiment_2(session):
    base.run_visits(session, "exp2", one_visit)


def missing_files():
    return [{**row, "cap_mb": cap, "name": f"saved-{cap}-{row['first_draw']}"} for cap in (1500, 1700) for row in saved_files(cap)]


def complete(result):
    return bool(result) and all(x is not None for part in result.values() for task in part.values() for x in task)


def experiment_3(session):
    """Rebuild one saved file at a time, check its SHA-256, score the added half, then delete the rebuilt copy."""
    target = base.OUT / "scores-exp3.json"
    result = read(target) if target.is_file() else {}
    runtime = session.runtime("scoring-exp3", {"files": missing_files(), "plan_md_sha256": base.sha256(base.PLAN)})
    added = {"option_a": base.panels()["option_a"]}
    cache = None
    for row in missing_files():
        if complete(result.get(row["name"])):
            continue
        cache = cache or PackCache(runtime, read(base.pilot.SIGNOFF))
        expected = {"sha256": row["sha256"], "total_file_bytes": row["file_bytes"]}
        found = session.attempt(f"rebuild {row['name']}", lambda: cache.obtain(row["precision_map"], expected))
        if found:
            print(f"Scoring {row['name']}", flush=True)
            with patch.object(base, "pack_for", lambda name: found[0]):
                result[row["name"]] = base.score_file(session, runtime, row["name"], added)
            write_json(target, result)
            session.attempt(f"remove rebuilt {row['name']}", lambda: cache.evict_profile(found[0]))


def optional_1600(session):
    base.run_builds(session, OPTIONAL)
    scores(session, "scoring-optional", OPTIONAL, "scores-optional.json")


EXPERIMENTS = {"experiment 1": experiment_1, "experiment 2": experiment_2, "experiment 3": experiment_3}


# --- session

def status(**changes):
    path = base.OUT / "status.json"
    data = {**(read(path) if path.is_file() else {}), **changes}
    write_json(path, data)
    return data


def optional_allowed(session, state, moment):
    """The rule in the plan: every experiment finished without an unresolved gap, and two hours are left."""
    finished = all(state.get(name, {}).get("complete") for name in EXPERIMENTS)
    return finished and moment <= OPTIONAL_LATEST


def is_complete(name):
    if name == "experiment 2":
        return all_visits("exp2")
    if name == "experiment 1":
        path = base.OUT / "scores-exp1.json"
        done = read(path) if path.is_file() else {}
        return all_visits("exp1") and all(complete(done.get(n)) for n in EXPERIMENT_1)
    path = base.OUT / "scores-exp3.json"
    done = read(path) if path.is_file() else {}
    return all(complete(done.get(row["name"])) for row in missing_files())


def all_visits(group):
    path = base.OUT / f"visits-{group}.json"
    done = read(path)["visits"] if path.is_file() else {}
    return all(done.get(r["visit"], {}).get("status", "another failure") != "another failure" for r in GROUPS[group]["rows"])


def analyse():
    done = subprocess.run([sys.executable, "-B", str(ROOT / "tools/final_analysis.py")], cwd=ROOT, capture_output=True, text=True)
    print("Tables updated" if done.returncode == 0 else f"Analysis failed, results are safe: {done.stderr[-600:]}", flush=True)


def run():
    guard = base.Guard(DEADLINE.astimezone(timezone.utc))
    with guard:
        if any((p.info["name"] or "").lower().startswith("llama-") for p in psutil.process_iter(("name",))):
            raise SessionPause("A llama.cpp process is already active")
        guard.admit()
        env = BatchRuntime(load_config(), base.journal_for("environment", {}, guard, load_config()))
        verify_inputs(env)
        if env.manifest.data["inputs"] != read(base.pilot.SIGNOFF)["inputs"]:
            raise ValueError("The machine, runtime or inputs differ from the original protocol")
        session = base.Session(guard, env)
        for name, step in EXPERIMENTS.items():
            if status().get(name, {}).get("finished_at"):
                continue
            print(f"--- {name} {now()}", flush=True)
            session.attempt(name, lambda: step(session))
            status(**{name: {"finished_at": now(), "complete": is_complete(name)}})
            print(f"--- {name} finished", flush=True)
            analyse()
        state = status()
        if "optional" not in state:
            allowed = optional_allowed(session, state, datetime.now(LOCAL))
            state = status(optional={"decided_at": now(), "run": allowed})
        if state["optional"]["run"] and "finished_at" not in state["optional"]:
            print("--- optional 1,600 MB scores", flush=True)
            session.attempt("optional", lambda: optional_1600(session))
            status(optional={**state["optional"], "finished_at": now()})
            analyse()


def wait_for_power(limit):
    """Return once mains power has been steady for a minute, or False when the time is up."""
    while datetime.now(LOCAL) < limit:
        if on_ac():
            sleep(60)
            if on_ac():
                return True
        sleep(15)
    return False


def main():
    code = [ROOT / "tools" / name for name in ("final_runs.py", "final_maps.py", "reframe.py")]
    limit = DEADLINE - timedelta(minutes=11)
    with configured(), FileLock(str(OUT / "runner.lock"), timeout=0):
        base.require_committed(base.PLAN, OUT / "maps.json", *code)
        while True:
            try:
                run()
                print("All steps finished", flush=True)
                return 0
            except (PowerBlocked, SessionPause) as error:
                print(f"Paused {now()}: {error}", flush=True)
                pauses = status().get("pauses", [])
                status(pauses=[*pauses, {"at": now(), "reason": str(error)}])
            if not wait_for_power(limit):
                print("The deadline has been reached. Unfinished steps are not run.", flush=True)
                analyse()
                return 2


if __name__ == "__main__":
    raise SystemExit(main())
