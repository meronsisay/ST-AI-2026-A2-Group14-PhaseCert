"""Post-hoc side-by-side check: hard policy with uniform maps allowed against the saved penalty files.

Stages: prepare (rebuild and hash-check ten GGUFs), visits (28 server visits), analyse (CSV and tables).
All measurement, retry and packing logic comes from src/phasecert. This file only sets the order and
keeps every output inside runs/q5k_check_2026_12/.
"""

import argparse
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import fmean, stdev
from types import SimpleNamespace

import psutil
from filelock import FileLock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phasecert import ram_pilot as pilot
from phasecert.calibration_cache import PackCache
from phasecert.config import ROOT, load_config
from phasecert.cpu_calibration_finish import checked_visit
from phasecert.cpu_corrective_report import native_visit
from phasecert.cpu_prospective import BatchRuntime, NightGuard, SessionPause
from phasecert.m2_protocol import read, verify_inputs
from phasecert.m2_summary import write_csv
from phasecert.m2_windows import PowerBlocked
from phasecert.manifest import sha256, write_json
from phasecert.runtime import Runtime

FOLDER = "q5k_check_2026_12"
OUT = ROOT / "runs" / FOLDER
RAW = OUT / "raw"
FILES, PLAN, VISITS = OUT / "files.json", OUT / "PLAN.md", OUT / "visits.json"
SEEDS = (2026121603, 2026121604, 2026121605, 2026121606, 2026121607, 2026121609, 2026121610)
MIXED = (2026121604, 2026121607)
MB = 1_000_000
PRACTICAL = 5_000_000
ASSUMED_OVERHEAD, PILOT_Q5_OVERHEAD = 190_827_488, 194_333_664
SESSION_HOURS = 3


def schedule():
    """A is the policy file, B the penalty file. ABBA for odd-numbered draws and BAAB for even ones."""
    rows = []
    for i, seed in enumerate(SEEDS):
        policy = f"mixed-{seed}" if seed in MIXED else "q5_k"
        for position, letter in enumerate("ABBA" if i % 2 == 0 else "BAAB", 1):
            rows.append({"visit": f"q5k-{seed}-{position}-{'policy' if letter == 'A' else 'penalty'}", "draw": seed,
                         "position": position, "arm": "policy" if letter == "A" else "penalty",
                         "file": policy if letter == "A" else f"penalty-{seed}"})
    return rows


def recorded(signed):
    """The ten packs exactly as recorded, with the original skip decision re-derived as a check."""
    packs = {"q5_k": signed["uniform_packs"]["q5_k"]}
    for seed in SEEDS:
        data = read(ROOT / f"runs/manifests/cpu-de-prospective-seed-{seed}.json")
        case = data["competitive"][str(seed)]
        packs[f"penalty-{seed}"] = case["penalty_only"]["pack"]
        first = set(data["proposals"][str(seed)]["hard_verified"][0]["allocation"].values())
        if (first == {"q5_k"}) == (seed in MIXED):
            raise ValueError(f"Draw {seed}: the first hard proposal does not match the planned comparison")
        if seed in MIXED:
            packs[f"mixed-{seed}"] = case["hard_verified"]["pack"]
    return packs


def journal_for(name, config, signed, plan, guard):
    # Manifest always writes to runs/manifests/<name>.json, so the name itself must lead to this folder.
    journal = pilot.PilotJournal(config, sha256(pilot.SIGNOFF), signed["frozen_prompt_token_ids"],
                                 name=f"../{FOLDER}/{name}", raw=RAW / name, path=OUT / f"{name}.json", plan=plan)
    if journal.path.resolve() != (OUT / f"{name}.json").resolve():
        raise ValueError("Journal would be written outside the check folder")
    journal.guard = guard
    return journal


def prepare():
    signed = read(pilot.SIGNOFF)
    # Packing needs no AC power or timing guard. The recorded SHA-256 alone decides acceptance.
    journal = journal_for("prepare", load_config(ROOT / "configs/phasecert.blocks.json"), signed,
                          {"purpose": "hash-checked rebuild, no measurement"},
                          SimpleNamespace(check=lambda: None, record={"ac_losses": []}))
    journal.data.setdefault("inputs", signed["inputs"])
    runtime = Runtime(journal.data["config"], journal)
    cache = PackCache(runtime, signed)
    result = {}
    for name, old in recorded(signed).items():
        path = Path(old["path"])
        if path.is_file():
            runtime.verify_input(old)
            pack, origin = old, "existing file"
        else:
            pack, timing = cache.obtain(old["unit_map"], old)
            origin = timing["origin"]
            if pack["cache_key"] != old["cache_key"]:
                raise ValueError(f"{name}: packing identity differs from the record")
        if pack["sha256"] != old["sha256"] or sha256(pack["path"]) != old["sha256"]:
            raise ValueError(f"{name}: SHA-256 differs from the record")
        result[name] = {"origin": origin, "recorded_path": old["path"], "pack": pack}
        print(f"{name}: hash matches {old['sha256'][:12]} ({origin})", flush=True)
    write_json(FILES, result)


def require_committed(*paths):
    for path in paths:
        name = path.relative_to(ROOT).as_posix()
        done = subprocess.run(["git", "-c", f"safe.directory={ROOT.as_posix()}", "show", f"HEAD:{name}"],
                              cwd=ROOT, capture_output=True, check=False)
        if done.returncode or done.stdout != path.read_bytes():
            raise ValueError(f"{name} must be committed unchanged before the first visit")


def run_schedule(runtime, files, visit=checked_visit):
    data = runtime.manifest.data
    for row in schedule():
        if row["visit"] not in data["visits"]:
            visit(runtime, row["visit"], files[row["file"]]["pack"])


def visits():
    require_committed(PLAN, FILES, Path(__file__).resolve())
    signed, files = read(pilot.SIGNOFF), read(FILES)
    if any(files[name]["pack"]["sha256"] != old["sha256"] for name, old in recorded(signed).items()):
        raise ValueError("Prepared files differ from the recorded hashes")
    guard = NightGuard(datetime.now(timezone.utc) + timedelta(hours=SESSION_HOURS))
    with guard:
        if any((p.info["name"] or "").lower().startswith("llama-") for p in psutil.process_iter(("name",))):
            raise SessionPause("A llama.cpp process is already active")
        guard.admit()
        env = BatchRuntime(load_config(), journal_for("environment", load_config(), signed, {}, guard))
        verify_inputs(env)
        if env.manifest.data["inputs"] != signed["inputs"]:
            raise ValueError("The machine, runtime or inputs differ from the original protocol")
        journal = journal_for("visits", load_config(ROOT / "configs/phasecert.blocks.json"), signed,
                              {"working_set_cap_bytes": pilot.CAP, "schedule": schedule(),
                               "plan_md_sha256": sha256(PLAN), "files_json_sha256": sha256(FILES)}, guard)
        journal.data["inputs"] = env.manifest.data["inputs"]
        journal.data.setdefault("sessions", []).append(guard.record)
        journal.save()
        runtime = BatchRuntime(journal.data["config"], journal)
        runtime.capabilities, runtime._verified_inputs = env.capabilities, env._verified_inputs
        run_schedule(runtime, files)
    journal.save()
    print(f"{len(journal.data['visits'])} of {len(schedule())} visits recorded", flush=True)


def visit_rows(data, files):
    rows = []
    for number, plan in enumerate(schedule(), 1):
        source, pack = data["visits"].get(plan["visit"]), files[plan["file"]]["pack"]
        row = {"number": number, **plan, "file_sha256": pack["sha256"], "file_bytes": pack["total_file_bytes"]}
        if source is None:
            rows.append({**row, "status": "not run"})
            continue
        result = native_visit(data, plan["visit"], pack, archive=VISITS, raw_root=RAW / "visits")
        peak, ids = result.get("peak_working_set_bytes"), source["command_ids"]
        launch = data["launch_conditions"][plan["visit"]][-1]
        row.update(status=result["status"], reason=result.get("reason", ""), attempts=len(ids),
                   peak_working_set_bytes=peak, peak_commit_bytes=result.get("peak_commit_bytes"),
                   within_cap=peak is not None and peak <= pilot.CAP,
                   peak_minus_file_bytes=peak - pack["total_file_bytes"] if peak else None,
                   available_ram_at_launch=launch["available_physical_bytes"], launched_at=launch["at"],
                   command_ids=" ".join(map(str, ids)), receipt=result.get("receipt", ""))
        for work, values in result["workloads"].items():
            row.update({f"{work}_{key}": value for key, value in values.items()})
        rows.append(row)
    return rows


def draw_rows(rows):
    """Positive differences mean that the policy file left more headroom than the penalty file."""
    result = []
    for seed in SEEDS:
        peaks = {arm: [r["peak_working_set_bytes"] for r in rows if r["draw"] == seed and r["arm"] == arm
                       and r["status"] in pilot.DONE] for arm in ("policy", "penalty")}
        complete = all(len(x) == 2 for x in peaks.values())
        result.append({"draw": seed, "policy_file": "mixed" if seed in MIXED else "q5_k",
                       **{f"{arm}_mean_mb": fmean(x) / MB if x else None for arm, x in peaks.items()},
                       "difference_mb": (fmean(peaks["penalty"]) - fmean(peaks["policy"])) / MB if complete else None,
                       **{f"{arm}_within_cap": sum(p <= pilot.CAP for p in x) for arm, x in peaks.items()}})
    return result


def summarise(values):
    from scipy.stats import wilcoxon

    return {"n": len(values), "mean": fmean(values), "sd": stdev(values), "min": min(values), "max": max(values),
            "draws_at_least_5_mb": sum(v >= PRACTICAL / MB for v in values),
            "mean_reaches_5_mb": fmean(values) >= PRACTICAL / MB,
            "exact_wilcoxon_p": float(wilcoxon(values, method="exact").pvalue)}


def analyse():
    rows = visit_rows(read(VISITS), read(FILES))
    keys = list(dict.fromkeys(key for row in rows for key in row))
    write_csv(OUT / "visits.csv", [{key: row.get(key) for key in keys} for row in rows], keys)
    draws = draw_rows(rows)
    write_csv(OUT / "draws.csv", draws, None)
    values = [row["difference_mb"] for row in draws if row["difference_mb"] is not None]
    overhead = []
    for name in dict.fromkeys(row["file"] for row in rows):
        found = [r["peak_minus_file_bytes"] for r in rows if r["file"] == name and r.get("peak_minus_file_bytes")]
        if found:
            overhead.append({"file": name, "visits": len(found), "mean": fmean(found), "min": min(found),
                             "max": max(found), "minus_assumed": fmean(found) - ASSUMED_OVERHEAD,
                             "minus_pilot_q5_k": fmean(found) - PILOT_Q5_OVERHEAD})
    write_csv(OUT / "overhead.csv", overhead, None)
    speeds = {arm: {work: fmean(r[f"{work}_decode_tokens_per_second"] for r in rows
                                if r["arm"] == arm and r["status"] in pilot.DONE)
                    for work in pilot.WORKLOADS} for arm in ("policy", "penalty")}
    write_json(OUT / "summary.json", {"difference_mb": summarise(values), "decode_tokens_per_second": speeds})
    print((OUT / "summary.json").read_text(encoding="utf8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "visits", "analyse"))
    stage = parser.parse_args().stage
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / "runner.lock"), timeout=0):
        try:
            {"prepare": prepare, "visits": visits, "analyse": analyse}[stage]()
        except (PowerBlocked, SessionPause) as error:
            print(f"Paused: {error}", flush=True)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
