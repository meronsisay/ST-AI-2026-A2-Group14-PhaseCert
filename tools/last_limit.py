"""Part B: four files under a hard memory limit in Linux (cgroup v2, no swap).

    python -B tools/last_limit.py --copy      copy the four models into Ubuntu's own disk and check their hashes
    python -B tools/last_limit.py --check     does the limit really kill, and only programs that cannot free memory?
    python -B tools/last_limit.py --rehearse  one run without a limit, no memory or speed is shown
    python -B tools/last_limit.py             all runs, resumable
"""

import json
import random
import sys
from datetime import datetime
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import last_common as lc
import final_linux as fl
import mapping_visits as mv

base, fr, pr, ROOT, OUT, MB = lc.base, lc.fr, lc.pr, lc.ROOT, lc.OUT, 1_000_000
RAW, HOME = OUT / "raw/part-b", f"/home/{Path.home().name}/phasecert-last"
FILES, MODES, LIMITS = ("q4_k", "q5_k", "B-2026121603", "A-2026121603"), ("none", "mmap"), (1700, 1600, 1500, 1400, 1300, 1200)
SECONDS = 360
LAST = datetime(2026, 12, 28, 5, 50, tzinfo=fr.LOCAL)      # was 27 December 14:30; see the changes at the end of PLAN.md


def rows():
    rng, plan = random.Random(20261227), [{"file": f, "mode": m, "limit_mb": 0, "round": 0} for f in FILES for m in MODES]
    rng.shuffle(plan)
    for r in (1, 2):
        block = [{"file": f, "mode": m, "limit_mb": n, "round": r} for f in FILES for m in MODES for n in LIMITS]
        rng.shuffle(block)
        plan += block
    return [{"visit": f"{x['file']}-{x['mode']}-{x['limit_mb'] or 'free'}-{x['round']}", **x} for x in plan]


def packs():
    saved = lc.read(ROOT / "runs/mapping_2026_12/files.json")
    return {**{f: pr.pack_for(f) for f in ("q4_k", "q5_k")}, **{f: saved[f] for f in FILES[2:]}}


def root(*argv, timeout=900):
    """Only for the cgroup client. Everything else runs as the normal user."""
    done = fl.subprocess.run(["wsl.exe", "-d", "Ubuntu", "-u", "root", "--", *argv], capture_output=True, text=True, timeout=timeout)
    if done.returncode:
        raise RuntimeError(f"Linux command failed: {done.stderr[-400:]}")
    return done.stdout.strip()


def copy():
    fl.linux("mkdir", "-p", f"{HOME}/logs")
    for name, pack in packs().items():
        target = f"{HOME}/{name}.gguf"
        fl.linux("cp", fl.inside(pack["path"]), target)
        if fl.linux("sha256sum", target).split()[0] != pack["sha256"]:
            raise ValueError(f"The copy of {name} differs from its recorded hash")
        print("copied, hash matches", name, flush=True)


def run_one(guard, row, attempt, show=True):
    pack, prompts = packs()[row["file"]], lc.rv.frozen_prompts()
    guard.admit()
    if int(fl.linux("stat", "-c", "%s", f"{HOME}/{row['file']}.gguf")) != pack["total_file_bytes"]:
        raise ValueError("The Linux copy has another size")
    stem = f"{row['visit']}-attempt{attempt}"
    server = pr.server_argv(f"{HOME}/{row['file']}.gguf", {"threads": 8, "slots": 1, "context": 1280}, "{port}", f"{HOME}/slots")
    server[0] = f"/home/{Path.home().name}/{fl.BIN}/llama-server"
    server[server.index("--load-mode") + 1] = row["mode"]
    names = {"stdout": f"{HOME}/logs/{stem}.stdout.txt", "stderr": f"{HOME}/logs/{stem}.stderr.txt"}
    RAW.mkdir(parents=True, exist_ok=True)
    job = {"argv": server, "limit": row["limit_mb"] * MB, "group": f"phasecert_{lc.clock():%H%M%S}", "seconds": SECONDS, "result": fl.inside(RAW / f"{stem}.json"), "order": fl.REQUESTS,
           "prompts": prompts, "generate": fl.stream.GEN, "seed": fl.stream.SEEDS, **names}
    (RAW / f"{stem}.job.json").write_text(json.dumps(job), encoding="utf-8")
    fl.linux("mkdir", "-p", f"{HOME}/logs", f"{HOME}/slots")
    root("python3", fl.inside(ROOT / "tools/last_limit_client.py"), fl.inside(RAW / f"{stem}.job.json"))
    for kind, path in names.items():
        fl.linux("cp", path, fl.inside(RAW / f"{stem}.{kind}.txt"))
    seen, log = lc.read(RAW / f"{stem}.json"), "".join((RAW / f"{stem}.{k}.txt").read_text("utf-8", "replace") for k in names)
    return judge(row, seen, log, pack)


def judge(row, seen, log, pack):
    killed = seen["events"]["oom_kill"] > 0
    outcome = "killed" if killed else "finished" if seen.get("finished") else "too slow" if seen.get("too_slow") else "refused to load" if "ready_seconds" not in seen else "other error"
    if outcome == "other error" or seen["cpus"] != 8 or seen["swap_max_seen"] != "0" or int(seen["limit_seen"].replace("max", "0")) // 4096 != row["limit_mb"] * MB // 4096:
        raise ValueError(f"Not a valid run: {outcome}, {seen.get('error')}, {seen['cpus']} processors, limit {seen['limit_seen']}")
    if outcome == "finished":
        for part in (f"load_mode = {row['mode']}", "n_threads = 8 (n_threads_batch = 8)", "offloaded 0/", "prompt cache is disabled"):
            if part not in log:
                raise ValueError(f"The log lacks: {part}")
        if not seen["props"]["build_info"].startswith("b12900-"):
            raise ValueError("Another build")
    speed, tokens, made = {"short": [], "long": []}, [], 0
    for r in seen["requests"]:
        ids = [t for _, line in r["frames"] if line.startswith("data: {") for t in json.loads(line[6:]).get("tokens", [])]
        times = [ns for ns, line in r["frames"] if line.startswith("data: {") and json.loads(line[6:]).get("tokens")]
        made += len(times)
        if len(times) == 64 and not r["warmup"]:
            speed[fl.stream.PROMPTS[r["prompt_id"]][0]].append(63e9 / (times[-1] - times[0]))
        tokens.append(ids[:64])
    last = seen["samples"][-1] if seen["samples"] else [0] * 5
    return {"outcome": outcome, "file_bytes": pack["total_file_bytes"], "file_sha256": pack["sha256"], "wall_seconds": seen["wall_seconds"], "ready_seconds": seen.get("ready_seconds"),
            "cgroup_peak_mb": seen["peak"] / MB, "anon_peak_mb": max((s[2] for s in seen["samples"]), default=0) / MB, "vm_hwm_mb": seen.get("status_kb", {}).get("VmHWM", 0) * 1024 / MB, "major_faults": max(seen["major_faults"], last[4]),
            "refaults_file": seen["refaults_file"], "tokens_generated": made, "completed_requests": sum(len(t) == 64 for t in tokens), **{f"{k}_tok_s": fmean(v) for k, v in speed.items() if v}, "generated_tokens": tokens}


def main():
    if "--copy" in sys.argv:
        copy()
        return 0
    if "--check" in sys.argv:
        found = json.loads(root("python3", fl.inside(ROOT / "tools/last_limit_client.py"), "--check", HOME))
        lc.write_json(OUT / "part_b_check.json", found)
        print(json.dumps(found, indent=1))
        return 0 if found["allocate"]["events"]["oom_kill"] == 1 and found["map"]["events"]["oom_kill"] == 0 and found["map"]["exit"] == 0 else 1
    if "--rehearse" in sys.argv:
        guard = base.Guard(lc.DEADLINE.astimezone(lc.rv.timezone.utc))
        with guard:
            with pr.eight_processors():
                got = run_one(guard, {"visit": "rehearsal", "file": "q5_k", "mode": "none", "limit_mb": 0, "round": 0}, 0)
        print({k: got[k] for k in ("outcome", "wall_seconds", "completed_requests", "tokens_generated")})
        return 0

    def session(guard):
        with pr.eight_processors():
            lc.rv.run_rows("part-b", rows(), lambda row, n: run_one(guard, row, n), LAST)

    code = lc.guarded(session, [OUT / "part_b_check.json", OUT / "part_b_predictions.csv", *(ROOT / "tools" / n for n in ("last_limit.py", "last_limit_client.py", "last_limit_analysis.py", "mapping_visits.py"))], 10)
    print("--- part B finished" if code == 0 else f"--- part B stopped {code}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
