"""Part 3 of the review task: the matched quality comparison on Llama-3.2-1B-Instruct.

    python -B tools/review_llama.py --self-test   check the solver on made-up numbers
    python -B tools/review_llama.py               matrix, 49 KL profiles, four builds, scores and visits. Resumable.

Every step is saved in runs/review_2026_12/part3.json. The KL method is the one used for the Qwen draws: files without a
matrix, 20 windows, and the KL of the all-Q8_0 file subtracted.
"""

import re
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_quality as rq
import review_visits as rv

from phasecert.cpu_quality import parse_choice

base, fr, pr, ROOT, OUT = rv.base, rv.fr, rv.pr, rv.ROOT, rv.OUT
read, write_json, now, sha256 = base.read, base.write_json, base.now, base.sha256
RAW, MODELS, STATE = OUT / "raw/part-3", ROOT / "models/review_2026_12", OUT / "part3.json"
FP16 = pr.LLAMA
TEXT = ROOT / "runs/raw/cpu-de-prospective/cpu-de-prospective-seed-2026121603/calibration-train.raw"
MATRIX, REFERENCE = MODELS / "llama-imatrix.gguf", MODELS / "llama-reference.kld"
FORMATS, BLOCKS = ("q4_k", "q5_k", "q6_k", "q8_0"), 16
FILES = ("llama-q5_k_m", "llama-uniform-q5_k", "llama-exact-map", "llama-uniform-q4_k")
VISITS = [{**r, "visit": f"part3-{r['visit']}", "mode": "none", "context": 1280, "work": "normal"} for r in base.rounds(list(FILES), 2)]
CPU = ["-t", "8", "-tb", "8", "-ngl", "0", "--load-mode", "none", "--offline"]


# --- running the tools

def our_downloads():
    """The curl processes of this task, recognised by their target addresses."""
    for p in psutil.process_iter(("name", "cmdline")):
        line = " ".join(p.info["cmdline"] or [])
        if (p.info["name"] or "").lower() == "curl.exe" and ("huggingface.co/OpenVINO/Qwen2.5-1.5B" in line or "huggingface.co/ggml-org/Qwen3-0.6B" in line):
            yield p


@contextmanager
def quiet():
    """Suspend our own downloads during measurements and resume them afterwards."""
    held = list(our_downloads())
    for p in held:
        p.suspend()
    try:
        yield
    finally:
        for p in held:
            if p.is_running():
                p.resume()


def tool(name, args, stem, check, limit=1800):
    """Run one llama.cpp tool, keep its full output, and stop it if power is lost."""
    log, clock = RAW / f"{stem}.txt", perf_counter()
    argv = [str(pr.TOOLS / f"{name}.exe"), *map(str, args)]
    with log.open("wb") as out, subprocess.Popen(argv, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT) as process:
        try:
            while True:
                try:
                    process.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    check()
                    if perf_counter() - clock > limit:
                        raise RuntimeError(f"{name} took too long")
        except BaseException:
            process.terminate()
            raise
    if process.returncode:
        raise RuntimeError(f"{name} ended with code {process.returncode}, see {log.name}")
    return log.read_text("utf-8", "replace"), perf_counter() - clock


def quantize(target, check, *, block_map=None, kind="Q4_K_M", embedding=None, matrix=False):
    args = (["--pure"] if block_map else []) + (["--imatrix", MATRIX] if matrix else [])
    if embedding:
        args += ["--token-embedding-type", embedding, "--output-tensor-type", embedding]
    for i, fmt in enumerate(block_map or []):
        if fmt != "q4_k":
            args += ["--tensor-type", f"{base.unit_regex({'matrices': base.MATRICES, 'layers': [i]})}={fmt}"]
    building = target.with_suffix(".building")
    building.unlink(missing_ok=True)
    tool("llama-quantize", [*args, FP16["path"], building, kind, 8], f"quantize-{target.stem}", check, 900)
    packed = base.tensors([building])
    for i, fmt in enumerate(block_map or []):
        for m in base.MATRICES:
            if packed[f"blk.{i}.{m}.weight"][0] != fmt.upper():
                raise ValueError(f"Block {i} {m} is {packed[f'blk.{i}.{m}.weight'][0]}, expected {fmt}")
    if embedding and packed["token_embd.weight"][0] != embedding.upper():
        raise ValueError("The embedding has another format")
    if len({k for k in packed if k.startswith("blk.") and k.endswith("attn_q.weight")}) != BLOCKS or base.used_imatrix(building) != matrix:
        raise ValueError("Block count or importance-matrix record differ from the plan")
    building.replace(target)
    return packed


def divergence(path, stem, check):
    text, seconds = tool("llama-perplexity", ["-m", path, "-f", TEXT, "-c", 512, "--chunks", 20, "-t", 8, "-ngl", 0, "--kl-divergence-base", REFERENCE, "--kl-divergence", "-lv", 4], stem, check)
    found = re.findall(r"Mean\s+KLD:\s+(-?\d+\.\d+)\s", text)
    if len(found) != 1 or not re.search(r"(?m)^\s*20\s", text):
        raise ValueError("The KL output is incomplete")
    return float(found[0]), seconds


# --- the exact map

def solve(costs, sizes, fixed, limit):
    """Lowest total cost within the limit, by dynamic programming, confirmed by MILP. Costs are whole numbers of 1e-6 KL."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    best = {fixed: (0, ())}
    for cost, size in zip(costs, sizes):
        following = {}
        for used, (total, picks) in best.items():
            for f in range(len(cost)):
                key, value = used + size[f], (total + cost[f], (*picks, f))
                if key <= limit and (key not in following or value < following[key]):
                    following[key] = value
        best = following
    if not best:
        raise ValueError("No map fits the limit")
    size, (total, picks) = min(best.items(), key=lambda item: item[1])
    c, s = np.array(costs, float).ravel(), np.array(sizes, float).ravel()
    n, k = len(costs), len(costs[0])
    unit = s.max() / 1000                                                      # keeps the solver tolerance far below one byte step
    one = np.kron(np.eye(n), np.ones(k))
    answer = milp(c, constraints=[LinearConstraint(one, 1, 1), LinearConstraint(s[None] / unit, -np.inf, (limit - fixed) / unit)], integrality=np.ones(n * k), bounds=Bounds(0, 1),
                  options={"mip_rel_gap": 0})
    if not answer.success or round(answer.fun) != total:
        raise ValueError(f"Dynamic programming ({total}) and MILP ({answer.fun}) disagree")
    return [FORMATS[p] for p in picks], total, size


def self_test():
    from itertools import product

    rng = np.random.default_rng(3)
    for _ in range(20):
        costs = [sorted(map(int, rng.integers(0, 3000, 4)), reverse=True) for _ in range(5)]
        sizes = [[25, 31, 37, 48]] * 5
        limit = int(rng.integers(130, 240)) + 100
        brute = min(sum(c[p] for c, p in zip(costs, pick)) for pick in product(range(4), repeat=5) if 100 + sum(sizes[0][p] for p in pick) <= limit)
        picks, total, size = solve(costs, sizes, 100, limit)
        assert total == brute and size <= limit and len(picks) == 5
    print("solver self-test passed")


# --- steps

class Steps:
    def __init__(self, guard):
        self.guard, self.data = guard, read(STATE) if STATE.is_file() else {}

    def do(self, name, action, minutes=3):
        """Run once, save the result, and retry one failure."""
        if name in self.data.get("done", {}):
            return self.data["done"][name]
        failures = self.data.setdefault("failures", [])
        while True:
            if datetime.now(fr.LOCAL) + timedelta(minutes=minutes) > rv.DEADLINE:
                raise TimeoutError("Not enough time for the next step")
            self.guard.check()
            try:
                self.guard.admit()
                result = action()
                break
            except (fr.PowerBlocked, fr.SessionPause, TimeoutError):
                raise
            except Exception as error:
                failures.append({"step": name, "at": now(), "error": f"{type(error).__name__}: {error}"})
                write_json(STATE, self.data)
                print(f"PROBLEM in {name}: {error}", flush=True)
                if sum(f["step"] == name for f in failures) >= 2:
                    raise TimeoutError(f"{name} failed twice, so this part stops") from error
        self.data.setdefault("done", {})[name] = result
        write_json(STATE, self.data)
        return result


def panel():
    spec, added = read(base.SPEC)["datasets"], read(base.arc.PROTOCOL)["expanded_validation"]["datasets"]
    return [(part, task, i, s) for part, sets in (("original", spec), ("added", added)) for task, d in sets.items() for i, s in enumerate(d.get("spans", [d]))]


def score_piece(path, stem, part, task, spec, check):
    payload = ROOT / spec["path"]
    if sha256(payload) != spec["sha256"]:
        raise ValueError("The panel text differs from its record")
    if "items" not in spec:
        got = rq.score(path, payload, 4, RAW / stem, check)
        return {"nll": [float(x) for x in rq_windows(got["cumulative_nll"])], "ppl": got["ppl"]}
    body = payload.read_bytes()
    args = ["-m", path, "--binary-file" if b"\x1a" in body or b"\r\n" in body else "-f", payload, "-c", 512, "-b", 512, "-ub", 512, *CPU, "--no-warmup", "--multiple-choice",
            "--multiple-choice-tasks", 0]
    if (part, task) == ("added", "arc_easy"):
        args += ["--parallel", base.arc.CAPACITY]                              # the same setting as the Qwen scores
    text, _ = tool("llama-perplexity", args, stem, check)
    return {"correct": [i["correct"] for i in parse_choice(text, spec["items"])["items"]]}


def rq_windows(cumulative):
    from review_quality_analysis import per_window
    return per_window(cumulative)


def pack(path):
    return {"path": str(path), "sha256": sha256(path), "total_file_bytes": path.stat().st_size}


def run(guard):
    steps, check = Steps(guard), guard.check
    RAW.mkdir(parents=True, exist_ok=True)

    def tokens():
        if sha256(FP16["path"]) != FP16["sha256"]:
            raise ValueError("The FP16 file differs from its record")
        found = {}
        for path, least in [(TEXT, 20 * 512), *((ROOT / s["path"], 4 * 512) for _, _, _, s in panel() if "items" not in s)]:
            text, _ = tool("llama-tokenize", ["-m", FP16["path"], "-f", path, "--ids", "--no-parse-special", "--offline", "--log-disable"], f"tokens-{path.stem}-{len(found)}", check, 120)
            count = len(re.findall(r"\d+", text[text.rindex("["):]))
            found[path.relative_to(ROOT).as_posix()] = count
            if count < least:
                raise ValueError(f"{path.name} has only {count} tokens")
        return found

    steps.do("tokens", tokens)

    def matrix():
        _, seconds = tool("llama-imatrix", ["-m", FP16["path"], "-f", TEXT, "-o", MATRIX, "--output-format", "gguf", "-c", 512, "-b", 512, "-ub", 512, "--chunks", 20, "--no-ppl",
                                            "--output-frequency", 21, *CPU, "-lv", 4], "imatrix", check)
        return {**pack(MATRIX), "seconds": seconds}

    steps.do("importance matrix", matrix, 10)

    def reference():
        REFERENCE.unlink(missing_ok=True)
        _, seconds = tool("llama-perplexity", ["-m", FP16["path"], "-f", TEXT, "-c", 512, "--chunks", 20, "-t", 8, "-ngl", 0, "--kl-divergence-base", REFERENCE, "-lv", 4], "reference", check)
        return {"bytes": REFERENCE.stat().st_size, "sha256": sha256(REFERENCE), "seconds": seconds}

    steps.do("reference", reference, 10)

    def profile(block, fmt):
        target = MODELS / "llama-profile.gguf"
        if block is None:
            record = read(ROOT / "runs/predictor_2026_12/files/llama-q8_0.json")
            path = Path(record["pack"]["path"])
            if path.is_file() and sha256(path) == record["pack"]["sha256"]:
                kl, seconds = divergence(path, "kl-q8_0", check)
                return {"kl": kl, "seconds": seconds}
        formats = ["q8_0"] * BLOCKS
        if block is not None:
            formats[block] = fmt
        quantize(target, check, block_map=formats, embedding="q8_0")
        try:
            kl, seconds = divergence(target, f"kl-{block}-{fmt}", check)
        finally:
            target.unlink(missing_ok=True)
        return {"kl": kl, "seconds": seconds}

    start = steps.do("profile q8_0", lambda: profile(None, None))["kl"]
    # One format at a time over all blocks, from the largest change to the smallest.
    for fmt in FORMATS[:3]:
        for block in range(BLOCKS):
            got = steps.do(f"profile {block} {fmt}", lambda: profile(block, fmt))
            print(f"profile block {block} {fmt}: {got['kl'] - start:+.6f}", datetime.now(fr.LOCAL).strftime("%H:%M"), flush=True)
    done = steps.data["done"]
    loss = [[round((done[f"profile {b} {f}"]["kl"] - start) * 1e6) for f in FORMATS[:3]] + [0] for b in range(BLOCKS)]
    files = {name: MODELS / f"{name}.gguf" for name in FILES}

    def mixture():
        packed = quantize(files["llama-q5_k_m"], check, kind="Q5_K_M", matrix=True)
        return {**pack(files["llama-q5_k_m"]), "tensors": packed}

    first = steps.do("build llama-q5_k_m", mixture)
    embedding = first["tensors"]["token_embd.weight"][0].lower()

    def exact():
        blocks = sum(n for k, (kind, n, _) in first["tensors"].items() if k.startswith("blk.") and kind != "F32")
        count = {k: shape[0] * shape[1] for k, (_, _, shape) in first["tensors"].items() if any(k.endswith(f"{m}.weight") for m in base.MATRICES)}
        per_256 = {"q4_k": 144, "q5_k": 176, "q6_k": 210, "q8_0": 272}
        sizes = [[sum(n for k, n in count.items() if k.startswith(f"blk.{b}.")) // 256 * per_256[f] for f in FORMATS] for b in range(BLOCKS)]
        fixed = first["total_file_bytes"] - blocks
        found, total, size = solve(loss, sizes, fixed, first["total_file_bytes"])
        return {"map": found, "counts": dict(Counter(found)), "surrogate_kl": total / 1e6, "uniform_q5_k_kl": sum(r[1] for r in loss) / 1e6, "size": size,
                "limit": first["total_file_bytes"], "embedding": embedding, "loss_1e-6": loss}

    solution = steps.do("exact map", exact)
    print("exact map", solution["counts"], "KL", solution["surrogate_kl"], "uniform Q5_K", solution["uniform_q5_k_kl"], "embedding", embedding, flush=True)
    maps = {"llama-uniform-q5_k": ["q5_k"] * BLOCKS, "llama-exact-map": solution["map"], "llama-uniform-q4_k": ["q4_k"] * BLOCKS}
    for name, formats in maps.items():
        steps.do(f"build {name}", lambda: {"tensors": quantize(files[name], check, block_map=formats, embedding=embedding, matrix=True), **pack(files[name])})
    if done["build llama-exact-map"]["total_file_bytes"] > first["total_file_bytes"] + 100_000:
        raise ValueError("The exact map is larger than its limit")
    for name in FILES:
        for part, task, i, spec in panel():
            stem = f"score-{name}-{part}-{task}-{i}"
            steps.do(stem, lambda: score_piece(files[name], stem, part, task, spec, check))
        print("scored", name, datetime.now(fr.LOCAL).strftime("%H:%M"), flush=True)
    def one(row, attempt):
        with quiet():
            return rv.visit(guard, RAW / "visits", row, attempt, {k: done[f"build {row['file']}"][k] for k in ("path", "sha256", "total_file_bytes")})

    rv.run_rows("part3", VISITS, one)


def main():
    if "--self-test" in sys.argv:
        self_test()
        return 0
    names = ("review_llama.py", "review_llama_analysis.py", "review_quality.py", "review_quality_analysis.py")
    code = rv.guarded(run, [OUT / "PLAN.md", *(ROOT / "tools" / n for n in names)])
    print("--- part 3 finished" if code == 0 else f"--- part 3 stopped {code}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
