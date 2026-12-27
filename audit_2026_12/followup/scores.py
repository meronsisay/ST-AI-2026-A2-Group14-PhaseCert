"""Read-only access to every saved validation receipt, found by its evaluation key. Launches nothing."""
import sys; sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, M, SEEDS, read, draw
from phasecert.cpu_study import evaluation_key
from phasecert.cpu_study_validation import PLAN, SPEC
from phasecert.manifest import sha256

HERE = Path(__file__).resolve().parent
TASKS = ("wikitext2", "c4", "piqa", "hellaswag", "arc_easy")
PPL_TASKS, ACC_TASKS = TASKS[:2], TASKS[2:]
EVALUATOR = sha256(ROOT / "src/phasecert/cpu_quality.py")
RUNTIME = read(M / "p1-p5-blocks.json")["inputs"]["runtime_archive_sha256"]
EXT = [p for p in (ROOT / "runs/raw/cpu-de-extension-v1").rglob("inputs.json")]
PANELS = {"original": read(SPEC)["datasets"], "option_a": read(EXT[0])["datasets"]}
PANEL_FILES = {"original": SPEC, "option_a": EXT[0]}
DIRS = [ROOT / "runs/raw/cpu-study/validation/score-cache",
        ROOT / "runs/raw/cpu-de-prospective/cpu-de-prospective-validation/score-cache",
        *sorted(p for p in (ROOT / "runs/raw").glob("cpu-de-*/scores")),
        *sorted(p for p in (ROOT / "runs/raw").glob("cpu-de-*/*/scores")),
        *sorted(p for p in (ROOT / "runs/raw").glob("cpu-de-*/*/score-cache"))]
INDEX = {}
for d in dict.fromkeys(DIRS):
    for p in d.glob("*.json"): INDEX.setdefault(p.stem, p)

def receipts(artifact, panel, task):
    """One (path, measurement) per span or item file, or None where no receipt exists."""
    data = PANELS[panel][task]; out = []
    for spec in data.get("spans", [data]):
        rule = PLAN["ppl_protocol_per_span" if "spans" in data else "choice_protocol"]
        key = evaluation_key(artifact, spec["sha256"], RUNTIME, {"task": task, "protocol": rule, "evaluator_sha256": EVALUATOR})
        p = INDEX.get(key)
        if p is None: out.append(None); continue
        r = read(p)
        if r["evaluation_key"] != key: raise ValueError(p)
        out.append((p.relative_to(ROOT).as_posix(), r["measurement"]))
    return out

BUDGET = read(M / "cpu-de-budget-v1-results.json")
ANALYSIS = read(M / "cpu-de-prospective-analysis.json")
UNIFORM = {k: v["sha256"] for k, v in read(M / "p1-p5-blocks.json")["uniform_packs"].items()}
def hard(cap, seed): return BUDGET["cases"][str(cap * 1_000_000)][str(seed)]["arms"]["hard_verified"]
def matched(seed, method): return ANALYSIS["draws"][str(seed)]["observations"][method]

if __name__ == "__main__":
    print([str(d.relative_to(ROOT)) for d in dict.fromkeys(DIRS)], len(INDEX), "receipts;", EXT)
    names = {f"uniform {k}": v for k, v in UNIFORM.items()}
    for cap in (1500, 1600, 1700):
        for s in SEEDS: names[f"hard {cap} {s}"] = hard(cap, s)["sha256"]
    for m in ("phasecert_de", "activation"):
        for s in SEEDS: names[f"{m} {s}"] = matched(s, m)["pack"]["sha256"]
    for n, sha in names.items():
        print(f"{n:28s} {sha[:10]}", {p: "".join("%d/%d " % (sum(r is not None for r in x), len(x)) for x in (receipts(sha, p, t) for t in TASKS)) for p in PANELS})
