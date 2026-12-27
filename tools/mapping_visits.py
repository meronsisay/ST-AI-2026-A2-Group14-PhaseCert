"""Peak memory of our mixed files with memory mapping on. See runs/mapping_2026_12/PLAN.md.

    python -B tools/mapping_visits.py --build     rebuild missing files with their recorded command
    python -B tools/mapping_visits.py --predict   read every file's tensors and write files.json and predictions.csv
    python -B tools/mapping_visits.py             28 visits and two controls, resumable

The visit itself is tools/review_visits.py, unchanged.
"""

import random
import subprocess
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_visits as rv

base, fr, pr, ROOT, MB = rv.base, rv.fr, rv.pr, rv.ROOT, rv.MB
read, write_json, sha256 = base.read, base.write_json, base.sha256
OUT, MODELS = ROOT / "runs/mapping_2026_12", ROOT / "models/mapping_2026_12"
CAPS = {"A": 1700, "B": 1500}
LAST_START = datetime(2026, 12, 27, 11, 20, tzinfo=fr.LOCAL)
DEADLINE = LAST_START + timedelta(minutes=11)
NAMES = [f"{g}-{s}" for g in "AB" for s in fr.SEEDS]


def rows():
    """Two rounds of all 14 files in two fixed random orders, then one control per group without mapping."""
    plan, rng = [], random.Random(20261227)
    for r in (1, 2):
        order = NAMES[:]
        rng.shuffle(order)
        plan += [{"visit": f"mmap-{n}-{r}", "file": n, "round": r, "mode": "mmap", "context": 1280, "work": "normal"} for n in order]
    return plan + [{"visit": f"control-{g}-{fr.SEEDS[0]}", "file": f"{g}-{fr.SEEDS[0]}", "round": 3, "mode": "none", "context": 1280, "work": "normal"} for g in "AB"]


def record(name):
    """The saved pack record, block map and the earlier peaks without mapping."""
    group, seed = name.split("-")
    if group == "A":
        manifest = read(ROOT / "runs/manifests/cpu-de-budget-v1-1700.json")
        pack = manifest["cases"][seed]["artifacts"][f"s-{seed}-1"]["pack"]
        peaks = [manifest["visits"][f"s-{seed}-1"]["peak_working_set_bytes"]]
        argv = [c["argv"] for c in manifest["commands"] if c.get("job_key") == f"official-pack-{pack['cache_key']}"]
        return {"sha256": pack["sha256"], "file_bytes": pack["total_file_bytes"], "map": pack["unit_map"], "normal_peaks_mb": [p / MB for p in peaks], "argv": argv[0]}
    case = fr.saved_case(1500, int(seed))
    return {"sha256": case["sha256"], "file_bytes": case["file_bytes"], "map": case["precision_map"], "normal_peaks_mb": [v["peak_working_set_bytes"] / MB for v in case["visits"]], "argv": None}


def build():
    MODELS.mkdir(parents=True, exist_ok=True)
    model = ROOT / "models/qwen2.5-1.5b-instruct-fp16.gguf"
    if sha256(model) != "fc89e330deb3fd8fa560f1c0f35a1e2b8da96d59e13445559ed190307a6f5649":
        raise ValueError("The FP16 file differs from its record")
    for name in NAMES[:7]:
        want, target = record(name), MODELS / f"{name}.gguf"
        if target.is_file():
            continue
        argv, building = list(want["argv"]), target.with_suffix(".building")
        if not argv[-3].endswith(".gguf") or argv[-2:] != ["Q4_K_M", "8"] or Path(argv[-4]) != model:
            raise ValueError("The recorded command has another form")
        argv[-3] = str(building)                       # only the output path differs from the recorded command
        with (OUT / f"raw/quantize-{name}.txt").open("wb") as log:
            subprocess.run(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        if building.stat().st_size != want["file_bytes"] or sha256(building) != want["sha256"]:
            raise ValueError(f"{name} differs from its recorded hash. It is left as {building.name} and not used")
        building.replace(target)
        print("built, hash matches", name, datetime.now(fr.LOCAL).strftime("%H:%M:%S"), flush=True)


def find(name, want):
    if name[0] == "A":
        found = [MODELS / f"{name}.gguf"]
    else:
        found = (ROOT / "runs/raw/cpu-de-memory-robustness-v1/environment/gguf-cache").glob("*.gguf")
    for path in found:
        if path.stat().st_size == want["file_bytes"] and sha256(path) == want["sha256"]:
            return path
    raise ValueError(f"{name} is not on disk")


def predict():
    from gguf import GGUFReader
    packs, table = {}, []
    for name in NAMES:
        want = record(name)
        path = find(name, want)
        size, kind = {}, {}
        for t in GGUFReader(path).tensors:
            size[t.name], kind[t.name] = int(t.n_bytes), t.tensor_type.name.lower()
        blocks = [{kind[f"blk.{i}.{m}.weight"] for m in base.MATRICES} for i in range(28)]
        if [set((want["map"][f"blk.{i}"],)) for i in range(28)] != blocks:
            raise ValueError(f"{name}: the tensors differ from the recorded map")
        counts = Counter(b for block in blocks for b in block)
        # repack.cpp: Q4_K matrices with a row count divisible by 8 are copied. All of ours qualify.
        repacked = sum(n for k, n in size.items() if k.startswith("blk.") and kind[k] == "q4_k") / MB
        normal, embedding = fmean(want["normal_peaks_mb"]), size["token_embd.weight"] / MB
        peak, cap = normal - embedding + repacked, CAPS[name[0]]
        packs[name] = {"path": str(path), "sha256": want["sha256"], "total_file_bytes": want["file_bytes"]}
        table.append({"file": name, "limit_mb": cap, **{f"{f}_blocks": counts[f] for f in ("q4_k", "q5_k", "q6_k", "q8_0")}, "file_mb": want["file_bytes"] / MB, "sha256": want["sha256"],
                      "normal_visits": len(want["normal_peaks_mb"]), "normal_peak_mb": normal, "normal_max_peak_mb": max(want["normal_peaks_mb"]), "embedding_mb": embedding, "repacked_copy_mb": repacked,
                      "predicted_peak_mb": peak, "within_mb": 12, "predicted_fits": peak <= cap,
                      "predicted_commit_mb": normal + 57.5 - (sum(size.values()) / MB - repacked), "commit_within_mb": 10})
    write_json(OUT / "files.json", packs)
    with patch.object(pr, "OUT", OUT):
        pr.save_csv("predictions.csv", table)
    for r in table:
        print({k: round(v, 1) if isinstance(v, float) else v for k, v in r.items() if k != "sha256"})


def main():
    if "--build" in sys.argv:
        build()
        return 0
    if "--predict" in sys.argv:
        predict()
        return 0
    packs, frozen, wait = read(OUT / "files.json"), rv.frozen_prompts(), base.Guard.admit

    def admit(self):                                   # waiting for free RAM must not push a start past 11:20
        wait(self)
        if datetime.now(fr.LOCAL) > LAST_START:
            raise TimeoutError("The last start time has passed")

    with patch.multiple(rv, OUT=OUT, DEADLINE=DEADLINE, LAST_START=LAST_START), patch.object(base.Guard, "admit", admit):
        code = rv.guarded(lambda guard: rv.run_rows("mapping", rows(), lambda row, n: rv.visit(guard, OUT / "raw", row, n, packs[row["file"]], frozen), LAST_START),
                          [OUT / "PLAN.md", OUT / "files.json", OUT / "predictions.csv", ROOT / "tools/mapping_visits.py", ROOT / "tools/mapping_analysis.py"])
    print("--- finished" if code == 0 else f"--- stopped {code}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
