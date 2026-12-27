"""Read-only helpers shared by the audit scripts. Nothing here writes outside audit_2026_12/."""
import json, csv, sys, hashlib
from pathlib import Path
from collections import Counter
from functools import lru_cache
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
M = ROOT / "runs/manifests"
sys.path.insert(0, str(ROOT / "src"))
FMT = ("q4_k", "q5_k", "q6_k", "q8_0")
SEEDS = (2026121603, 2026121604, 2026121605, 2026121606, 2026121607, 2026121609, 2026121610)
def read(p): return json.loads(Path(p).read_text(encoding="utf8"))
def counts(m):
    c = Counter(m.values()); return "/".join(str(c[f]) for f in FMT)
def fp(o): return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()
def write_csv(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
def table(rows, keys=None):
    keys = keys or list(dict.fromkeys(k for r in rows for k in r))
    print("| " + " | ".join(keys) + " |"); print("|" + "---|" * len(keys))
    for r in rows: print("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |")
@lru_cache(None)
def draw(seed): return read(M / f"cpu-de-prospective-seed-{seed}.json")
