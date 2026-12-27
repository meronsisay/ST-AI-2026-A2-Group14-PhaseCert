"""Part A: four Llama files on every complete window of the WikiText-2 test split.

    python -B tools/last_llama.py --build   rebuild the four files of Part 3 and count the windows
    python -B tools/last_llama.py           score them, resumable
"""

import json
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import last_common as lc
import review_llama as rl
import review_quality as rq

OUT, MODELS, RAW = lc.OUT, lc.MODELS, lc.OUT / "raw/part-a"
ORDER = ("llama-q5_k_m", "llama-exact-map", "llama-uniform-q5_k", "llama-uniform-q4_k")
LONGEST = timedelta(minutes=30)


def build():
    done = lc.read(lc.ROOT / "runs/review_2026_12/part3.json")["done"]
    embedding, rl.RAW = done["exact map"]["embedding"], RAW
    if lc.sha256(rl.FP16["path"]) != rl.FP16["sha256"] or lc.sha256(rl.MATRIX) != done["importance matrix"]["sha256"]:
        raise ValueError("The FP16 file or the importance matrix differs from its record")
    maps = {"llama-uniform-q5_k": ["q5_k"] * 16, "llama-exact-map": done["exact map"]["map"], "llama-uniform-q4_k": ["q4_k"] * 16}
    packs = {}
    for name in ORDER:
        target, want = MODELS / f"{name}.gguf", done[f"build {name}"]
        if not target.is_file():
            if name in maps:
                rl.quantize(target, lambda: None, block_map=maps[name], embedding=embedding, matrix=True)
            else:
                rl.quantize(target, lambda: None, kind="Q5_K_M", matrix=True)
        packs[name] = rl.pack(target)
        if packs[name]["sha256"] != want["sha256"]:
            raise ValueError(f"{name} differs from its recorded hash")
        print("built, hash matches", name, lc.clock().strftime("%H:%M:%S"), flush=True)
    lc.write_json(OUT / "part_a_files.json", {k: {"file": v["path"].rsplit("\\", 1)[-1], "sha256": v["sha256"], "total_file_bytes": v["total_file_bytes"]} for k, v in packs.items()})
    if lc.sha256(rq.TEST) != rq.TEST_SHA:
        raise ValueError("The test text differs from its recorded hash")
    text, _ = rl.tool("llama-tokenize", ["-m", rl.FP16["path"], "-f", rq.TEST, "--ids", "--no-parse-special", "--offline", "--log-disable"], "tokens", lambda: None, 120)
    tokens = json.loads(text[text.rindex("["):])
    lc.write_json(OUT / "part_a_windows.json", {"text": "data/wiki.test.raw", "sha256": rq.TEST_SHA, "tokens": len(tokens), "windows": len(tokens) // 512, "unused_tail_tokens": len(tokens) % 512})
    print(len(tokens), "tokens,", len(tokens) // 512, "windows")


def run(guard):
    windows, packs, path = lc.read(OUT / "part_a_windows.json")["windows"], lc.read(OUT / "part_a_files.json"), OUT / "part_a_scores.json"
    saved = lc.read(path) if path.is_file() else {}
    for name in ORDER:
        tries = saved.setdefault(name, [])
        while not any(t["status"] == "completed" for t in tries) and len(tries) < 2:
            if lc.left() < LONGEST:
                raise TimeoutError("Not enough time for another file")
            model = MODELS / packs[name]["file"]
            try:
                guard.admit()
                if lc.sha256(model) != packs[name]["sha256"]:
                    raise ValueError("The file differs from its recorded hash")
                got = rq.score(model, rq.TEST, windows, RAW / f"{name}-attempt{len(tries) + 1}", guard.check)
                got.pop("arguments")
                found = {"status": "completed", "file_sha256": packs[name]["sha256"], **got}
            except (lc.fr.PowerBlocked, lc.fr.SessionPause, TimeoutError):
                raise
            except Exception as error:
                found = {"status": "invalid", "reason": f"{type(error).__name__}: {error}"}
            tries.append(found)
            lc.write_json(path, saved)
            print(name, found["status"], found.get("ppl", found.get("reason")), f"{found.get('seconds', 0) / 60:.1f} min", lc.clock().strftime("%H:%M"), flush=True)


def main():
    if "--build" in sys.argv:
        build()
        return 0
    code = lc.guarded(run, [OUT / "part_a_files.json", OUT / "part_a_windows.json", *(lc.ROOT / "tools" / n for n in ("last_llama.py", "last_llama_analysis.py", "review_quality.py", "review_llama.py", "review_quality_analysis.py"))], 30)
    print("--- part A finished" if code == 0 else f"--- part A stopped {code}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
