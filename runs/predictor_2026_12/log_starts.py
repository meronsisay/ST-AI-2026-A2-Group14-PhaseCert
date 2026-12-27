"""Log-only starts of the smallest format (Q4_K) to read the KV, compute and output buffer sizes. No peak is read."""
import glob, json, re, subprocess, sys, time
from pathlib import Path
R = Path(__file__).resolve().parents[2]
B = R / "tools/llama.cpp/b12900"
FILES = {"1.5b": glob.glob(str(R / "runs/raw/m1-foundation/*/q4_k.gguf"))[0], "3b": str(R / "models/reframe_2026_12/3b-q4_k.gguf"),
         "llama-1b": str(R / "models/predictor_2026_12/llama-q4_k.gguf")}
CASES = {"1.5b": [(1280, 1), (2048, 1), (4096, 1), (8192, 1), (2560, 2), (5120, 4), (8192, 2)], "3b": [(1280, 1), (4096, 1), (8192, 2)],
         "llama-1b": [(1280, 1)]}
out = R / "runs/predictor_2026_12/log_starts.json"
rows = json.loads(out.read_text()) if out.is_file() else []
for m in sys.argv[1:]:
    for c, n in CASES[m]:
        a = [str(B / "llama-server.exe"), "-m", FILES[m], "--host", "127.0.0.1", "--port", "18761", "--load-mode", "none", "-t", "8", "-tb", "8", "-ngl", "0",
             "-np", str(n), "-c", str(c), "-b", "2048", "-ub", "512", "-ctk", "f16", "-ctv", "f16", "--cache-ram", "0", "--cache-reuse", "0", "--no-context-shift",
             "--no-warmup", "--spec-type", "none", "--no-ui", "--offline", "-fit", "off", "-lv", "4"]
        log = R / f"runs/predictor_2026_12/raw/log-start-{m}-c{c}-np{n}.txt"
        log.parent.mkdir(exist_ok=True)
        with log.open("wb") as f:
            p = subprocess.Popen(a, stdout=f, stderr=f)
            end = time.time() + 60
            while time.time() < end and p.poll() is None:
                t = log.read_text("utf-8", "replace")
                if re.search(r"compute buffer size", t) and "threadpool init" in t: break
                time.sleep(.2)
            p.kill(); p.wait()
        t = log.read_text("utf-8", "replace")
        g = lambda k: round(sum(float(x) for x in re.findall(rf"CPU\S*\s+{k} buffer size =\s+([\d.]+)", t)), 2)
        rows.append({"model": m, "context": c, "slots": n, "kv_mib": g("KV"), "compute_mib": g("compute"), "output_mib": g("output"),
                     "flags": re.findall(r"(?:flash_attn|kv_unified|n_ctx_seq|n_ubatch)\s+= *\S+", t)})
        print(rows[-1])
out.write_text(json.dumps(rows, indent=1))
