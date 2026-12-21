"""Prepare pinned held-out feasibility inputs and score them with llama-perplexity."""

import gzip
import io
import json
import math
import re
import struct
from urllib.request import Request, urlopen

import pyarrow.parquet as pq

from .config import ROOT
from .cpu_activation import tokenize
from .cpu_feasibility import RAW
from .m2_protocol import check_command, fingerprint, read, verified_command
from .manifest import sha256, write_json

DATA = RAW / "heldout"
INPUTS = DATA / "inputs.json"
DATASETS = {
    "wikitext2": ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3", "wikitext-2-raw-v1/validation-00000-of-00001.parquet"),
    "c4": ("allenai/c4", "1588ec454efa1a09f29cd18ddd04fe05fc8653a2", "en/c4-validation.00000-of-00008.json.gz"),
    "piqa": ("baber/piqa", "142f6d7367fd9877f0fb3b5734ea6a545f54cdd1", "piqa_validation.parquet"),
    "hellaswag": ("Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76", "data/validation-00000-of-00001.parquet"),
    "arc_easy": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", "ARC-Easy/validation-00000-of-00001.parquet"),
}
PPL = {"context": 512, "chunks": 4, "scored_tokens_per_chunk": 255,
       "version": "phasecert-ppl-v1 / llama.cpp b12900 nonoverlapping windows, second-half scoring"}
MC = {"items_per_task": 6, "fewshot": 0, "version": "phasecert-llamacpp-mc-v1",
      "scoring": "llama.cpp b12900 mean log likelihood of divergent suffix tokens; first option wins exact ties",
      "context_per_sequence": 512}


def get_input(source, path, *, prefix=False):
    if not path.exists():
        request = Request(source, headers={"Range": "bytes=0-2097151"} if prefix else {})
        with urlopen(request, timeout=35) as response:
            payload = response.read(2*1024**2 if prefix else 32*1024**2 + 1)
        if not payload or (not prefix and len(payload) > 32*1024**2):
            raise ValueError(f"Unexpected download length for {path.name}")
        partial = path.with_suffix(".tmp")
        partial.write_bytes(payload)
        partial.replace(path)
    return sha256(path)


def item(task, index, row):
    if task == "piqa":
        prompt, choices, answer = f"Question: {row['goal']}\nAnswer:", [row["sol1"], row["sol2"]], int(row["label"])
        source_id = index
    elif task == "hellaswag":
        def clean(text):
            return re.sub(r"\s+", " ", re.sub(r"\[[^\]]*\]", "", text.replace("[title]", ". "))).strip()
        prompt = clean(f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}")
        choices, answer, source_id = [clean(x) for x in row["endings"]], int(row["label"]), row["ind"]
    else:
        prompt = f"Question: {row['question']}\nAnswer:"
        choices, answer, source_id = row["choices"]["text"], row["choices"]["label"].index(row["answerKey"]), row["id"]
    if not prompt or len(choices) < 2 or not all(choices) or not 0 <= answer < len(choices):
        raise ValueError(f"Bad validation item {task}:{index}")
    return {"row": index, "source_id": source_id, "prompt": prompt, "choices": choices, "answer": answer}


def choice_binary(items):
    def string(value):
        raw = value.encode("utf-8")
        return struct.pack("<I", len(raw)) + raw

    records, pointers = [], []
    offset = 4 * (1 + len(items))
    for record in items:
        choices, answer = record["choices"], record["answer"]
        labels = [int(i == answer) for i in range(len(choices))]
        binary = (string(record["prompt"]) + struct.pack("<I", len(choices))
                  + b"".join(map(string, choices)) + struct.pack(f"<{len(choices)}iI", *labels, 0))
        pointers.append(offset)
        records.append(binary)
        offset += len(binary)
    return struct.pack(f"<{1+len(items)}I", len(items), *pointers) + b"".join(records)


def prepare():
    """Only download immutable source revisions. No model or reserved TEST access."""
    DATA.mkdir(parents=True, exist_ok=True)
    results = {}
    for task, (repo, revision, member) in DATASETS.items():
        try:
            url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{member}"
            source = DATA / (f"{task}.gzip-prefix" if task == "c4" else f"{task}.parquet")
            digest = get_input(url, source, prefix=task == "c4")
            info = {"repo": repo, "revision": revision, "split": "validation", "member": member,
                    "url": url, "source": source.relative_to(ROOT).as_posix(), "source_sha256": digest,
                    "source_scope": "up to first 2 MiB compressed" if task == "c4" else "complete parquet"}
            if task == "c4":
                with gzip.GzipFile(fileobj=io.BytesIO(source.read_bytes())) as data:
                    rows = [json.loads(data.readline()) for _ in range(16)]
                stimulus = "\n\n".join(row["text"] for row in rows)[:32768].encode("utf-8")
                info["source_rows"] = [{"row": i, "url": r["url"], "timestamp": r["timestamp"]} for i, r in enumerate(rows)]
            elif task == "wikitext2":
                rows = pq.read_table(source, columns=["text"])["text"].to_pylist()
                stimulus = "".join(rows[:256])[:32768].encode("utf-8")
                info["source_rows"] = list(range(min(len(rows), 256)))
            else:
                first = next(pq.ParquetFile(source).iter_batches(batch_size=MC["items_per_task"]))
                info["items"] = [item(task, i, row) for i, row in enumerate(first.to_pylist())]
                if len(info["items"]) != MC["items_per_task"]:
                    raise ValueError(f"Not enough validation rows for {task}")
                stimulus = choice_binary(info["items"])
            benchmark = DATA / f"{task}.{'bin' if 'items' in info else 'txt'}"
            benchmark.write_bytes(stimulus)
            info.update(path=benchmark.relative_to(ROOT).as_posix(), sha256=sha256(benchmark))
            results[task] = info
        except (OSError, ValueError, KeyError, StopIteration) as exc:
            results[task] = {"repo": repo, "revision": revision, "split": "validation", "error": str(exc)}
        write_json(INPUTS, {"datasets": results, "ppl_protocol": PPL, "mc_protocol": MC})
        print(task, results[task].get("error", "ready"), flush=True)


def parse_ppl(log, ids):
    all_points = re.findall(r"\[(\d+)\](\d+(?:\.\d+)?),", log)
    final = re.findall(r"Final estimate: PPL = (\d+(?:\.\d+)?) \+/- (\d+(?:\.\d+)?)", log)
    if [int(n) for n, _ in all_points] != list(range(1, PPL["chunks"]+1)) or len(final) != 1:
        raise ValueError("Perplexity raw output is incomplete or had unexpected chunk counts")
    result = [{"chunk": i, "tokens_sha256": fingerprint(ids[i*512:(i+1)*512]), "cumulative_ppl": float(ppl)}
              for i, (_, ppl) in enumerate(all_points)]
    return {"ppl": float(final[0][0]), "evaluator_error": float(final[0][1]), "chunks": result}


def parse_choice(log, items):
    points = re.findall(r"(?m)^(\d+)\t(\d+(?:\.\d+)?)\s*$", log)
    count, prev = len(items), 0
    if [int(n) for n, _ in points] != list(range(1, count+1)):
        raise ValueError("Multiple-choice raw output is incomplete or reordered")
    results = []
    for entry, (n, p) in zip(items, points):
        exact = int(n) * float(p) / 100
        running = round(exact)
        if not math.isclose(exact, running, abs_tol=1e-7) or running-prev not in (0, 1):
            raise ValueError("Multiple-choice cumulative score cannot be decoded")
        results.append({"row": entry["row"], "source_id": entry["source_id"], "correct": running-prev})
        prev = running
    return {"accuracy": prev/count, "correct": prev, "items": results}


def score(runtime, model, name, task, spec, ids, *, artifact=None):
    choice = "items" in spec
    opts = (["--multiple-choice", "--multiple-choice-tasks", "0"] if choice
            else ["--chunks", str(PPL["chunks"])])
    path = ROOT/spec["path"]
    # Recover earlier valid receipts when Windows text I/O leaves the binary payload unchanged.
    payload = path.read_bytes() if choice else b""
    file_flag = "--binary-file" if b"\x1a" in payload or b"\r\n" in payload else "-f"
    args = ["-m", str(model), file_flag, str(path), "-c", "512", "-b", "512", "-ub", "512",
            "-t", "8", "-tb", "8", "-ngl", "0", "--load-mode", "none", "--offline", "--no-warmup", *opts]
    packed = artifact or runtime.manifest.data["pilot_artifacts"][name]
    key = fingerprint({"kind": "heldout quality", "args": args, "sha256": spec["sha256"],
                       "model_sha256": packed["sha256"],
                       "protocol": MC if "items" in spec else PPL})

    def parse(command):
        out, err = check_command(command)
        if command["argv"][1:] != args:
            raise ValueError("Scoring command differs from pinned arguments")
        if "items" in spec:
            return parse_choice(out, spec["items"])
        if "tokenizing the input .." not in err and "calculating perplexity" not in err:
            raise ValueError("Native PPL scorer did not confirm input processing")
        return parse_ppl(out + "\n" + err, ids)

    runtime.manifest.guard.check()
    return verified_command(runtime, key, lambda: runtime.run("perplexity", args, label=f"heldout-{name}-{task}", check=False), parse)


def run(runtime, signed):
    journal = runtime.manifest
    prepared = read(INPUTS)
    if prepared["ppl_protocol"] != PPL or prepared["mc_protocol"] != MC:
        raise ValueError("Prepared quality inputs use a different scoring protocol")
    journal.data["heldout_inputs"] = {"path": INPUTS.relative_to(ROOT).as_posix(), "sha256": sha256(INPUTS)}
    train = (ROOT / runtime.config["quality"]["train"]["path"]).read_text(encoding="utf-8")
    fp16 = runtime.verify_input(runtime.config["model"])
    calibration = tokenize(runtime, fp16, ROOT/runtime.config["quality"]["train"]["path"], "heldout-train-overlap")
    chunk_hashes = {fingerprint(calibration["measurement"][i:i+512]) for i in range(0, 20*512, 512)}
    scores = journal.data.setdefault("heldout_quality", {})
    for task, (repo, revision, member) in DATASETS.items():
        spec = prepared["datasets"][task]
        if "error" in spec:
            scores[task] = {"error": spec["error"]}
            journal.save()
            continue
        if ((spec["repo"], spec["revision"], spec["member"], spec["split"]) != (repo, revision, member, "validation")
                or sha256(ROOT/spec["path"]) != spec["sha256"] or sha256(ROOT/spec["source"]) != spec["source_sha256"]):
            raise ValueError(f"Held-out source or benchmark payload differs for {task}")
        ids = None
        if "items" in spec:
            if any(row["prompt"]+" "+row["choices"][row["answer"]] in train for row in spec["items"]):
                raise ValueError(f"An exact formatted {task} item appeared in WikiText TRAIN")
        else:
            tokenized = tokenize(runtime, fp16, ROOT/spec["path"], f"heldout-tokenize-{task}")
            ids = tokenized["measurement"][:PPL["chunks"]*512]
            if (len(ids) != PPL["chunks"]*512 or
                    any(fingerprint(ids[i:i+512]) in chunk_hashes for i in range(0, len(ids), 512))):
                raise ValueError(f"Too few held-out {task} tokens or exact TRAIN chunk overlap")
        scores[task] = {"separation": "validation provenance and exact TRAIN duplicate check"}
        for name in ("phasecert", "q5_k"):
            model = runtime.verify_input(journal.data["pilot_artifacts"][name])
            scores[task][name] = score(runtime, model, name, task, spec, ids)
            journal.save()
            print(f"{task} {name}: saved", flush=True)


if __name__ == "__main__":
    prepare()
