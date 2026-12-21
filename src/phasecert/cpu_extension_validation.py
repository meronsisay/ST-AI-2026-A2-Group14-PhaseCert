"""Append-only validation panels and replayable scoring for the CPU extension."""

import gzip
import json
from math import exp, log, sqrt
from pathlib import Path
from random import Random
from statistics import stdev

import pyarrow.parquet as pq
from scipy.stats import t

from .config import ROOT
from .cpu_activation import tokenize
from .cpu_quality import PPL, choice_binary, item, parse_choice, parse_ppl, score
from .cpu_study import evaluation_key
from .cpu_study_validation import PLAN, SPEC
from .m2_protocol import check_command, fingerprint, read
from .m2_summary import atomic_text
from .manifest import sha256, write_json

VALIDATION_SEED = 2026121501
WINDOW_COUNT = PPL["chunks"]
WINDOW_LENGTH = PPL["context"]
SPAN_CHARS = 20_000


def relative(path):
    return Path(path).relative_to(ROOT).as_posix()


def source_windows(rows, old_span, index, rng):
    """Yield ordered alternatives with disjoint source rows in this stratum."""
    lo, hi = index*len(rows)//4, (index+1)*len(rows)//4
    start, end = old_span["source_rows"]
    ranges = [(lo, start), (end, hi)]
    options = []
    for first, last in ranges:
        tail = 0
        for offset in range(last-1, first-1, -1):
            tail += len(rows[offset])
            if tail >= SPAN_CHARS and rows[offset].strip():
                options.append((offset, last))
    rng.shuffle(options)
    for start, stop in options:
        last = start
        size = 0
        while size < SPAN_CHARS and last < stop:
            size += len(rows[last])
            last += 1
        yield start, last, "".join(rows[start:last])[:SPAN_CHARS]


def check_payload(spec):
    if sha256(ROOT/spec["path"]) != spec["sha256"]:
        raise ValueError(f"Validation payload changed at {spec['path']}")


def tokens_for(spec, journal):
    stdout, _ = check_command(journal["commands"][spec["token_command_id"]])
    ids = json.loads(stdout)
    windows = [fingerprint(ids[i:i+WINDOW_LENGTH])
               for i in range(0, WINDOW_COUNT*WINDOW_LENGTH, WINDOW_LENGTH)]
    if len(ids) < WINDOW_COUNT*WINDOW_LENGTH or windows != spec["window_sha256"]:
        raise ValueError("Token IDs differ from the frozen validation windows")
    return ids


def prepare(runtime, directory, blocked):
    """Freeze 16 new windows and 128 new items for each applicable task."""
    path = directory/"inputs.json"
    original = read(SPEC)
    if path.is_file():
        supplement = read(path)
        if supplement["original_sha256"] != sha256(SPEC) or supplement["seed"] != VALIDATION_SEED:
            raise ValueError("Expanded validation belongs to a different protocol")
        for dataset in supplement["datasets"].values():
            for spec in dataset.get("spans", [dataset]):
                check_payload(spec)
                if "window_sha256" in spec:
                    tokens_for(spec, runtime.manifest.data)
        return supplement

    used = set(blocked)
    used.update(h for dataset in original["datasets"].values() for span in dataset.get("spans", [])
                for h in span["window_sha256"])
    datasets = {}
    directory.mkdir(parents=True, exist_ok=True)
    for index, (task, dataset) in enumerate(original["datasets"].items()):
        source = ROOT/dataset["source"]
        if dataset["split"] != "validation" or sha256(source) != dataset["source_sha256"]:
            raise ValueError(f"Validation source receipt changed for {task}")
        rng = Random(VALIDATION_SEED + index)
        new = {k: dataset[k] for k in ("repo", "revision", "member", "split", "source", "source_sha256")}
        if "spans" in dataset:
            if task == "c4":
                with gzip.open(source, "rt", encoding="utf-8") as stream:
                    rows = [json.loads(next(stream))["text"] + "\n\n" for _ in range(512)]
            else:
                rows = pq.read_table(source, columns=["text"])["text"].to_pylist()
            new["spans"] = []
            for part, old in enumerate(dataset["spans"]):
                text_path = directory/f"{task}-{part}.txt"
                for start, stop, contents in source_windows(rows, old, part, rng):
                    atomic_text(text_path, contents)
                    receipt = tokenize(runtime, runtime.verify_input(runtime.config["model"]), text_path,
                                       f"extension-{task}-{part}-{start}")
                    ids = receipt["measurement"]
                    windows = [fingerprint(ids[i:i+WINDOW_LENGTH])
                               for i in range(0, WINDOW_COUNT*WINDOW_LENGTH, WINDOW_LENGTH)]
                    if len(ids) >= WINDOW_COUNT*WINDOW_LENGTH and len(set(windows)) == WINDOW_COUNT and not used.intersection(windows):
                        used.update(windows)
                        new["spans"].append({"path": relative(text_path), "sha256": sha256(text_path),
                                            "source_rows": [start, stop], "token_command_id": receipt["command_id"],
                                            "window_sha256": windows})
                        break
                else:
                    raise ValueError(f"No tokenizer-valid disjoint span for {task}, stratum {part}")
        else:
            old_rows = {row["row"] for row in dataset["items"]}
            source_ids = {row["source_id"] for row in dataset["items"]}
            content = {fingerprint([row["prompt"], row["choices"]]) for row in dataset["items"]}
            rows = pq.read_table(source).to_pylist()
            order = list(range(len(rows)))
            rng.shuffle(order)
            items = []
            for offset in order:
                if offset in old_rows:
                    continue
                candidate = item(task, offset, rows[offset])
                key = fingerprint([candidate["prompt"], candidate["choices"]])
                if candidate["source_id"] in source_ids or key in content:
                    continue
                items.append(candidate)
                source_ids.add(candidate["source_id"])
                content.add(key)
                if len(items) == 128:
                    break
            if len(items) != 128:
                raise ValueError(f"Insufficient unique validation items for {task}")
            items.sort(key=lambda row: row["row"])
            binary = directory/f"{task}.bin"
            binary.write_bytes(choice_binary(items))
            new.update(path=relative(binary), sha256=sha256(binary), items=items)
        datasets[task] = new
    result = {"original_sha256": sha256(SPEC), "seed": VALIDATION_SEED, "protocol": PLAN, "datasets": datasets}
    write_json(path, result)
    return result


def native_piece(runtime, artifact, task, spec, tokens_journal, *, verify_only=False):
    check_payload(spec)
    choice = "items" in spec
    ids = None if choice else tokens_for(spec, tokens_journal)
    settings = PLAN["choice_protocol" if choice else "ppl_protocol_per_span"]
    evaluator = sha256(ROOT/"src/phasecert/cpu_quality.py")
    key = evaluation_key(artifact["sha256"], spec["sha256"],
                         runtime.manifest.data["inputs"]["runtime_archive_sha256"],
                         {"task": task, "protocol": settings, "evaluator_sha256": evaluator})
    path = runtime.manifest.raw/"scores"/f"{key}.json"
    if not path.exists():
        if verify_only:
            return None
        model = runtime.verify_input(artifact)
        record = score(runtime, model, artifact["sha256"][:12], task, spec, ids, artifact=artifact)
        write_json(path, {**record, "evaluation_key": key})
    record = read(path)
    out, err = check_command(runtime.manifest.data["commands"][record["command_id"]])
    result = parse_choice(out, spec["items"]) if choice else parse_ppl(out+"\n"+err, ids)
    if record["evaluation_key"] != key or result != record["measurement"]:
        raise ValueError("New validation cache differs from its raw receipt")
    return {"path": relative(path), "sha256": sha256(path), "command_id": record["command_id"],
            "measurement": result}


def native_panel(runtime, artifact, panel, tokens_journal, *, verify_only=False):
    return {task: [native_piece(runtime, artifact, task, spec, tokens_journal, verify_only=verify_only)
                   for spec in data.get("spans", [data])]
            for task, data in panel["datasets"].items()}


def summarize_task(rows):
    """Aggregate token-weighted NLL or exact binary item counts."""
    if not rows:
        raise ValueError("Cannot summarize empty validation data")
    if "ppl" in rows[0] or "nll" in rows[0]:
        totals = []
        for row in rows:
            if "nll" in row:
                totals.append((row["nll"], row["tokens"]))
            else:
                n = len(row["chunks"])*PPL["scored_tokens_per_chunk"]
                totals.append((n*log(row["ppl"]), n))
        nll, count = (sum(column) for column in zip(*totals))
        result = {"value": exp(nll/count), "nll": nll, "tokens": count, "spans": len(rows)}
        if len(set(n for _, n in totals)) == 1 and len(rows) > 1:
            radius = t.ppf(.975, len(rows)-1)*stdev(value/n for value, n in totals)/sqrt(len(rows))
            result["span_t95_ci"] = [exp(nll/count-radius), exp(nll/count+radius)]
        return result
    items = [entry for row in rows for entry in row["items"]]
    if len({entry["source_id"] for entry in items}) != len(items):
        raise ValueError("Validation item IDs overlap")
    correct = sum(entry["correct"] for entry in items)
    n = len(items)
    value = correct/n
    z = 1.959963984540054
    center = (value + z*z/(2*n))/(1+z*z/n)
    radius = z*sqrt(value*(1-value)/n+z*z/(4*n*n))/(1+z*z/n)
    return {"value": value, "correct": correct, "items": n, "wilson95_ci": [center-radius, center+radius]}


def panel_metrics(panel):
    return {task: summarize_task([r["measurement"] for r in rows]) if all(rows) else None
            for task, rows in panel.items()}
