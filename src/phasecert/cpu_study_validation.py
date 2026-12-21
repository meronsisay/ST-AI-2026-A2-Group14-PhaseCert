"""Freeze a larger validation subset using pinned local source files and tokenizer-only checks."""

import argparse
import gzip
import json
import math
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from filelock import FileLock

from . import ram_pilot as pilot
from .config import ROOT, load_config
from .cpu_activation import tokenize
from .cpu_calibration import PATH as VERIFIED_DRAW
from .cpu_feasibility import PATH as FEASIBILITY
from .cpu_quality import DATASETS, INPUTS, MC, PPL, choice_binary, item, parse_choice, parse_ppl, score
from .cpu_study import RAW, evaluation_key
from .m2_protocol import check_command, fingerprint, read, verify_inputs
from .m2_windows import Awake
from .manifest import sha256, write_json
from .runtime import Runtime

NAME = "cpu-study-validation"
OUTPUT = RAW / "validation"
SPEC = OUTPUT / "inputs.json"
SEED = 2026121207
SPANS = 4
TARGET_CHARS = 20000
ITEMS = 128
C4_PREFIX_ROWS = 512
PLAN = {"seed": SEED, "ppl_windows_per_source": SPANS*PPL["chunks"], "ppl_spans_per_source": SPANS,
        "ppl_protocol_per_span": PPL, "choice_protocol": {**MC, "items_per_task": ITEMS},
        "c4_source_scope": "First 512 records of the pinned validation shard prefix in the existing feasibility cache",
        "choice_sampling": "sample 128 stable validation row indices uniformly without replacement",
        "ppl_sampling": "divide available row order into four strata and select one 20,000-character span per stratum",
        "ppl_aggregation": "exp(mean(log(span PPL))) from equal-target-count spans at reported native precision"}


def select_spans(rows, rng):
    for index in range(SPANS):
        begin, end = index*len(rows)//SPANS, (index+1)*len(rows)//SPANS
        lengths = [0]
        for value in rows[begin:end]:
            lengths.append(lengths[-1]+len(value))
        eligible = [start for start in range(begin, end)
                    if rows[start].strip() and lengths[-1]-lengths[start-begin] >= TARGET_CHARS]
        if not eligible:
            raise ValueError(f"Validation stratum {index} cannot fill a perplexity span")
        start = rng.choice(eligible)
        stop = start
        while lengths[stop-begin]-lengths[start-begin] < TARGET_CHARS:
            stop += 1
        yield start, stop, "".join(rows[start:stop])[:TARGET_CHARS]


def payload(name, contents):
    path = OUTPUT / name
    if not path.exists():
        path.write_bytes(contents)
    if path.read_bytes() != contents:
        raise ValueError(f"Frozen validation payload changed for {name}")
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path)}


def prepare(runtime, signed):
    old, prior, draw = read(INPUTS), read(FEASIBILITY), read(VERIFIED_DRAW)
    if sha256(INPUTS) != prior["heldout_inputs"]["sha256"]:
        raise ValueError("Saved validation source manifest changed")
    blocked = set(draw["draw"]["old_windows"] + draw["draw"]["windows"])
    model = runtime.verify_input(signed["config"]["model"])
    datasets = {}
    for offset, (task, (repo, revision, member)) in enumerate(DATASETS.items()):
        original = old["datasets"][task]
        if ((original["repo"], original["revision"], original["member"], original["split"]) != (repo, revision, member, "validation")
                or sha256(ROOT/original["source"]) != original["source_sha256"]):
            raise ValueError(f"Pinned validation source changed for {task}")
        rng = random.Random(SEED + offset)
        source = ROOT / original["source"]
        record = {key: original[key] for key in ("repo", "revision", "member", "split", "source", "source_sha256")}
        if task in ("wikitext2", "c4"):
            if task == "c4":
                with gzip.open(source, "rt", encoding="utf-8") as stream:
                    documents = [json.loads(next(stream)) for _ in range(C4_PREFIX_ROWS)]
                rows = [r["text"] + "\n\n" for r in documents]
            else:
                rows = pq.read_table(source, columns=["text"])["text"].to_pylist()
            record["spans"] = []
            for span, (start, stop, text) in enumerate(select_spans(rows, rng)):
                blob = payload(f"{task}-{span}.txt", text.encode("utf-8"))
                receipt = tokenize(runtime, model, ROOT/blob["path"], f"study-{task}-{span}")
                n = PPL["chunks"]*PPL["context"]
                ids = receipt["measurement"][:n]
                windows = [fingerprint(ids[i:i+PPL["context"]]) for i in range(0, n, PPL["context"])]
                if len(ids) != n or set(windows) & blocked or len(set(windows)) != PPL["chunks"]:
                    raise ValueError(f"Validation span {blob['path']} has too few tokens or duplicate windows")
                blocked.update(windows)
                record["spans"].append({**blob, "source_rows": [start, stop], "token_command_id": receipt["command_id"],
                                       "window_sha256": windows})
        else:
            rows = pq.read_table(source).to_pylist()
            indices = sorted(rng.sample(range(len(rows)), ITEMS))
            items = [item(task, i, rows[i]) for i in indices]
            record.update(payload(f"{task}.bin", choice_binary(items)), items=items)
            record["label_counts"] = dict(Counter(str(r["answer"]) for r in items))
        datasets[task] = record
    frozen = {"protocol": PLAN, "sources_manifest_sha256": sha256(INPUTS), "datasets": datasets}
    if SPEC.exists() and read(SPEC) != frozen:
        raise ValueError("Saved validation manifest changed")
    write_json(SPEC, frozen)
    print("Froze two 16-window PPL subsets and three 128-item accuracy subsets. Only the tokenizer ran.")


def evaluate(runtime, artifact, *, verify_only=False, output_dir=OUTPUT, archived=None):
    journal, manifest = runtime.manifest, read(SPEC)
    if manifest["protocol"] != PLAN or manifest["sources_manifest_sha256"] != sha256(INPUTS):
        raise ValueError("Saved validation protocol changed")
    path = runtime.verify_input(artifact)
    cache = output_dir / "score-cache"
    cache.mkdir(parents=True, exist_ok=True)
    archived_journal = archived[0] if archived else journal.data
    scorer_digest = sha256(ROOT / "src/phasecert/cpu_quality.py")
    results = {}
    for task, record in manifest["datasets"].items():
        pieces = record.get("spans", [record])
        receipts = []
        for part, spec in enumerate(pieces):
            if sha256(ROOT/spec["path"]) != spec["sha256"]:
                raise ValueError(f"Frozen validation payload changed for {task}")
            protocol = PLAN["ppl_protocol_per_span"] if "spans" in record else PLAN["choice_protocol"]
            key = evaluation_key(artifact["sha256"], spec["sha256"], journal.data["inputs"]["runtime_archive_sha256"],
                                 {"task": task, "protocol": protocol, "evaluator_sha256": scorer_digest})
            ids = None
            if "spans" in record:
                out, _ = check_command(archived_journal["commands"][spec["token_command_id"]])
                ids = json.loads(out.strip())
                n = PPL["context"]
                if [fingerprint(ids[i:i+n]) for i in range(0, n*PPL["chunks"], n)] != spec["window_sha256"]:
                    raise ValueError(f"Validation token identities changed for {task}")
            receipt_path = cache/f"{key}.json"
            archived_path = archived[1] / "score-cache" / receipt_path.name if archived else None
            source = receipt_path if receipt_path.is_file() else archived_path
            reused = source is not None and source.is_file()
            if reused:
                receipt = read(source)
                commands = journal.data["commands"] if source == receipt_path else archived_journal["commands"]
                out, err = check_command(commands[receipt["command_id"]])
                parsed = parse_choice(out, spec["items"]) if ids is None else parse_ppl(out+"\n"+err, ids)
                if receipt["evaluation_key"] != key or parsed != receipt["measurement"]:
                    raise ValueError(f"Deterministic cache receipt changed for {task}")
            else:
                if verify_only:
                    raise ValueError(f"Missing verified validation score for {path.name} / {task}-{part}")
                measurement = score(runtime, path, path.stem[:12], f"{task}-{part}", spec, ids, artifact=artifact)
                receipt = {**measurement, "evaluation_key": key}
                write_json(receipt_path, receipt)
            receipts.append({**receipt, "reused": reused,
                             **({"cache_receipt": (source if reused else receipt_path).relative_to(ROOT).as_posix()}
                                if archived else {})})
        value = (math.exp(sum(math.log(row["measurement"]["ppl"]) for row in receipts)/len(receipts))
                 if "spans" in record else receipts[0]["measurement"]["accuracy"])
        results[task] = {"ppl" if "spans" in record else "accuracy": value, "receipts": receipts}
    output = output_dir / f"{artifact['sha256']}-scores.json"
    saved = {"artifact": artifact, "validation_manifest_sha256": sha256(SPEC), "results": results}
    if verify_only:
        previous = read(output)
        for data in (previous, saved):
            for task in data["results"].values():
                for receipt in task["receipts"]:
                    receipt.pop("reused", None)
        if previous != saved:
            raise ValueError(f"Saved aggregate scores differ from raw receipts for {path.name}")
    else:
        write_json(output, saved)
    print(f"Verified deterministic scores for {path.name} in {output.relative_to(ROOT)}")
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--evaluate-gguf", type=Path)
    modes.add_argument("--phasecert-de-final", action="store_true", help="evaluate distinct artifacts from the completed native study")
    parser.add_argument("--model-sha256", help="expected digest of the explicit evaluation artifact")
    parser.add_argument("--verify-only", action="store_true", help="replay saved quality receipts without launching inference")
    args = parser.parse_args()
    if bool(args.evaluate_gguf) != bool(args.model_sha256):
        parser.error("--evaluate-gguf and --model-sha256 must be supplied together")
    if args.verify_only and not (args.evaluate_gguf or args.phasecert_de_final):
        parser.error("--verify-only requires an evaluation mode")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = ROOT/"runs/manifests"/f"{NAME}.json"
    signed = read(pilot.SIGNOFF)
    config = load_config()
    with FileLock(str(RAW/"runner.lock"), timeout=0), Awake() as guard:
        journal = pilot.PilotJournal(config, sha256(pilot.SIGNOFF), signed["frozen_prompt_token_ids"],
                                     name=NAME, raw=OUTPUT, path=path, plan=PLAN)
        journal.guard = guard
        runtime = Runtime(config, journal)
        verify_inputs(runtime)
        if journal.data["inputs"] != signed["inputs"]:
            raise ValueError("Validation tokenizer runtime or checkpoint differs")
        if args.evaluate_gguf:
            evaluate(runtime, {"path": str(args.evaluate_gguf.resolve()), "sha256": args.model_sha256},
                     verify_only=args.verify_only)
        elif args.phasecert_de_final:
            from .cpu_de_final import study_artifacts

            observations, _ = study_artifacts()
            order = ("phasecert_de", "activation", "q5_k", "q4_k", "q8_0", "fp16")
            unique = {}
            for _, _, _, _, artifact, _ in sorted(observations, key=lambda row: order.index(row[0])):
                if artifact:
                    unique.setdefault(artifact["sha256"], artifact)
            failures = []
            for artifact in unique.values():
                try:
                    evaluate(runtime, {"path": str((ROOT / artifact["path"]).resolve()), "sha256": artifact["sha256"]},
                             verify_only=args.verify_only)
                except RuntimeError as error:
                    if args.verify_only or not str(error).startswith("Two invalid attempts for "):
                        raise
                    guard.check()
                    failures.append(f"{artifact['sha256'][:12]}: {error}")
                    print(failures[-1], flush=True)
            if failures:
                raise SystemExit(2)
        else:
            prepare(runtime, signed)


if __name__ == "__main__":
    main()
