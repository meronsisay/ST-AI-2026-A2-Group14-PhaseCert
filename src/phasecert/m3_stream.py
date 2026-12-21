"""Measure client-visible token arrival on the pinned native llama-server stream."""

import http.client
import json
import os
import socket
import subprocess
from pathlib import Path
from time import perf_counter, perf_counter_ns, sleep

from .bench import summarize
from .config import ROOT
from .manifest import now, sha256, write_json
from .m2_protocol import M2Runtime, check_command, fingerprint, read, verified_command
from .m2_windows import peak_memory

GEN = 64
CONTEXT = 1280
REPETITIONS = 2
SEEDS = 307
PROMPTS = {
    "dev-short-ledger": ("short", 128, "A local library records the date, title and shelf number for each returned book. "),
    "dev-short-route": ("short", 128, "The morning route visits the depot, the market, the bridge and the train station in that order. "),
    "dev-long-inventory": ("long", 1024, "The inventory sheet lists the crate ID, unit count, unit weight and storage bay for each delivery. "),
    "dev-long-garden": ("long", 1024, "The garden log describes soil moisture, seed varieties, shading, harvest dates and weekly watering. "),
}
PROMPT_SUFFIX = "\nContinue the report in English using ordinary ASCII text.\nReport:"
MEASUREMENT = {"instrumentation_revision": 3,
               "workloads": {name: {"workload": w, "tokens": n, "source": body, "suffix": PROMPT_SUFFIX}
                            for name, (w, n, body) in PROMPTS.items()},
               "generated_tokens": GEN, "context": CONTEXT, "repeats_per_prompt": REPETITIONS,
               "warmup": "one full request for the first short and first long prompt in every fresh process",
               "request_boundary": "client perf_counter_ns immediately before HTTP POST on an already connected socket",
               "first_token_boundary": "client clock upon reading the first SSE data line with one token ID",
               "tpot": "elapsed between first and last token arrival divided by observed token intervals",
               "statistic": "mean of four request observations per workload",
               "seed": SEEDS, "temperature": 0, "ignore_eos": True, "speculative_decoding": "none",
               "cache": "erase slot 0 before every request, cache_prompt false, cache RAM and reuse disabled",
               "memory": "fresh process lifetime through last measured response, read live and cross-check after exit"}


def api(port, path, payload=None, *, timeout=30):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        body = json.dumps(payload).encode() if payload is not None else None
        connection.request("POST" if payload is not None else "GET", path, body,
                           {"Content-Type": "application/json", "Connection": "close"})
        with connection.getresponse() as response:
            body = response.read()
            if response.status != 200:
                raise RuntimeError(f"{path} returned HTTP {response.status}: {body[:300]!r}")
            return json.loads(body)
    finally:
        connection.close()


def tokenize(port):
    tokens = {}
    for key, (_, size, text) in PROMPTS.items():
        ids = api(port, "/tokenize", {"content": text*96, "add_special": False, "parse_special": False})["tokens"]
        suffix = api(port, "/tokenize", {"content": PROMPT_SUFFIX, "add_special": False, "parse_special": False})["tokens"]
        if len(ids) < size or not 0 < len(suffix) < size:
            raise ValueError("Development prompt tokenization does not meet its frozen length")
        tokens[key] = ids[:size-len(suffix)] + suffix
    return tokens


def request(port, record, tokens):
    record["reset"] = api(port, "/slots/0?action=erase", {})
    body = json.dumps({"prompt": tokens, "stream": True, "return_tokens": True, "cache_prompt": False,
                       "n_predict": GEN, "id_slot": 0, "seed": SEEDS, "temperature": 0,
                       "ignore_eos": True}).encode()
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        connection.connect()
        record["start_ns"] = perf_counter_ns()
        connection.request("POST", "/completion", body,
                           {"Content-Type": "application/json", "Accept": "text/event-stream", "Connection": "close"})
        with connection.getresponse() as response:
            record["http_status"] = response.status
            record["content_type"] = response.getheader("content-type", "")
            if response.status != 200 or "text/event-stream" not in record["content_type"]:
                raise ValueError(f"Completion did not return SSE: {response.status} {response.read()[:300]!r}")
            while True:
                line = response.readline()
                arrival = perf_counter_ns()
                if not line:
                    break
                if line.strip():
                    record["frames"].append([arrival, line.decode("utf-8").rstrip("\r\n")])
    finally:
        connection.close()


def parse_request(record, token_count):
    if record["http_status"] != 200 or "text/event-stream" not in record["content_type"] or record["reset"]["id_slot"] != 0:
        raise ValueError("Request or reset metadata does not match protocol")
    arrivals, ids = [], []
    final = None
    for arrival, line in record["frames"]:
        if line.startswith(":") or line == "data: [DONE]":
            continue
        if not line.startswith("data: "):
            raise ValueError("Unexpected SSE framing")
        event = json.loads(line[6:])
        if final is not None:
            raise ValueError("Unexpected data after the terminal event")
        if event.get("stop") is True:
            final = event
        else:
            values = event["tokens"]
            if event.get("stop") is not False or len(values) != 1 or type(values[0]) is not int:
                raise ValueError("Streaming frame does not identify exactly one token")
            if arrival <= (arrivals[-1] if arrivals else record["start_ns"]):
                raise ValueError("Client token arrival clock is not increasing")
            arrivals.append(arrival)
            ids.append(values[0])
    if final is None or (len(ids), final["timings"]["predicted_n"]) != (GEN, GEN):
        raise ValueError("Stream and terminal token counts differ from the fixed generation length")
    if (final["timings"]["prompt_n"] != token_count or final["tokens_evaluated"] != token_count
            or final["timings"].get("cache_n", 0) != 0 or final.get("truncated") or final["stop_type"] != "limit"):
        raise ValueError(f"Prompt length, cache or stop mode differs: {final['timings']}")
    settings = final["generation_settings"]
    if (settings["n_predict"] != GEN or settings["seed"] != SEEDS or settings["temperature"] != 0
            or settings["ignore_eos"] is not True or settings["stream"] is not True
            or set(settings["speculative.types"].split(",")) != {"none"} or settings["grammar"]):
        raise ValueError("Terminal generation settings differ from the request protocol")
    return {"ttft_ms": (arrivals[0]-record["start_ns"])/1e6,
            "tpot_ms": (arrivals[-1]-arrivals[0])/((len(arrivals)-1)*1e6),
            "observed_tokens": len(ids), "token_ids": ids}


class RequestRuntime(M2Runtime):
    def open_server(self, argv, **options):
        return subprocess.Popen(argv, **options)

    def run_server(self, packed, label, expected_prompts=None):
        journal = self.manifest
        journal.guard.check()
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        slot_path = journal.raw / "slots"
        slot_path.mkdir(exist_ok=True)
        argv = [str(self.directory / "llama-server.exe"), "-m", packed["path"], "--host", "127.0.0.1",
                "--port", str(port), "--load-mode", "none", "-t", "8", "-tb", "8", "-ngl", "0",
                "-np", "1", "-c", str(CONTEXT), "-b", "2048", "-ub", "512", "-ctk", "f16", "-ctv", "f16",
                "--cache-ram", "0", "--cache-reuse", "0", "--no-context-shift", "--no-warmup", "--spec-type", "none",
                "--no-ui", "--slots", "--slot-save-path", str(slot_path), "--offline", "-fit", "off", "-lv", "4"]
        if any(key.startswith("LLAMA_ARG_") for key in os.environ):
            env = {key: value for key, value in os.environ.items() if not key.startswith("LLAMA_ARG_")}
        else:
            env = None
        base = journal.raw / f"{len(journal.data['commands']):04}-{label}"
        stdout, stderr, trace_path = (base.with_suffix(suffix) for suffix in (".stdout.txt", ".stderr.txt", ".sse.json"))
        command = {"argv": argv, "cwd": str(ROOT), "started_at": now(), "stdout": stdout.relative_to(ROOT).as_posix(),
                   "stderr": stderr.relative_to(ROOT).as_posix(), "trace": trace_path.relative_to(ROOT).as_posix()}
        trace = {"protocol": MEASUREMENT, "requests": []}
        journal.data["commands"].append(command)
        journal.save()
        start = perf_counter()
        stage = "startup"
        try:
            with stdout.open("wb") as out, stderr.open("wb") as err:
                with self.open_server(argv, cwd=ROOT, stdout=out, stderr=err, env=env) as process:
                    command["pid"] = process.pid
                    try:
                        while True:
                            if process.poll() is not None or perf_counter()-start > 120:
                                raise RuntimeError("llama-server did not become ready")
                            try:
                                if api(port, "/health", timeout=2).get("status") == "ok":
                                    break
                            except (OSError, RuntimeError, http.client.HTTPException):
                                sleep(0.25)
                        stage = "workload setup"
                        trace["props"] = api(port, "/props")
                        trace["prompt_ids"] = tokenize(port)
                        if expected_prompts is not None and trace["prompt_ids"] != expected_prompts:
                            raise ValueError("Model tokenizer changed the frozen development prompt IDs")
                        order = [(name, True) for name in ("dev-short-ledger", "dev-long-inventory")]
                        order += [(name, False) for _ in range(REPETITIONS) for name in PROMPTS]
                        for name, warmup in order:
                            stage = "warmup" if warmup else "measurement"
                            journal.guard.check()
                            record = {"prompt_id": name, "warmup": warmup, "frames": []}
                            trace["requests"].append(record)
                            request(port, record, trace["prompt_ids"][name])
                            parse_request(record, PROMPTS[name][1])
                        stage = "memory counters"
                        trace["live_peak"] = peak_memory(process._handle)
                    finally:
                        command["intentional_stop"] = process.poll() is None
                        if command["intentional_stop"]:
                            process.terminate()
                        command["native_exit_code"] = process.wait(timeout=15)
                        try:
                            command.update(peak_memory(process._handle))
                        except (OSError, RuntimeError) as error:
                            command["memory_counter_error"] = str(error)
                    if "memory_counter_error" in command:
                        raise RuntimeError(command["memory_counter_error"])
                    command["exit_code"] = 0
        except Exception as error:
            command.update(error=str(error), failure_stage=stage)
        finally:
            write_json(trace_path, trace)
            command.update(trace_sha256=sha256(trace_path), finished_at=now(), wall_seconds=perf_counter()-start)
            journal.save()


def parse_visit(command, packed, expected_prompts=None, *, require_commit_covers_file=True):
    logs = "\n".join(check_command(command))
    path = ROOT / command["trace"]
    if sha256(path) != command["trace_sha256"]:
        raise ValueError("Raw SSE receipt checksum differs")
    trace = read(path)
    props = trace["props"]
    if not (trace["protocol"] == MEASUREMENT and command["intentional_stop"]
            and Path(props["model_path"]).resolve() == Path(packed["path"]).resolve()
            and props["total_slots"] == 1 and props["default_generation_settings"]["n_ctx"] == CONTEXT
            and props["build_info"] == "b12900-441d04598"):
        raise ValueError("Server identity, context or slots differ from protocol")
    if any(expected not in logs for expected in ("load_mode = none", "CPU model buffer", "offloaded 0/",
                                                  "n_threads = 8 (n_threads_batch = 8)", "prompt cache is disabled")):
        raise ValueError("Server load log does not verify no-mmap CPU loading")
    tokens = trace["prompt_ids"]
    if expected_prompts is not None and tokens != expected_prompts:
        raise ValueError("Raw prompt token IDs differ from the frozen prompts")
    if any(len(tokens[key]) != n for key, (_, n, _) in PROMPTS.items()):
        raise ValueError("Raw prompt token lengths differ")
    order = [(name, True) for name in ("dev-short-ledger", "dev-long-inventory")]
    order += [(name, False) for _ in range(REPETITIONS) for name in PROMPTS]
    if order != [(item["prompt_id"], item["warmup"]) for item in trace["requests"]]:
        raise ValueError("Raw warmup, measurement counts or prompt order differ")
    requests = []
    for item in trace["requests"]:
        key = item["prompt_id"]
        requests.append({"prompt_id": key, "workload": PROMPTS[key][0], "warmup": item["warmup"],
                         **parse_request(item, PROMPTS[key][1])})
    live = trace["live_peak"]["peak_commit_bytes"]
    post = command["peak_commit_bytes"]
    if (live <= 0 or (require_commit_covers_file and live < packed["total_file_bytes"])
            or post < live or command["peak_working_set_bytes"] <= 0):
        raise ValueError(f"Request runtime memory verification failed: file {packed['total_file_bytes']}, live {live}, post {post}")
    workloads = {work: {metric: summarize(item[metric] for item in requests if item["workload"] == work and not item["warmup"])
                        for metric in ("ttft_ms", "tpot_ms")} for work in ("short", "long")}
    return {"workloads": workloads, "peak_commit_bytes": live, "post_exit_peak_commit_bytes": post,
            "peak_working_set_bytes": trace["live_peak"]["peak_working_set_bytes"], "requests": requests,
            "prompt_ids": tokens, "file_bytes": packed["total_file_bytes"]}


def request_key(inputs, packed, label, prompts, scope=None):
    identity = {"kind": "development SSE", "label": label, "packed_sha256": packed["sha256"],
                "input": inputs, "protocol": MEASUREMENT, "prompts": prompts}
    if scope is not None:
        identity.update(scope=scope, map_sha256=packed["map_sha256"])
    return fingerprint(identity)


def measure(runtime, packed, label, prompts=None, *, scope=None):
    key = request_key(runtime.manifest.data["inputs"], packed, label, prompts, scope)
    return verified_command(runtime, key, lambda: runtime.run_server(packed, label, prompts),
                            lambda command: parse_visit(command, packed, prompts), timing=True)
