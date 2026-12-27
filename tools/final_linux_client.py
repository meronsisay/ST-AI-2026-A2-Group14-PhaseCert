"""One llama-server visit inside Linux. Standard library only. Called by tools/final_linux.py.

    python3 final_linux_client.py job.json

Sends the same requests as src/phasecert/m3_stream.py and reads VmHWM from /proc after the last response.
"""

import http.client
import json
import os
import resource
import socket
import subprocess
import sys
from datetime import datetime, timezone
from time import perf_counter, perf_counter_ns, sleep


def api(port, path, payload=None, timeout=60):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        c.request("GET" if payload is None else "POST", path, None if payload is None else json.dumps(payload).encode(),
                  {"Content-Type": "application/json", "Connection": "close"})
        r = c.getresponse()
        body = r.read()
        if r.status != 200:
            raise RuntimeError(f"{path} returned HTTP {r.status}: {body[:300]!r}")
        return json.loads(body)
    finally:
        c.close()


def request(port, record, tokens, job):
    record["reset"] = api(port, "/slots/0?action=erase", {})
    body = json.dumps({"prompt": tokens, "stream": True, "return_tokens": True, "cache_prompt": False,
                       "n_predict": job["generate"], "id_slot": 0, "seed": job["seed"], "temperature": 0,
                       "ignore_eos": True}).encode()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        c.connect()
        record["start_ns"] = perf_counter_ns()
        c.request("POST", "/completion", body,
                  {"Content-Type": "application/json", "Accept": "text/event-stream", "Connection": "close"})
        r = c.getresponse()
        record.update(http_status=r.status, content_type=r.getheader("content-type", ""))
        while line := r.readline():
            if line.strip():
                record["frames"].append([perf_counter_ns(), line.decode().rstrip("\r\n")])
    finally:
        c.close()


def memory(pid):
    with open(f"/proc/{pid}/status") as f:
        return {k: int(v.split()[0]) * 1024 for k, _, v in (line.partition(":") for line in f)
                if k in ("VmHWM", "VmRSS", "VmPeak", "RssAnon", "RssFile", "RssShmem")}


def main(job):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    argv = [a.replace("{port}", str(port)) for a in job["argv"]]
    result = {"argv": argv, "started_at": datetime.now(timezone.utc).isoformat(), "requests": [],
              "cpus": os.cpu_count(), "kernel": os.uname().release}
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_ARG_", "GGML_"))}
    env["LD_LIBRARY_PATH"] = os.path.dirname(argv[0])
    os.makedirs(job["slots"], exist_ok=True)
    began = perf_counter()
    with open(job["stdout"], "wb") as out, open(job["stderr"], "wb") as err:
        p = subprocess.Popen(argv, stdout=out, stderr=err, env=env)
        try:
            while True:
                if p.poll() is not None or perf_counter() - began > 240:
                    raise RuntimeError("llama-server did not become ready")
                try:
                    if api(port, "/health", timeout=2).get("status") == "ok":
                        break
                except (OSError, RuntimeError, http.client.HTTPException):
                    sleep(0.25)
            result["props"] = api(port, "/props")
            for name, warmup in job["order"]:
                record = {"prompt_id": name, "warmup": warmup, "frames": []}
                result["requests"].append(record)
                request(port, record, job["prompts"][name], job)
            if job["read_memory"]:
                result["memory"] = memory(p.pid)
            with open(f"/proc/{p.pid}/maps") as f:
                result["cpu_libraries"] = sorted({os.path.basename(line.split()[-1]) for line in f if "libggml-cpu" in line})
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"
        finally:
            result["stopped_by_client"] = p.poll() is None
            p.terminate()
            p.wait(30)
    if job["read_memory"]:
        result["ru_maxrss"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
    result.update(finished_at=datetime.now(timezone.utc).isoformat(), wall_seconds=perf_counter() - began)
    with open(job["result"], "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        main(json.load(f))
