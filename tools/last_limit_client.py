"""One llama-server run inside a new cgroup with a hard memory limit. Runs as root in Linux. Standard library only.

    python3 last_limit_client.py job.json     one run
    python3 last_limit_client.py --check DIR  is an over-allocating program really killed, and are file pages really dropped?

Root is used only to make and remove the cgroup and to drop the page cache. The server itself runs as the normal user.
"""

import http.client
import json
import os
import socket
import subprocess
import sys
import threading
from time import perf_counter, perf_counter_ns, sleep

ROOT = "/sys/fs/cgroup"
JOIN = 'echo $$ > "$0/cgroup.procs" && exec setpriv --reuid=1000 --regid=1000 --clear-groups "$@"'


def text(path):
    with open(path) as f:
        return f.read()


def write(path, value):
    with open(path, "w") as f:
        f.write(str(value))


def pairs(path):
    return {k: int(v) for k, v in (line.split() for line in text(path).splitlines())}


def group(name, limit):
    path = f"{ROOT}/{name}"
    os.mkdir(path)
    write(f"{path}/memory.swap.max", 0)
    write(f"{path}/memory.max", limit or "max")
    return path


def drop():
    os.sync()
    write("/proc/sys/vm/drop_caches", 3)


def summary(path):
    stat = pairs(f"{path}/memory.stat")
    return {"events": pairs(f"{path}/memory.events"), "peak": int(text(f"{path}/memory.peak")), "major_faults": stat["pgmajfault"],
            "refaults_file": stat["workingset_refault_file"], "limit_seen": text(f"{path}/memory.max").strip(), "swap_max_seen": text(f"{path}/memory.swap.max").strip()}


def remove(path):
    for _ in range(50):
        try:
            os.rmdir(path)
            return
        except OSError:
            sleep(0.2)
    raise RuntimeError("The cgroup could not be removed")


def check(folder):
    """An anonymous 400 MB in 200 MB must be killed. Reading a mapped 500 MB file in 200 MB must not."""
    big, found = f"{folder}/check.bin", {}
    with open(big, "wb") as f:
        for _ in range(500):
            f.write(os.urandom(1_000_000))
    programs = {"allocate": "x = bytearray(400_000_000)\nfor i in range(0, len(x), 4096): x[i] = 1\nprint('survived')",
                "map": f"import mmap\nf = open('{big}', 'rb')\nm = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)\nprint(sum(m[i] for i in range(0, len(m), 4096)) > 0)"}
    for name, code in programs.items():
        path = group(f"phasecert_check_{name}", 200_000_000)
        drop()
        done = subprocess.run(["/bin/sh", "-c", JOIN, path, "python3", "-c", code], capture_output=True, text=True)
        found[name] = {"exit": done.returncode, "output": done.stdout.strip(), **summary(path)}
        remove(path)
    os.remove(big)
    print(json.dumps(found))


class TooSlow(Exception):
    pass


def main(job):
    began = perf_counter()
    left = lambda: job["seconds"] - (perf_counter() - began)
    path = group(job["group"], job["limit"])
    drop()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    argv = [a.replace("{port}", str(port)) for a in job["argv"]]
    result = {"argv": argv, "limit": job["limit"], "requests": [], "cpus": os.cpu_count(), "kernel": os.uname().release, "samples": []}
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_ARG_", "GGML_"))}
    env["LD_LIBRARY_PATH"] = os.path.dirname(argv[0])
    stop = threading.Event()

    def sample():
        while not stop.wait(0.5):
            stat = pairs(f"{path}/memory.stat")
            result["samples"].append([round(perf_counter() - began, 1), int(text(f"{path}/memory.current")), stat["anon"], stat["file"], stat["pgmajfault"]])

    def api(where, payload=None, limit=60):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=max(0.1, min(limit, left())))
        try:
            c.request("GET" if payload is None else "POST", where, None if payload is None else json.dumps(payload).encode(), {"Content-Type": "application/json", "Connection": "close"})
            r = c.getresponse()
            body = r.read()
            if r.status != 200:
                raise RuntimeError(f"{where} returned HTTP {r.status}: {body[:300]!r}")
            return json.loads(body)
        finally:
            c.close()

    def request(record, tokens):
        record["reset"] = api("/slots/0?action=erase", {}, job["seconds"])
        body = json.dumps({"prompt": tokens, "stream": True, "return_tokens": True, "cache_prompt": False, "n_predict": job["generate"], "id_slot": 0,
                           "seed": job["seed"], "temperature": 0, "ignore_eos": True}).encode()
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=max(0.1, left()))
        try:
            c.connect()
            record["start_ns"] = perf_counter_ns()
            c.request("POST", "/completion", body, {"Content-Type": "application/json", "Accept": "text/event-stream", "Connection": "close"})
            r = c.getresponse()
            record.update(http_status=r.status, content_type=r.getheader("content-type", ""))
            while line := r.readline():
                if line.strip():
                    record["frames"].append([perf_counter_ns(), line.decode().rstrip("\r\n")])
                if left() <= 0:
                    raise TooSlow
                c.sock and c.sock.settimeout(max(0.1, left()))
        finally:
            c.close()

    with open(job["stdout"], "wb") as out, open(job["stderr"], "wb") as err:
        p = subprocess.Popen(["/bin/sh", "-c", JOIN, path, *argv], stdout=out, stderr=err, env=env)
        watcher = threading.Thread(target=sample, daemon=True)
        watcher.start()
        try:
            while True:
                if left() <= 0:
                    raise TooSlow
                if p.poll() is not None:
                    raise RuntimeError("the server ended while loading")
                try:
                    if api("/health", limit=2).get("status") == "ok":
                        break
                except (OSError, RuntimeError, http.client.HTTPException):
                    sleep(0.25)
            result["ready_seconds"] = perf_counter() - began
            result["props"] = {k: v for k, v in api("/props").items() if k in ("build_info", "total_slots", "default_generation_settings")}
            for name, warmup in job["order"]:
                record = {"prompt_id": name, "warmup": warmup, "frames": []}
                result["requests"].append(record)
                request(record, job["prompts"][name])
            with open(f"/proc/{p.pid}/status") as f:
                result["status_kb"] = {k: int(v.split()[0]) for k, _, v in (line.partition(":") for line in f) if k in ("VmHWM", "RssAnon", "RssFile")}
            result["finished"] = True
        except TooSlow:
            result["too_slow"] = True
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"
            if left() <= 0.5:
                result["too_slow"] = True
        finally:
            sleep(1)
            result["ended_alone"] = p.poll()
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(20)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            stop.set()
            watcher.join()
    result.update(summary(path), wall_seconds=perf_counter() - began)
    remove(path)
    with open(job["result"], "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        check(sys.argv[2])
    else:
        with open(sys.argv[1]) as f:
            main(json.load(f))
