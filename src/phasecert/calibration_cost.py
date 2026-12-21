"""Measure subprocess, loading, decode and KL scoring costs from native receipts."""

import re
from pathlib import Path
from time import perf_counter, sleep

from .block_acceptance import RAW as SIGNOFF_RAW
from .block_report import verify_profiles
from .m2_protocol import check_command, read

START = re.compile(r"(\d+)\.(\d+)\.(\d+)\.(\d+) I kl_divergence: computing over (\d+) chunks, n_ctx=(\d+), batch_size=(\d+), n_seq=(\d+)")
FIRST = re.compile(r"kl_divergence: ([\d.]+) seconds per pass")
EVAL = re.compile(r"prompt eval time\s*=\s*([\d.]+) ms\s*/\s*(\d+) tokens")
CHUNK = re.compile(rb"^\s*(\d+)\s+\d+\.\d+\s")


def observe_chunks(process, path, start):
    """Timestamp complete flushed chunk rows at the reader, at up to 20 ms resolution."""
    observations = []
    try:
        with path.open("rb") as stream:
            pending = b""
            while True:
                done = process.poll() is not None
                parts = (pending + stream.read()).split(b"\n")
                pending = parts.pop()
                timestamp = perf_counter()-start
                for line in parts:
                    if match := CHUNK.match(line):
                        observations.append([int(match[1]), timestamp])
                if done:
                    return observations
                sleep(0.02)
    except OSError:
        return observations


def cost(command, logs):
    text = "\n".join(logs)
    match = START.search(text)
    first = FIRST.search(text)
    if not match or not first:
        raise ValueError("KL run did not expose its loading and first inference batch timing")
    minute, second, ms, us, chunks, context, batch, seq = map(int, match.groups())
    if (chunks, context, batch, seq) != (20, 512, 2048, 4):
        raise ValueError("Native KL process did not run the pinned 20-window protocol")
    setup = minute*60 + second + ms/1000 + us/1_000_000
    wall = command["wall_seconds"]
    result = {"command_wall_s": wall, "setup_through_model_load_s": setup,
              "first_decode_batch_s": float(first[1]), "first_batch_scaled_decode_estimate_s": float(first[1])*5,
              "post_setup_wall_s": wall-setup}
    perf = EVAL.findall(text)
    if perf:
        native_ms, token_count = perf[-1]
        native = float(native_ms)/1000
        result["native_prompt_eval_reported_tokens"] = int(token_count)
        if int(token_count) == chunks*context and 0 < native <= wall-setup:
            result.update(native_prompt_eval_s=native, other_post_setup_s=wall-setup-native)
    seen = command.get("stdout_observations", [])
    if [number for number, _ in seen] == list(range(1, 21)):
        obs = [t for _, t in seen]
        intervals = [obs[i]-obs[i-1] for i in range(1, 20) if i % 4]
        if all(interval > 0 for interval in intervals):
            result["scoring_plus_reference_io_15_observed_chunks_s"] = sum(intervals)
        result["chunk_observations"] = seen
    return result


def historical(signed):
    verify_profiles(signed)
    histories = []
    for label, profile in signed["profiles"].items():
        packed = profile["pack"]
        command = signed["commands"][profile["record"]["command_id"]]
        pack_commands = [c for c in signed["commands"] if c["job_key"] == f"pack-{packed['map_sha256']}"
                         and Path(c["argv"][0]).name == "llama-quantize.exe" and c.get("exit_code") == 0]
        if len(pack_commands) != 1:
            raise ValueError(f"Unexpected successful quantizer receipt count for {label}")
        pack_command, = pack_commands
        check_command(pack_command)
        packed_receipt = read(SIGNOFF_RAW / "maps" / f"{packed['map_sha256']}.json")
        if packed_receipt["sha256"] != packed["sha256"]:
            raise ValueError(f"Archived profile mount differs for {label}")
        histories.append({"profile": label, "pack_command": pack_command["command_id"],
                          "kl_command": command["command_id"], "packer_process_s": pack_command["wall_seconds"],
                          "packing_readback_hash_wall_s": packed_receipt["packing_seconds"],
                          **cost(command, check_command(command))})
    return histories
