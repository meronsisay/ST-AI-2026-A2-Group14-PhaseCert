"""Resume the frozen Night 1 run with block-wise readback at the Q5_K handoff."""

from pathlib import Path
from unittest.mock import patch

from . import cpu_extension as extension
from .cpu_extension_validation import relative
from .m2_protocol import read
from .manifest import now, sha256, write_json


def matched_readback(matches, runtime, cache, ablation, artifacts, q5):
    block_runtime = cache.runtime
    if (block_runtime.manifest is not runtime.manifest
            or any(block_runtime.config[key] != runtime.config[key] for key in ("model", "runtime", "threads"))
            or set(block_runtime.config["units"]) != {f"blk.{i}" for i in range(28)}):
        raise ValueError("Q5_K readback did not receive the frozen block-wise runtime")
    return matches(block_runtime, cache, ablation, artifacts, q5)


def main():
    if workers := extension.active_workers():
        raise extension.SessionPause(f"Existing experimental processes: {workers}")
    protocol = read(extension.PROTOCOL)
    source = Path(extension.__file__)
    if protocol["protocol_code"][relative(source)] != sha256(source):
        raise ValueError("The original supplementary runner changed")
    receipt = extension.RAW/"matched-readback-recovery.json"
    provenance = {"protocol_sha256": sha256(extension.PROTOCOL), "adapter_sha256": sha256(Path(__file__)),
                  "frozen_runner_sha256": sha256(source),
                  "reason": "Legacy tensor-unit names were used to revalidate a block-wise archived map.",
                  "scope": "Use the same journal, frozen sample and visit order, runtime binary and hardware settings. "
                           "Read back the archived maps with the already verified block-unit configuration."}
    if receipt.is_file():
        if read(receipt)["identity"] != provenance:
            raise ValueError("Matched readback recovery provenance changed")
    else:
        write_json(receipt, {"identity": provenance, "recorded_at": now()})
    matches = extension.matches

    def resume_matches(runtime, cache, ablation, artifacts, q5):
        return matched_readback(matches, runtime, cache, ablation, artifacts, q5)

    with patch.object(extension, "matches", resume_matches):
        extension.run()


if __name__ == "__main__":
    main()
