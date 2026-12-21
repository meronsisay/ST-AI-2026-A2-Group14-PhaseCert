"""Build byte-identical calibration-independent GGUFs from verified uniform tensor ranges."""

import hashlib
import struct
from contextlib import ExitStack
from pathlib import Path
from shutil import disk_usage
from time import perf_counter, sleep

from gguf import GGUFReader

from .m2_protocol import fingerprint, read
from .manifest import write_json
from .pack import pack, tensor_units, verify

COPY_BYTES = 8 * 1024**2


def aligned(size, alignment):
    return (size + alignment-1) // alignment * alignment


def pack_identity(config, input_provenance, assignment):
    return {"checkpoint_sha256": config["model"]["sha256"], "assignment": assignment,
            "units": config["units"], "packing_options": config["packing"], "threads": config["threads"],
            "runtime_build": config["runtime"]["build"], "runtime_archive_sha256": config["runtime"]["sha256"],
            "quantizer_binaries": {name: value for name, value in input_provenance["runtime_binaries"].items()
                                   if name == "llama-quantize.exe" or name.endswith(".dll")}}


class PackCache:
    def __init__(self, runtime, signed):
        self.runtime = runtime
        self.journal = runtime.manifest
        self.model = runtime.verify_input(runtime.config["model"])
        self.directory = self.journal.raw / "gguf-cache"
        self.directory.mkdir(exist_ok=True)
        self.sources = signed["uniform_packs"]
        self.units = tensor_units(runtime.config)
        self.paths = {fmt: runtime.verify_input(pack) for fmt, pack in self.sources.items()}
        data = self.journal.data
        self.index = data.setdefault("gguf_cache", {})
        self.index.setdefault("uniform_sources", {fmt: {"path": p["path"], "sha256": p["sha256"]}
                                                 for fmt, p in self.sources.items()})
        self.index.setdefault("entries", {})
        self.headers, self.layouts = {}, {}
        for fmt, path in self.paths.items():
            r = GGUFReader(path)
            align = int(r.alignment)
            self.layouts[fmt] = layout = {}
            with path.open("rb") as stream:
                self.headers[fmt] = stream.read(r.data_offset)
            for tensor in r.tensors:
                field = tensor.field
                layout[tensor.name] = (int(field.offset)+sum(p.nbytes for p in field.parts[:-2]),
                                       int(tensor.tensor_type), int(tensor.data_offset), aligned(int(tensor.n_bytes), align))
            if sum(x[3] for x in layout.values()) + r.data_offset != path.stat().st_size:
                raise ValueError(f"{fmt} layout is not a contiguous aligned sequence")
        self.template = self.headers["q8_0"]
        base = self.layouts["q8_0"]
        for fmt, fields in self.layouts.items():
            if list(fields) != list(base) or any(fields[name][0] != base[name][0] for name in fields):
                raise ValueError(f"{fmt} tensor directory differs from the verified GGUF template")
            header = bytearray(self.headers[fmt])
            for at, kind, loc, _ in base.values():
                struct.pack_into("<IQ", header, at, kind, loc-len(self.template))
            if header != self.template:
                raise ValueError(f"{fmt} changed metadata beyond format and offsets")

    def recipe(self, assignment):
        header, offset = bytearray(self.template), 0
        ranges = []
        for name, base in self.layouts["q8_0"].items():
            fmt = assignment[self.units[name]] if name in self.units else "q8_0"
            _, kind, loc, size = self.layouts[fmt][name]
            struct.pack_into("<IQ", header, base[0], kind, offset)
            if ranges and ranges[-1][0] == fmt and sum(ranges[-1][1:]) == loc:
                old = ranges.pop()
                ranges.append((fmt, old[1], old[2]+size))
            else:
                ranges.append((fmt, loc, size))
            offset += size
        return header, ranges, offset+len(header)

    def stable_path(self, key):
        return self.directory / f"{key}.gguf"

    def obtain(self, assignment, expected=None):
        identity = pack_identity(self.runtime.config, self.journal.data["inputs"], assignment)
        key = fingerprint(identity)
        path = self.stable_path(key)
        receipt = path.with_suffix(".json")
        old = read(receipt) if receipt.exists() else None
        if old and (old["identity"] != identity or (expected and old["pack"]["sha256"] != expected["sha256"])):
            raise ValueError("Cache receipt differs from the frozen byte identity")
        if old and path.exists():
            self.runtime.verify_input(old["pack"])
            return old["pack"], {"origin": "verified file hit", "seconds": 0.0}
        self.journal.guard.check()
        start = perf_counter()
        if expected is None:
            with self.journal.job(f"official-pack-{key}"):
                value = pack(assignment, path, runtime=self.runtime, cache_enabled=False)
            source = "official data-free quantizer"
        else:
            header, ranges, size = self.recipe(assignment)
            if size != expected["total_file_bytes"] or disk_usage(self.directory).free < 2*size:
                raise ValueError("Recipe size differs from archived GGUF or insufficient scratch space")
            temp = path.with_suffix(".building")
            digest = hashlib.sha256(header)
            with ExitStack() as stack, temp.open("wb") as out:
                out.write(header)
                streams = {fmt: stack.enter_context(p.open("rb")) for fmt, p in self.paths.items()}
                for fmt, offset, size in ranges:
                    stream = streams[fmt]
                    stream.seek(offset)
                    while size:
                        data = stream.read(min(size, COPY_BYTES))
                        if not data:
                            raise ValueError("Uniform source tensor range ended early")
                        out.write(data)
                        digest.update(data)
                        size -= len(data)
            if digest.hexdigest() != expected["sha256"]:
                raise ValueError(f"Assembled GGUF SHA256 differs for {fingerprint(assignment)[:12]}")
            temp.replace(path)
            inventory = verify(path, self.model, assignment, self.runtime.config)
            value = {**inventory, "sha256": digest.hexdigest(), "path": str(path)}
            source = "byte-verified uniform tensor ranges"
        value.update(unit_map=assignment, map_sha256=fingerprint(assignment), cache_key=key)
        if old and value["sha256"] != old["pack"]["sha256"]:
            raise ValueError("Recreated GGUF changed bytes")
        entry = {"identity": identity, "pack": value, "origin": source}
        write_json(receipt, entry)
        self.index["entries"][key] = {"sha256": value["sha256"], "origin": source,
                                      "total_file_bytes": value["total_file_bytes"]}
        self.journal.save()
        return value, {"origin": source, "seconds": perf_counter()-start}

    def evict_profile(self, packed):
        path = self.stable_path(packed["cache_key"])
        if Path(packed["path"]) != path or not path.with_suffix(".json").is_file():
            raise ValueError("Refusing to evict an unowned cache artifact")
        for attempt in range(10):
            try:
                path.unlink(missing_ok=True)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                sleep(0.05*(attempt+1))
