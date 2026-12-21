"""Reuse each verified profile GGUF across every pending independent calibration draw."""

import argparse

from filelock import FileLock

from . import ram_pilot as pilot
from .calibration_cache import PackCache, pack_identity
from .config import ROOT, load_config
from .cpu_calibration import PATH as VERIFIED_DRAW, PLAN, SEED, prepare
from .cpu_calibration_eval import kl_score, losses
from .cpu_calibration_finish import compare, step
from .cpu_feasibility import PATH as FEASIBILITY
from .cpu_study import EVIDENCE, RAW, SEEDS, sample_plan
from .m2_protocol import fingerprint, read, verify_inputs
from .m2_windows import Awake
from .m3_stream import RequestRuntime
from .manifest import sha256
from .runtime import Runtime


def cache_only():
    """Build and reopen one archived GGUF. This command never evaluates the model."""
    signed = read(pilot.SIGNOFF)
    config = load_config(ROOT / "configs/phasecert.blocks.json")
    name = "cpu-study-cache-check"
    journal = pilot.PilotJournal(config, sha256(pilot.SIGNOFF), signed["frozen_prompt_token_ids"],
                                 name=name, raw=RAW / "cache-check", path=ROOT/"runs/manifests"/f"{name}.json",
                                 plan={"archived_profile": "blk.0-q4_k"})
    with Awake() as guard:
        journal.guard = guard
        original = Runtime(load_config(), journal)
        verify_inputs(original)
        if journal.data["inputs"] != signed["inputs"]:
            raise ValueError("Pinned cache inputs differ from the signed-off run")
        runtime = RequestRuntime(config, journal)
        runtime.capabilities = original.capabilities
        cache = PackCache(runtime, signed)
        archived = signed["profiles"]["blk.0-q4_k"]
        packed, first = cache.obtain(archived["pack"]["unit_map"], archived["pack"])
        hit, second = cache.obtain(archived["pack"]["unit_map"], archived["pack"])
        if sha256(hit["path"]) != archived["pack"]["sha256"] or hit != packed or second["origin"] != "verified file hit":
            raise ValueError("Reopened profile is not an exact reusable GGUF")
        journal.data["cache_check"] = {"gguf_sha256": packed["sha256"], "bytes": packed["total_file_bytes"],
                                       "first": first, "second": second,
                                       "archived_metric": archived["metrics"], "native_inference_calls": 0}
        journal.save()
        cache.evict_profile(packed)
    print(f"Verified an exact build and file hit for {packed['sha256']}")


def shared_profiles(signed, runtimes, cache, *, recover_standby=False, before_materialize=None):
    contexts = []
    for runtime in runtimes:
        journal = runtime.manifest
        data = journal.data
        text = str(runtime.verify_input(data["draw"]))
        reference = data["draw_reference"]["measurement"]
        runtime.verify_input(reference)
        with step(journal, "q8_baseline"):
            data["draw_baseline"] = kl_score(runtime, "draw-q8_0", signed["uniform_packs"]["q8_0"], text, reference)
            journal.save()
        contexts.append((runtime, data.setdefault("draw_profiles", {}), text, reference))
    for label, source in sorted(signed["profiles"].items()):
        archived = source["pack"]
        if all(label in scores for _, scores, _, _ in contexts):
            key = fingerprint(pack_identity(cache.runtime.config, cache.journal.data["inputs"], archived["unit_map"]))
            packed = read(cache.stable_path(key).with_suffix(".json"))["pack"]
            build = None
        else:
            if before_materialize is not None:
                before_materialize()
            packed, build = cache.obtain(archived["unit_map"], archived)
        if packed["sha256"] != archived["sha256"]:
            raise ValueError(f"Shared cache digest differs for {label}")
        if build:
            cache.journal.data.setdefault("study_profile_builds", {}).setdefault(label, build)
            cache.journal.save()
        for runtime, scores, text, reference in contexts:
            option = {"recover_standby": True} if recover_standby else {}
            new = kl_score(runtime, f"draw-{label.replace('.', '-')}", packed, text, reference, **option)
            if scores.setdefault(label, new) != new:
                raise ValueError(f"Saved score did not replay for {label}")
            runtime.manifest.save()
        cache.evict_profile(packed)
        print(f"Replayed or measured {label} on {len(runtimes)} draw(s)", flush=True)
    return contexts


def execute(total, *, de_seed=None, recover_standby=False):
    signed, prior = read(pilot.SIGNOFF), read(FEASIBILITY)
    saved = read(VERIFIED_DRAW)
    audit = read(EVIDENCE)
    planned = sample_plan(signed, saved)
    if planned != audit["calibration_plan"] or audit["source_sha256"][VERIFIED_DRAW.relative_to(ROOT).as_posix()] != sha256(VERIFIED_DRAW):
        raise ValueError("Saved study audit and predeclared samples do not match")
    config = load_config(ROOT / "configs/phasecert.blocks.json")
    runtimes = []
    schedule = list(SEEDS[1:total])
    with Awake() as guard:
        for seed in schedule:
            name = f"cpu-study-{total}-seed-{seed}"
            frozen = {**PLAN, "seed": seed, "profile_major_schedule": schedule,
                      "packed_cap_bytes": signed["frozen_targets"]["packed_file_bytes_cap"],
                      "budget_reductions_bytes": signed["plan"]["packed_budget_reductions_bytes"]}
            if de_seed is not None:
                from .cpu_de_study import INITIAL_BUDGET_INDEX

                name = f"cpu-de-study-{total}-seed-{seed}"
                frozen.update(de_seed=de_seed, budget_reductions_bytes=frozen["budget_reductions_bytes"][INITIAL_BUDGET_INDEX:])
            journal = pilot.PilotJournal(config, sha256(pilot.SIGNOFF), signed["frozen_prompt_token_ids"],
                                         name=name, raw=RAW/name, path=ROOT/"runs/manifests"/f"{name}.json",
                                         plan=frozen, pending_fields=("phase_selection", "ablation"))
            journal.guard = guard
            original = Runtime(load_config(), journal)
            m1, _ = verify_inputs(original)
            if journal.data["inputs"] != signed["inputs"] or prior["inputs"] != signed["inputs"]:
                raise ValueError("Pinned study inputs differ from the verified runs")
            journal.data["pilot_artifacts"] = pilot.artifacts(signed, m1)
            runtime = RequestRuntime(config, journal)
            runtime.capabilities = original.capabilities
            with step(journal, "prepare_calibration"):
                prepare(runtime, signed, prior, seed=seed)
            if journal.data["draw"]["source_row"] != planned[str(seed)]["train_row"]:
                raise ValueError("Calibration implementation did not produce the frozen row")
            runtimes.append(runtime)
        cache = PackCache(runtimes[0], signed)
        for runtime, scores, text, reference in shared_profiles(signed, runtimes, cache, recover_standby=recover_standby):
            data = runtime.manifest.data
            base = data["draw_baseline"]["measurement"]["metrics"]["mean_kl"]["mean"]
            data["draw_losses"] = losses({label: row["measurement"]["metrics"]["mean_kl"]["mean"]
                                        for label, row in scores.items()}, base, config["units"])
            runtime.manifest.save()
            compare(runtime, signed, prior, cache, text, reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cache-check", action="store_true", help="verify one GGUF, with no inference")
    mode.add_argument("--execute-random-draws", choices=(2,3,4,5,6), type=int, metavar="N",
                      help="run the future study for N random draws in total, including the saved random draw")
    parser.add_argument("--phasecert-de", action="store_true", help="use the deployment seed frozen in the cached DE study")
    parser.add_argument("--recover-standby", action="store_true",
                        help="recover a KL slot with two recorded standby rejections once the hardware is awake")
    options = parser.parse_args()
    if options.recover_standby and not (options.phasecert_de and options.execute_random_draws):
        parser.error("--recover-standby requires a PhaseCert-DE draw batch")
    RAW.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RAW/"runner.lock"), timeout=0):
        if options.cache_check:
            if options.phasecert_de:
                parser.error("--phasecert-de requires --execute-random-draws")
            cache_only()
        else:
            if options.phasecert_de:
                from .cpu_de_study import MANIFEST, inputs

                _, _, _, plan, sources = inputs()
                study = read(MANIFEST)
                if (study["status"] != "complete" or study["identity"]["plan"] != plan
                        or study["identity"]["source_sha256"] != sources):
                    raise ValueError("DE study inputs changed before calibration comparison")
                execute(options.execute_random_draws, de_seed=plan["fixed_deployment_seed"],
                        recover_standby=options.recover_standby)
            else:
                execute(options.execute_random_draws)


if __name__ == "__main__":
    main()
