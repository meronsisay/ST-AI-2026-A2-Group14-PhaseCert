"""Derive M2 cost tables and validation statistics from saved observations."""

import math
import statistics

from scipy.stats import kendalltau, spearmanr

from .m2_protocol import PHASES, PROMPTS


def measurement(data, visit, prompt, phase):
    return data["visits"][visit]["phases"][str(prompt)][phase]["measurement"]


def shared_delta(variant, base):
    return ((variant["mean"] - base["mean"]) / 4,
            math.hypot(variant["mean_se"], base["mean_se"]) / 4)


def timing_table(data):
    plan = data.get("timing_plan", [])
    base_points = [(index, item["visit"]) for index, item in enumerate(plan) if item["kind"] == "base"]
    visits = data.get("visits", {})

    def complete(visit):
        return all(phase in visits.get(visit, {}).get("phases", {}).get(str(prompt), {})
                   for prompt in PROMPTS for phase in PHASES)

    def rows(units, fmt, variant_name, base_name, zero=False):
        for prompt in PROMPTS:
            entry = {"format": fmt, "workload": prompt, "estimate": "shared matrix-type estimate across depth groups",
                     "base_visit": base_name, "variant_visit": variant_name,
                     "delta_se_method": "independent means" if not zero else "structural zero"}
            for phase, unit in zip(PHASES, ("ms", "ms_per_token")):
                prefix = "prefill" if phase == PHASES[0] else "decode"
                variant = measurement(data, variant_name, prompt, phase)
                base = measurement(data, base_name, prompt, phase)
                delta, se = (0.0, 0.0) if zero else shared_delta(variant, base)
                entry.update({f"{prefix}_delta_{unit}": delta,
                              f"{prefix}_delta_se_independent_{unit}": se,
                              f"{prefix}_base_run_sd_{unit}": base["run_sd"],
                              f"{prefix}_variant_run_sd_{unit}": variant["run_sd"],
                              f"{prefix}_base_mean_{unit}": base["mean"],
                              f"{prefix}_variant_mean_{unit}": variant["mean"]})
            yield from ({"unit": unit, **entry} for unit in units)

    for index, item in enumerate(plan):
        if item["kind"] != "variant" or not complete(item["visit"]):
            continue
        _, base = min(base_points, key=lambda point: (abs(point[0]-index), point[0]))
        if complete(base):
            yield from rows(item["units"], item["format"], item["visit"], base)
    if base_points and complete(base_points[-1][1]):
        base = base_points[-1][1]
        yield from rows(data["config"]["units"], "q4_k", base, base, zero=True)


def base_drift(data):
    labels = [item["visit"] for item in data.get("timing_plan", []) if item["kind"] == "base"]
    for prompt in PROMPTS:
        for phase in PHASES:
            try:
                start, middle, end = [measurement(data, label, prompt, phase)["mean"] for label in labels]
            except (KeyError, ValueError):
                continue
            yield {"workload": prompt, "phase": phase, "start": start, "middle": middle, "end": end,
                   "middle_pct": 100*(middle-start)/start, "end_pct": 100*(end-start)/start}


def timing_additivity(data, costs):
    index = {(row["unit"], row["format"], row["workload"]): row for row in costs}
    for seed in range(10, 20):
        label = f"s2-seed-{seed}"
        if label not in data.get("visits", {}):
            continue
        packed = data["packs_m2"][label]
        for prompt in PROMPTS:
            for phase, column in zip(PHASES, ("prefill_delta_ms", "decode_delta_ms_per_token")):
                try:
                    base = measurement(data, "s1-base-end", prompt, phase)["mean"]
                    observed = measurement(data, label, prompt, phase)
                    prediction = base + sum(index[u, fmt, prompt][column] for u, fmt in packed["unit_map"].items())
                except KeyError:
                    continue
                residual = observed["mean"]-prediction
                yield {"seed": seed, "workload": prompt, "phase": phase, "base_visit": "s1-base-end",
                       "prediction": prediction, "measured_mean": observed["mean"], "measured_run_sd": observed["run_sd"],
                       "measured_mean_upper95": observed["mean_upper95"], "residual_measured_minus_predicted": residual,
                       "absolute_percentage_error": 100*abs(residual)/observed["mean"]}


def timing_metrics(rows):
    for prompt in PROMPTS:
        for phase in PHASES:
            group = [row for row in rows if row["workload"] == prompt and row["phase"] == phase]
            if not group:
                continue
            predictions = [row["prediction"] for row in group]
            measured = [row["measured_mean"] for row in group]
            residuals = [row["residual_measured_minus_predicted"] for row in group]
            rho = tau = None
            if len(set(predictions)) > 1 and len(set(measured)) > 1:
                rho = float(spearmanr(predictions, measured).statistic)
                tau = float(kendalltau(predictions, measured).statistic)
            mape = statistics.mean(row["absolute_percentage_error"] for row in group)
            if len(group) != 10:
                assessment = "validation pending"
            elif rho is None or rho < 0.5:
                assessment = "unreliable for ranking in this sample"
            elif rho < 0.8 or mape > 10:
                assessment = "needs refinement"
            else:
                assessment = "provisional ranking only"
            yield {"workload": prompt, "phase": phase, "maps": len(group),
                   "mae": statistics.mean(map(abs, residuals)), "mape_pct": mape,
                   "worst_underprediction": max(0, *residuals), "spearman_rho": rho, "kendall_tau_b": tau,
                   "assessment": assessment}


def quality_table(data):
    baseline = data.get("quality_baseline")
    if baseline is None:
        return
    profiles = data.get("quality_profiles", {})
    for unit, baseline_bytes in baseline["pack"]["unit_bytes"].items():
        for fmt in data["config"]["formats"]:
            result = baseline if fmt == "q8_0" else profiles.get(f"s3-{unit}-{fmt}")
            if result is None:
                continue
            observed, packed = result["metrics"], result["pack"]
            if packed["fixed_tensor_bytes"] != baseline["pack"]["fixed_tensor_bytes"]:
                raise ValueError("Fixed tensor payload differs from the quality baseline")
            yield {"unit": unit, "format": fmt, "unit_encoded_bytes": packed["unit_bytes"][unit],
                   "candidate_mean_kl": observed["mean_kl"]["mean"], "baseline_mean_kl": baseline["metrics"]["mean_kl"]["mean"],
                   "delta_kl": observed["mean_kl"]["mean"]-baseline["metrics"]["mean_kl"]["mean"],
                   "candidate_evaluator_kl_error": observed["mean_kl"]["error"],
                   "baseline_evaluator_kl_error": baseline["metrics"]["mean_kl"]["error"],
                   "delta_kl_se": None, "candidate_ppl_q": observed["ppl_q"]["mean"],
                   "candidate_evaluator_ppl_q_error": observed["ppl_q"]["error"],
                   "fixed_tensor_payload_bytes_separate": packed["fixed_tensor_bytes"],
                   "gguf_non_tensor_bytes_separate": packed["gguf_non_tensor_bytes"],
                   "candidate_gguf_bytes": packed["total_file_bytes"], "candidate_gguf_sha256": packed["sha256"]}


def quality_additivity(data, costs):
    index = {(row["unit"], row["format"]): row["delta_kl"] for row in costs}
    for seed in (10, 11, 12):
        result = data.get("quality_validation", {}).get(str(seed))
        if result is None:
            continue
        base = data["quality_baseline"]["metrics"]["mean_kl"]["mean"]
        prediction = base + sum(index[unit, fmt] for unit, fmt in result["pack"]["unit_map"].items())
        measured = result["metrics"]["mean_kl"]["mean"]
        yield {"seed": seed, "prediction": prediction, "measured_mean_kl": measured,
               "evaluator_measured_kl_error": result["metrics"]["mean_kl"]["error"],
               "residual_measured_minus_predicted": measured-prediction}
