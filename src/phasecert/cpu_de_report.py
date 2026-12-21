"""Render the optimizer results and editable convergence and boxplot figures."""

from statistics import fmean, median, quantiles

from pathlib import Path
from scipy.stats import binomtest

from . import ram_pilot as pilot
from .config import ROOT
from .cpu_calibration import PATH as DRAW, RAW as DRAW_RAW
from .cpu_de_study import MANIFEST
from .discrete_de import ARMS
from .m2 import decode_kl
from .m2_protocol import check_command, fingerprint, read
from .m3_stream import request_key
from .manifest import sha256, write_json
from .pack import verify

EVIDENCE = ROOT / "runs/evidence"
LABELS = ("PhaseCert-DE", "Random search", "Fixed mutation", "Plain repair")
COLORS = ("#174f82", "#ad412d", "#27764e", "#794698")


def archive_receipt(data):
    """Check whether the predeclared DE output is an already deployed exact artifact."""
    identity = data["identity"]
    plan = identity["plan"]
    if sha256(DRAW) != identity["source_sha256"][DRAW.relative_to(ROOT).as_posix()]:
        raise ValueError("Source deployment manifest changed")
    draw = read(DRAW)
    name = draw["phase_selection"]
    attempt = draw["phase_attempts"][name]
    result = data["runs"][str(plan["fixed_deployment_seed"])]["phasecert_de"]
    if attempt["unit_map"] != result["allocation"]:
        return {"status": "no archived deployment for the selected DE map"}
    packed = attempt["pack"]
    path, config = Path(packed["path"]), draw["config"]
    model = ROOT / config["model"]["path"]
    if (sha256(model) != config["model"]["sha256"] or sha256(path) != packed["sha256"]
            or result["map_sha256"] != fingerprint(packed["unit_map"]) or result["map_sha256"] != packed["map_sha256"]):
        raise ValueError("The archived artifact, source checkpoint or allocation changed")
    inventory = verify(path, model, result["allocation"], config)
    if (any(packed[key] != value for key, value in inventory.items())
            or attempt["packed_budget_bytes"] != plan["packed_cap_bytes"]
            or inventory["total_file_bytes"] != result["encoded_bytes"]
            or inventory["total_file_bytes"] > plan["packed_cap_bytes"]):
        raise ValueError("Archive readback or packed size does not match the frozen DE cap")
    visit = draw["visits"][name]
    prompts = draw["frozen_prompt_token_ids"]
    command_id = visit["receipt"]["command_id"]
    command_path = DRAW_RAW / "commands" / f"{command_id:06}.json"
    command = read(command_path)
    if (draw["plan"]["working_set_cap_bytes"] != plan["working_set_cap_bytes"]
            or draw["request_protocol"] != pilot.MEASUREMENT or command != draw["commands"][command_id]
            or command["job_key"] != request_key(draw["inputs"], packed, f"pilot-{name}", prompts)
            or visit["gguf_sha256"] != packed["sha256"]):
        raise ValueError("Archived deployment provenance differs from the DE protocol")
    measurement = pilot.visit_result(command, packed, prompts)
    if (measurement != visit["receipt"]["measurement"] or measurement["status"] != "completed within cap"
            or not 0 < measurement["peak_working_set_bytes"] <= plan["working_set_cap_bytes"]):
        raise ValueError("Archived deployment does not verify the working-set cap")
    quality = attempt["quality"]
    quality_id = quality["command_id"]
    quality_path = DRAW_RAW / "commands" / f"{quality_id:06}.json"
    quality_command = read(quality_path)
    metrics = decode_kl(check_command(quality_command))
    if (quality_command != draw["commands"][quality_id] or metrics != quality["measurement"]["metrics"]
            or quality["pack_sha256"] != packed["sha256"] or quality["reference_sha256"] != plan["reference_sha256"]):
        raise ValueError("Archived TRAIN quality does not match the chosen artifact or profile")
    return {"status": "verified matching archived artifact and measurement", "new_deployment_visits": 0,
            "map_sha256": result["map_sha256"], "gguf_sha256": packed["sha256"], "inventory": inventory,
            "packed_cap_bytes": plan["packed_cap_bytes"], "working_set_cap_bytes": plan["working_set_cap_bytes"],
            "calibration_sha256": plan["calibration_sha256"], "source_manifest": DRAW.relative_to(ROOT).as_posix(),
            "deployment_receipt": command_path.relative_to(ROOT).as_posix(), "deployment_seconds": command["wall_seconds"],
            "quality_receipt": quality_path.relative_to(ROOT).as_posix(), "train_quality": metrics, "measurement": measurement}


def plot(data, path):
    ref = data["milp"]["objective"]
    results = [[arms[arm] for arms in data["runs"].values()] for arm in ARMS]
    means = [[fmean(score-ref for score in scores)
              for scores in zip(*(r["best_objective_history"] for r in rows))] for rows in results]
    finals = [[r["objective_gap"] for r in rows] for rows in results]
    generations = len(means[0])-1
    bounds = (max(max(row) for row in means) or 1, max(max(row) for row in finals) or 1)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 480" role="img">',
           '<title>PhaseCert optimizer convergence and final seed-level gaps</title>',
           '<rect width="1020" height="480" fill="white"/>',
           '<g font-family="Arial, sans-serif" fill="#172b42">']

    def line(x1, y1, x2, y2, color="#6b7c8e"):
        svg.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}"/>')

    def label(x, y, value, size=14, align="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}">{value}</text>')

    for start, end, bound in ((98, 492, bounds[0]), (630, 983, bounds[1])):
        for i in range(5):
            y = 350 - i*65
            line(start, y, end, y, "#d8e1eb")
            label(start-8, y+5, f"{(bound*i/4)/1e6:.2f}", align="end")
        line(start, 90, start, 350)
        line(start, 350, end, 350)
    label(98, 47, "A. Mean best-so-far gap to MILP", 19)
    label(630, 47, "B. Final gap across 30 optimizer seeds", 19)
    label(98, 75, "Gap (million integer objective units)")
    label(630, 75, "Gap (million integer objective units)")
    for g in range(0, generations+1, 25):
        label(98 + g*394/generations, 373, str(g), align="middle")
    label(295, 400, "Generation (32 fitness evaluations per generation)", align="middle")

    for i, (name, color, mean, final) in enumerate(zip(LABELS, COLORS, means, finals)):
        points = " ".join(f"{98+g*394/generations:.2f},{350-y*260/bounds[0]:.2f}" for g, y in enumerate(mean))
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        x = 670+91*i
        lo, _, hi = quantiles(final, n=4, method="inclusive")
        y_lo, y_hi = 350-lo*260/bounds[1], 350-hi*260/bounds[1]
        line(x, 350-max(final)*260/bounds[1], x, 350-min(final)*260/bounds[1], color)
        svg.append(f'<rect x="{x-17}" y="{y_hi:.2f}" width="34" height="{max(1, y_lo-y_hi):.2f}" '
                   f'fill="{color}" fill-opacity="0.16" stroke="{color}"/>')
        mid = 350-median(final)*260/bounds[1]
        line(x-17, mid, x+17, mid, color)
        label(x, 373, ("DE", "Random", "Fixed", "Plain")[i], align="middle")
        line(99+i*216, 443, 119+i*216, 443, color)
        label(127+i*216, 448, name)
    svg.extend(("</g>", "</svg>"))
    path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def run():
    data = read(MANIFEST)
    if data.get("status") != "complete":
        raise ValueError("The optimizer study is incomplete")
    archive = archive_receipt(data)
    write_json(EVIDENCE / "cpu-de-archived-deployment.json", archive)
    identity, summary, ref = data["identity"], data["summary"], data["milp"]
    plan = identity["plan"]
    first = data["runs"][str(plan["fixed_deployment_seed"])]["phasecert_de"]
    full_histories = {tuple(arms["phasecert_de"]["best_objective_history"]) for arms in data["runs"].values()}
    rows = ["# PhaseCert-DE cached-profile optimizer experiment", "",
            f"The fixed WikiText-2 TRAIN draw {plan['calibration_seed']} supplies 84 isolated block profiles. "
            f"The optimizer-only cap is {plan['packed_cap_bytes']:,} encoded bytes. Each stochastic arm uses 30 distinct seeds, "
            f"{plan['population']} members, and {plan['generations']} generations. Independent seed runs share the same objective, "
            "data and initial sampling scheme. Random search draws fresh uniform vectors using the same excess-aware "
            "byte repair and evaluation allowance as full DE. Results use archived profiles throughout.", "",
            f"CPU {identity['machine']['processor']}, {identity['machine']['physical_cores']} cores, "
            f"{identity['machine']['logical_cores']} hardware threads, Python {identity['python']}, one Python optimizer thread. "
            f"Verification of saved inputs took {data['verification_input_seconds']:.3f} s. The reused isolated KL commands "
            f"occupied {identity['profiling_seconds_reused']:.2f} s, excluding profile assembly and reference preparation.", "",
            "| Method | Runs | Gap to MILP mean ± SD (integer objective units) | Mean relative gap | Exact matches (95% CI) | Distinct maps | "
            "Optimization s mean ± SD | Fitness evaluations |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| SciPy/HiGHS exact reference | 1 | 0 | 0% | 1 (n/a) | 1 | {ref['seconds']:.5f} | n/a |"]
    for arm, name in zip(ARMS, LABELS):
        a = summary["arms"][arm]
        interval = binomtest(a["exact_matches"], a["run_count"]).proportion_ci()
        gap = f"{a['integer_gap_mean']/abs(ref['objective']):.6%}" if ref["objective"] else "n/r"
        rows.append(f"| {name} | {a['run_count']} | {a['integer_gap_mean']:,.1f} ± {a['integer_gap_sd']:,.1f} | "
                    f"{gap} | {a['exact_matches']} ({interval.low:.1%}–{interval.high:.1%}) | {a['distinct_maps']} | "
                    f"{a['mean_seconds']:.4f} ± {a['sd_seconds']:.4f} | "
                    f"{a['total_evaluations']:,} |")
    rows.extend(["", f"MILP primal and dual agree at `{ref['objective']}` with relative gap zero. "
                 f"The exact map is `{ref['map_sha256'][:12]}` at {ref['encoded_bytes']:,} bytes. "
                 f"Predeclared deployment seed {first['seed']} took {first['seconds']:.4f} s, "
                 f"scored {first['fitness_evaluations']:,} candidates and proposed `{first['map_sha256'][:12]}` "
                 f"at {first['encoded_bytes']:,} estimated file bytes, with integer objective gap {first['objective_gap']:,}. "
                 f"Full DE produced {len(full_histories)} distinct best-so-far objective trajectories.", "",
                 "| Full DE versus | Seed pairs | Nonzero | Win / tie / loss | Exact Wilcoxon p | Holm p |",
                 "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for arm, name in zip(ARMS[1:], LABELS[1:]):
        a = summary["comparisons"][arm]
        rows.append(f"| {name} | {a['pairs']} | {a['nonzero_pairs']} | {a['wins']} / {a['ties']} / {a['losses']} | "
                    f"{a['p_exact_two_sided']:.6g} | {a['p_holm']:.6g} |")
    rows.extend(["", "Lower objective wins. An exact integer tie is reported as a tie and omitted from signed ranks. "
                 "The two-sided sign-flip test uses midranks for tied absolute differences and assumes symmetric paired differences. "
                 "Holm correction covers the three comparisons at α = .05. With all zero differences the exact null is "
                 "degenerate, giving p = 1 with zero informative pairs. Exact-match intervals are binomial intervals "
                 "conditional on this objective and profile. "
                 "Surrogate gaps are in integer objective units and do not measure perplexity or memory.", "",
                 f"The four stochastic arms return {len(summary['unique_allocations'])} distinct maps in aggregate. "
                 "The predeclared seed is the primary hardware candidate. "
                 f"Compatibility check returned “{archive['status']}”. See the "
                 "[archived deployment verification](cpu-de-archived-deployment.json) for provenance and scope.", "",
                 "[Manifest and traces](../manifests/cpu-de-optimizer.json) · [Editable vector plots](cpu-de-optimizer.svg)", ""])
    (EVIDENCE / "cpu-de-optimizer.md").write_text("\n".join(rows), encoding="utf-8")
    plot(data, EVIDENCE / "cpu-de-optimizer.svg")


if __name__ == "__main__":
    run()
