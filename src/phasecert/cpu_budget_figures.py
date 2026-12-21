"""Render editable SVGs directly from verified resident-budget observations."""

from html import escape
from math import ceil, floor, log10
from statistics import fmean

from .cpu_budget_protocol import CAPS, METHODS
from .cpu_budget_report import FIGURES, LABELS, NAME

COLORS = {"hard_verified": "#006b65", "penalty_only": "#9a4a09", "activation_adjusted": "#5945a0",
          "activation_original": "#8d57a3", "q4_k": "#2165a0", "q5_k": "#536373",
          "q8_0": "#766852", "fp16": "#797979", "gptq_cpu": "#a63e46"}


def label(x, y, value, *, size=13, anchor="start", color="#25344a", extra=""):
    return (f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" fill="{color}" '
            f'font-size="{size}" {extra}>{escape(str(value))}</text>')


def line(x, y, xx, yy, *, stroke="#dce4ed", width=1, extra=""):
    return (f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{xx:.2f}" y2="{yy:.2f}" '
            f'stroke="{stroke}" stroke-width="{width}" {extra}/>')


def node(x, y, color, status, tooltip):
    fill = color if status == "within cap" else "#ffffff"
    marker = f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="{fill}" stroke="{color}" stroke-width="2"/>'
    if status == "over cap":
        marker += line(x-4, y+4, x+4, y-4, stroke=color, width=1.5)
    return f'<g><title>{escape(tooltip)}</title>{marker}</g>'


def ticks(low, high):
    width = high-low
    base = 10**floor(log10(width/4))
    step = next(base*v for v in (1, 2, 5, 10) if base*v >= width/5)
    lower = floor(low/step)*step
    upper = ceil(high/step)*step
    if upper == lower:
        upper += step
    return [lower+step*i for i in range(round((upper-lower)/step)+1)]


def canvas(title, note, width=1040, height=578):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<g font-family="Inter, Segoe UI, sans-serif">',
            f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
            label(36, 45, title, size=25, extra='font-weight="600"'), label(36, 70, note, size=13)]


def legend(parts, methods, top):
    for i, method in enumerate(methods):
        x, y = 777, top+23*i
        parts.extend((line(x, y-4, x+17, y-4, stroke=COLORS[method], width=2),
                      label(x+23, y, LABELS[method], size=12)))


def performance_groups(result, outcome):
    groups = {}
    for cap in map(str, CAPS):
        for method in METHODS:
            entries = [case["arms"].get(method) for case in result["cases"][cap].values()]
            entries = [r for r in entries if r and r["completed_both"] and
                       (r["quality"] if outcome in ("wikitext2", "c4") else r["metrics"][outcome]["n"] == 2)]
            for state in (True, False):
                rows = [r for r in entries if r["eligible"] == state]
                if not rows:
                    continue
                y = [(r["quality"][outcome] if outcome in ("wikitext2", "c4") else r["metrics"][outcome]["mean"])
                     for r in rows]
                peak = fmean(r["metrics"]["peak_working_set_bytes"]["mean"] for r in rows)/1e6
                groups.setdefault(method, []).append((int(cap)//1_000_000, peak, fmean(y),
                                                       "within cap" if state else "over cap", len(rows)))
    for method in ("q4_k", "q5_k"):
        fixed = result["historical_fixed"][method]
        row = fixed[str(CAPS[1])]
        y = row["quality"][outcome] if outcome in ("wikitext2", "c4") else row["metrics"][outcome]["mean"]
        peak = row["metrics"]["peak_working_set_bytes"]["mean"]/1e6
        eligible = [int(cap)//1_000_000 for cap, r in fixed.items() if r["eligible"]]
        groups[method] = [(", ".join(map(str, eligible)) or "none", peak, y, "archived", len(row["visits"]))]
    original = [r["activation_original"][str(CAPS[1])] for r in result["historical_matched"].values()]
    if original:
        y = [r["quality"][outcome] if outcome in ("wikitext2", "c4") else r["metrics"][outcome]["mean"] for r in original]
        peak = fmean(r["metrics"]["peak_working_set_bytes"]["mean"] for r in original)/1e6
        groups["activation_original"] = [("1600, 1700", peak, fmean(y), "archived", len(original))]
    return groups


def draw_performance(title, outcome_pairs, result):
    height = 578 if len(outcome_pairs) == 1 else 916
    parts = canvas(title, "Means of completed draws at observed process-lifetime peak working set", height=height)
    for panel, (outcome, ytitle) in enumerate(outcome_pairs):
        groups = performance_groups(result, outcome)
        points = [row for rows in groups.values() for row in rows]
        xs = ticks(min([p[1] for p in points])-4, max([p[1] for p in points])+8)
        values = [p[2] for p in points]
        ys = ticks(min(values)-.02, max(values)+.04)
        x0, x1, y0, y1 = 82, 737, 425+385*panel, 105+385*panel
        xx = lambda value: x0+(x1-x0)*(value-xs[0])/(xs[-1]-xs[0])
        yy = lambda value: y0-(y0-y1)*(value-ys[0])/(ys[-1]-ys[0])
        for v in ys:
            parts += [line(x0, yy(v), x1, yy(v)), label(x0-11, yy(v)+4, f"{v:g}", size=11, anchor="end")]
        for v in xs:
            parts += [line(xx(v), y1, xx(v), y0), label(xx(v), y0+19, f"{v:g}", size=11, anchor="middle")]
        parts += [line(x0, y0, x1, y0, stroke="#526276"), line(x0, y1, x0, y0, stroke="#526276"),
                  label((x0+x1)/2, y0+40, "Observed peak working set (decimal MB)", anchor="middle"),
                  label(22, (y0+y1)/2, ytitle, anchor="middle", extra=f'transform="rotate(-90 22 {(y0+y1)/2})"')]
        for method, rows in groups.items():
            color = COLORS[method]
            fits = [(xx(row[1]), yy(row[2])) for row in rows if row[3] == "within cap"]
            if len(fits) > 1:
                coord = " ".join(f"{x:.2f},{y:.2f}" for x, y in fits)
                parts.append(f'<polyline points="{coord}" fill="none" stroke="{color}" stroke-width="1.7"/>')
            for cap, peak, y, state, n in rows:
                tip = f"{LABELS[method]} | {cap} MB | {peak:.6f} MB peak | {y:.6f} | {state} | n={n}"
                parts.append(node(xx(peak), yy(y), color, state, tip))
        legend(parts, groups, y1+18)
    parts += [label(36, height-42, "Filled = within cap. Slashed = over cap. Open = archived reference."),
              label(36, height-21, "Unavailable points are omitted. FP16, Q8_0 and GPTQ reference values are in the evidence table.", size=12),
              "</g></svg>"]
    return "\n".join(parts)+"\n"


def compliance(result):
    parts = canvas("Resident-budget compliance", "Both independent visits must satisfy the resident cap")
    x0, y0, y1 = 85, 426, 105
    centers = (211, 416, 621)
    yy = lambda rate: y0-(y0-y1)*rate
    for tick in range(0, 101, 25):
        y = yy(tick/100)
        parts += [line(x0, y, 735, y), label(x0-10, y+4, f"{tick}%", anchor="end")]
    for i, cap in enumerate(CAPS):
        parts.append(label(centers[i], y0+50, f"{cap//1_000_000} MB", anchor="middle"))
    for off, method in enumerate((*METHODS, "q4_k", "q5_k")):
        color = COLORS[method]
        for i, cap in enumerate(map(str, CAPS)):
            x = centers[i]+(off-2)*23
            row = result["descriptive"][cap].get(method)
            if method in result["historical_fixed"]:
                ref = result["historical_fixed"][method][cap]
                n, total = sum(v["status"] == "completed within cap" for v in ref["visits"]), len(ref["visits"])
            elif row and row["observed"]:
                n, total = row["eligible"], row["scheduled"]
            else:
                parts.append(label(x, y0+19, "·", size=16, anchor="middle", color=color))
                continue
            y = yy(n/total)
            parts.append(line(x, y0, x, y, stroke=color, width=12))
            parts.append(label(x, y-5, f"{n}/{total}", size=10, anchor="middle", color=color))
    legend(parts, (*METHODS, "q4_k", "q5_k"), 125)
    parts += [label(36, 520, "The two uniform denominators are reused historical visits. Dynamic methods use scheduled draws."),
              label(36, 543, "A dot below the axis indicates an unavailable method at that operating point."),
              "</g></svg>"]
    return "\n".join(parts)+"\n"


def figures(result):
    specs = (("memory-wikitext2", "Peak memory and WikiText-2 perplexity", (("wikitext2", "Perplexity"),)),
             ("memory-c4", "Peak memory and C4 perplexity", (("c4", "Perplexity"),)),
             ("memory-throughput", "Peak memory and CPU decode throughput",
              (("short_decode_tokens_per_second", "Short decode (tokens/s)"),
               ("long_decode_tokens_per_second", "Long decode (tokens/s)"))))
    return {**{FIGURES/f"{NAME}-{suffix}.svg": draw_performance(title, axes, result)
               for suffix, title, axes in specs}, FIGURES/f"{NAME}-compliance.svg": compliance(result)}
