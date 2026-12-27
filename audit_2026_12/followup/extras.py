"""Missing scoring runs with timings, manuscript versions, and symbols lost in the submitted PDF. Read-only elsewhere."""
import re, sys, hashlib, datetime
from statistics import fmean
from analysis import out, table, SEEDS, hard, TASKS, read, M, ROOT, block
sup = read(M / "cpu-de-final-supplement-v1.json"); t = {}
for task in TASKS:
    v = [c["wall_seconds"] for c in sup["commands"] if re.search(r"-%s(-added)?(-\d+)?\.stdout" % task, c["stdout"]) and "extension-" not in c["stdout"] and not c.get("error")]
    t[task] = (len(v), fmean(v))
print("saved seconds per scoring command (cpu-de-final-supplement-v1.json: commands[].wall_seconds)", {k: (n, round(x, 1)) for k, (n, x) in t.items()})
miss, seen = [], set()
for cap in (1500, 1700):
    for s in SEEDS:
        sha = hard(cap, s)["sha256"]
        for task in TASKS:
            need = 4 if task in TASKS[:2] else 1; got = sum(x is not None for x in block(sha, "option_a", task))
            if sha not in seen: miss.append({"cap_mb": cap, "first_draw": s, "file_sha256": sha, "task": task, "commands_missing": need - got, "seconds_estimate": (need - got) * t[task][1]})
        seen.add(sha)
out("p1_missing_expanded_scores.csv", miss); print(len(seen), "files", sum(r["commands_missing"] for r in miss), "commands", round(sum(r["seconds_estimate"] for r in miss) / 60, 1), "min")
P = ROOT.parent
V = [("repository", "paper/draft.md"), ("repository", "paper/phasecert-de.tex"), ("repository", "paper/phasecert-de.pdf"), ("repository, supplement", "paper/experimental-supplement.md"),
     ("course folder, outside repository", "Final Phase-Cert Submission/Group-14_Proposed_Solution_and_Experimentation_PhaseCert_DE.pdf"),
     ("course folder, outside repository", "assignment_2_submissions/Group-14_Proposed_Solution_and_Experimentation.docx"),
     ("course folder, outside repository", "assignment_2_submissions/Group-14_Proposed_Solution_and_Experimentation.pdf"),
     ("course folder, outside repository", "sendable/paper/draft.md"),
     ("course folder, outside repository", "Final selected topics/ST-AI-2026-A2-Group14-PhaseAwareMPQ-claude/paper/draft.md"),
     ("course folder, outside repository", "ST-AI-2026-A2-Group14-PhaseAwareMPQ/paper/draft.md")]
de = "PhaseCert-DE: Memory-Verified Differential Evolution for Block-Wise Mixed-Precision Quantization of Large Language Models on CPUs"
title = {0: de, 1: de, 2: de, 3: "PhaseCert-DE experimental supplement", 4: de, 5: "PhaseCert: Memory-Verified Block-Wise Mixed-Precision Quantization on a CPU", 6: "PhaseCert: Memory-Verified Block-Wise Mixed-Precision Quantization on a CPU", 7: "PhaseCert", 8: "PhaseCert", 9: "Latency-aware allocation feasibility for layer-wise mixed-precision LLM quantization"}
rows = []
for i, (where, name) in enumerate(V):
    p = (ROOT if where.startswith("repository") else P) / name; b = p.read_bytes()
    rows.append({"location": where, "file": name, "format": p.suffix[1:], "modified_local": datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M"), "bytes": len(b), "title": title[i], "sha256": hashlib.sha256(b).hexdigest()})
out("p3_versions.csv", rows); table(rows, ["location", "file", "modified_local", "bytes"])
S = [(6, "KL_jf = KL(a(j,f)) KL(a0)", "Delta-KL_jf = KL(a(j,f)) - KL(a0)", "Delta, minus"), (6, "B(F1)=84", "B(F-1)=84", "minus"),
     (6, "Eq. 1 sums run to B1", "B-1", "minus"), (6, "Eq. 1: round(10^6 KL)", "round(10^6 Delta-KL)", "Delta"), (6, "Eq. 1: E(x) Cs, 0xj<F, xj", "E(x) <= Cs, 0 <= xj < F, xj element of [set symbol also lost; probably Z]", "less-or-equal, element-of, set symbol"),
     (6, "UijU(0,1)", "Uij ~ U(0,1)", "tilde"), (6, "Eq. 2: 0.35+0.50(1pg1)", "0.35+0.50(1-p_{g-1})", "minus"), (6, "Eq. 2: xa + mg(xb xc)", "xa + mg(xb - xc)", "minus"),
     (7, "Eq. 2: j=j", "j = j*", "star"), (7, "e=E(z)Cs>0", "e=E(z)-Cs>0", "minus"), (11, "since LLc", "since L <= Lc", "less-or-equal"),
     (18, "max(0, E + H C) / C x 10 x (B2F + 1)", "max(0, E + H - C) / C x 10^6 x (B2F + 1)", "minus, superscript six"),
     (18, "Table 9: penalty headroom 1.166", "-1.166", "minus"), (18, "Tables 9, 9a heading + / = /", "+ / = / -", "minus"), (19, "PIQA ... from 0.446 percentage points", "-0.446", "minus")]
out("p3_lost_symbols.csv", [{"pdf_page": a, "submitted_pdf_shows": b, "should_read": c, "lost": d} for a, b, c, d in S])
