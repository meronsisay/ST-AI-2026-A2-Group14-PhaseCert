"""Question C: 1,700 MB first proposals, formula-only counterfactuals, and server-log memory breakdown."""
from common import *
import re
from statistics import fmean,median
rows=[r for r in csv.DictReader(open(OUT/"c_overhead_visits.csv",encoding="utf8")) if r["overhead"] and r["map"]!="?" and int(r["overhead"])>0]
J=read(M/"cpu-de-budget-v1-1700.json");ms=[]
for s in SEEDS:
    c=J["cases"][str(s)];p=c["proposals"]["hard_verified"]
    for q,sc in zip(p,c["screening"]): ms.append(dict(draw=s,slot=sc["slot"],map=counts(q["allocation"]),map_id=fp(q["allocation"])[:10],file_bytes=q["encoded_bytes"],outcome=sc["outcome"],peak=J["visits"][sc["visit"]]["peak_working_set_bytes"] if "visit" in sc else ""))
table(ms);write_csv("c_1700_screening.csv",ms);print("distinct first maps",len({r["map_id"] for r in ms if r["slot"]==1}))
early=[r for r in rows if not re.search("budget|robust|extension",r["manifest"])]
old_corr=[r for r in rows if r["manifest"] in("cpu-ram-pilot.json","cpu-feasibility.json","cpu-calibration-draw.json","cpu-de-study-3-seed-2026121202.json","cpu-de-study-3-seed-2026121203.json","cpu-de-corrective.json")]
mix=lambda x:[int(r["overhead"]) for r in x if r["map"] not in("28/0/0/0","0/0/0/28")]
print("earlier non-Q4/Q8-uniform n",len(mix(early)),"mean",fmean(mix(early)),"max",max(mix(early)),"; pre-prospective n",len(mix(old_corr)),"mean",fmean(mix(old_corr)),"max",max(mix(old_corr)))
print("threshold: any overhead above",1_700_000_000-1508857888,"rejects all seven")
rules={"paper constant 190.827":190827488,"pilot max 194.334 (Q5_K residual, saved in the frozen plan)":194333664,"mean pre-prospective mixed/Q5":fmean(mix(old_corr)),"max pre-prospective mixed/Q5":max(mix(old_corr)),"paper constant + 5 MB":195827488}
# distinct (artifact, cap) cases: 'fits' = every saved visit within that visit's own cap
cases={}
for r in rows: cases.setdefault((r["sha"],int(r["cap"])),[]).append(r)
out=[]
for n,o in rules.items():
    t=Counter()
    for (_,cap),v in cases.items():
        pred=int(v[0]["file_bytes"])+o<=cap; fit=all(int(r["peak"])<=cap for r in v); t[("accept" if pred else "reject")+("_fits" if fit else "_over")]+=1
    out.append(dict(rule=n,cases=len(cases),correct_accept=t["accept_fits"],correct_reject=t["reject_over"],false_accept=t["accept_over"],false_reject=t["reject_fits"],rejects_1700_first=1508857888+o>1.7e9))
table(out);write_csv("c_formula_rules.csv",out)
print("\nServer-log buffers (MiB) and residual = peak - all logged buffers");g={}
docs={n:read(M/n) for n in {r["manifest"] for r in rows}}
for r in rows:
    d=docs[r["manifest"]];v=d["visits"][r["visit"]];cid=(v.get("receipt") or {}).get("command_id")
    if cid is None: continue
    p=ROOT/d["commands"][cid]["stderr"].replace("\\","/")
    if not p.is_file(): continue
    t=p.read_text(encoding="utf8",errors="replace");b={k:float(x) for k,x in re.findall(r"(\w+) +(?:model |KV |compute |output )?buffer size = +([\d.]+) MiB",t) if 0} 
    q=[(a,k,float(x)) for a,k,x in re.findall(r"(\w+) +(model|KV|compute|output) buffer size = +([\d.]+) MiB",t)]
    tot=sum(x for *_,x in q);rep=sum(x for a,k,x in q if a=="CPU_REPACK")
    g.setdefault(r["map"],[]).append((rep,sum(x for a,k,x in q if k=="model"),sum(x for a,k,x in q if k=="compute"),int(r["peak"])/2**20-tot))
table([dict(map=k,n=len(v),repack=round(v[0][0],1),model=round(v[0][1],1),compute=v[0][2],residual_mean=round(fmean(x[3] for x in v),2)) for k,v in g.items()])
