"""Question C: peak minus file bytes for every saved deployment with a peak working set."""
from common import *
from statistics import fmean, stdev
packs={}
def walk(o,src):
    if isinstance(o,dict):
        if "sha256" in o and "total_file_bytes" in o: packs.setdefault(o["sha256"],{}).update({k:o[k] for k in("total_file_bytes","unit_map") if k in o})
        for v in o.values(): walk(v,src)
    elif isinstance(o,list):
        for v in o: walk(v,src)
docs={}
for p in sorted(M.glob("*.json")):
    d=read(p); docs[p.name]=d; walk(d,p.name)
rows=[]
for n,d in docs.items():
    if not isinstance(d,dict) or not isinstance(d.get("visits"),dict): continue
    for label,v in d["visits"].items():
        if not isinstance(v,dict) or not v.get("peak_working_set_bytes"): continue
        pk=packs.get(v.get("gguf_sha256"),{})
        size=pk.get("total_file_bytes"); um=pk.get("unit_map")
        cap=d.get("plan",{}).get("working_set_cap_bytes") or 1_600_000_000
        rows.append(dict(manifest=n,visit=label,map=counts(um) if um else "?",sha=v.get("gguf_sha256","")[:10],cap=cap,file_bytes=size,peak=v["peak_working_set_bytes"],overhead=v["peak_working_set_bytes"]-size if size else "",commit=v.get("peak_commit_bytes")))
write_csv("c_overhead_visits.csv",rows)
g={}
for r in rows:
    if r["overhead"]!="": g.setdefault((r["map"]),[]).append(r)
out=[]
for k,v in sorted(g.items(),key=lambda x:x[1][0]["file_bytes"]):
    o=[r["overhead"]/1e6 for r in v]
    out.append(dict(map=k,files=len({r["sha"] for r in v}),visits=len(o),file_MB=round(fmean(r["file_bytes"] for r in v)/1e6,3),mean=round(fmean(o),3),sd=round(stdev(o),3) if len(o)>1 else "",min=round(min(o),3),max=round(max(o),3)))
table(out);write_csv("c_overhead_by_map.csv",out)
print(len(rows),"visits;", sum(r["overhead"]=="" for r in rows),"without file size")
pr=Counter((r["manifest"]) for r in rows);print(pr)
print("corr plan residuals",docs["cpu-de-corrective-plan.json"]["plan"]["training_proxy"])
