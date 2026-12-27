"""Question E: additive prediction against saved full-model KL; and Question D: map differences between draws."""
from common import *
from statistics import fmean, stdev
names=[("cpu-calibration-draw",2026121201),("cpu-de-study-3-seed-2026121202",2026121202),("cpu-de-study-3-seed-2026121203",2026121203)]+[(f"cpu-de-prospective-seed-{s}",s) for s in SEEDS]
rows=[];maps={};act={}
for n,s in names:
    d=read(M/f"{n}.json"); L=d.get("draw_losses"); base=d["draw_baseline"]["measurement"]["metrics"]["mean_kl"]["mean"]
    if L is None: print("no losses",n); continue
    items=[("allocator",a["unit_map"],a["quality"]) for a in d["phase_attempts"].values() if "quality" in a]
    items.append(("activation",d["activation_pack"]["unit_map"],d["activation_train_quality"]))
    for k,m,qv in items:
        mm=qv["measurement"]["metrics"]["mean_kl"]; pred=base+sum(L[u][f] for u,f in m.items())
        rows.append(dict(source=n,draw=s,map_kind=k,counts=counts(m),base_kl=base,predicted=round(pred,6),measured=mm["mean"],measured_se=mm["error"],ratio=round(mm["mean"]/pred,4),error=round(mm["mean"]-pred,6)))
        if s in SEEDS: (maps if k=="allocator" else act)[s]=m
# fixed-prefix block profiles
s=read(M/"p1-p5-blocks.json"); from phasecert.cpu_study import original_and_new
L,base=original_and_new(s,read(M/"cpu-calibration-draw.json"))["fixed-prefix"][:2]
def add(src,kind,m,met): 
    if not m or set(m)!=set(L): return
    pred=base+sum(L[u][f] for u,f in m.items()); mm=met["mean_kl"]
    rows.append(dict(source=src,draw="fixed-prefix",map_kind=kind,counts=counts(m),base_kl=base,predicted=round(pred,6),measured=mm["mean"],measured_se=mm["error"],ratio=round(mm["mean"]/pred,4),error=round(mm["mean"]-pred,6)))
add("p1-p5-blocks","uniform Q5_K",{u:"q5_k" for u in L},s["uniform_train_quality"]["metrics"])
seen=set()
def find(o,src):
    if isinstance(o,dict):
        m=o.get("unit_map") or o.get("allocation")
        met=o.get("metrics") or (o.get("quality") or {}).get("metrics") if isinstance(o.get("quality"),(dict,type(None))) else o.get("metrics")
        if isinstance(m,dict) and isinstance(met,dict) and "mean_kl" in met and (src,fp(m)) not in seen: seen.add((src,fp(m))); add(src,"mixed",m,met)
        for k,v in o.items(): find(v,src)
    elif isinstance(o,list):
        for v in o: find(v,src)
for f in ("p1-p5-blocks","p1-p5-block-kl-ablation","p6-followup","p6-smaller-maps"):
    d=read(M/f"{f}.json")
    mp={}
    def packs(o):
        if isinstance(o,dict):
            if "unit_map" in o:
                for k in ("sha256","map_sha256"): 
                    if k in o: mp[o[k]]=o["unit_map"]
            for v in o.values(): packs(v)
        elif isinstance(o,list):
            for v in o: packs(v)
    packs(d)
    find(d,f)
    for k,v in (d.get("measured_quality") or {}).items():
        m=next((mm for h,mm in mp.items() if h.startswith(k) or k.startswith(h)),v.get("unit_map"))
        if m and (f,fp(m)) not in seen: seen.add((f,fp(m))); add(f,"mixed",m,v["metrics"])
    c=d.get("control_train_quality")
    if c: print(f,"control keys",list(c),list(d)[14:])
table(rows);write_csv("e_additivity.csv",rows)
print("\nPairwise ranking within draw (allocator vs activation, same byte count):")
rk=[]
for n,sd in names:
    a=[r for r in rows if r["draw"]==sd]
    if len(a)==2:
        p,m=a[1]["predicted"]-a[0]["predicted"],a[1]["measured"]-a[0]["measured"]
        rk.append(dict(draw=sd,pred_advantage_allocator=round(p,6),measured_advantage=round(m,6),same_sign=p*m>0,se_each=a[0]["measured_se"]))
table(rk);write_csv("e_ranking.csv",rk)
r=[x["ratio"] for x in rows if x["map_kind"]!="uniform Q5_K"];print("ratio mean",fmean(r),"sd",stdev(r),min(r),max(r))
print("\nHamming distance (blocks) between allocator maps at study cap:")
for a in SEEDS: print(a,[sum(maps[a][u]!=maps[b][u] for u in L) for b in SEEDS],"vs activation:",sum(maps[a][u]!=act[a][u] for u in L),"act-map id",fp(act[a])[:8],"q4 blocks",sorted(int(u[4:]) for u in L if maps[a][u]=="q4_k"))
print("activation q4 blocks",sorted(int(u[4:]) for u in L if act[SEEDS[0]][u]=="q4_k"))
