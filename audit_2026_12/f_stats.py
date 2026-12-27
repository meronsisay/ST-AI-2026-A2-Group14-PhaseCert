"""Question F: recompute primary, McNemar and Holm results; verify optimizer traces and per-item data."""
from common import *
from itertools import product
from math import comb
from statistics import fmean
A=read(M/"cpu-de-prospective-analysis.json"); an=A["analysis"]; cases=A["draws"]
def wil(d):
    x=[v for v in d if v]; n=len(x)
    if not n: return 1.0
    a=sorted(abs(v) for v in x); rk={v:fmean(i+1 for i,y in enumerate(a) if y==v) for v in a}
    r=[rk[abs(v)] for v in x]; W=sum(k for k,v in zip(r,x) if v>0); T=sum(r); obs=abs(2*W-T)
    return sum(abs(2*sum(k for k,s in zip(r,sg) if s)-T)>=obs-1e-9 for sg in product((0,1),repeat=n))/2**n
def mc(b,c): n=b+c; return min(1,2*sum(comb(n,i) for i in range(min(b,c)+1))/2**n) if n else 1.0
def holm(p):
    o=sorted(p,key=p.get);m=0;out={}
    for i,k in enumerate(o): m=max(m,min(1,(len(o)-i)*p[k]));out[k]=m
    return out
def peaks(s,arm): d=draw(s);return [d["visits"][v]["peak_working_set_bytes"] for v in d["competitive"][str(s)][arm]["visits"]]
P={a:{s:peaks(s,a) for s in SEEDS} for a in("hard_verified","penalty_only")}
d=[fmean(P["penalty_only"][s])-fmean(P["hard_verified"][s]) for s in SEEDS]
print("primary mean",fmean(d),"p",wil(d),"saved",an["primary_headroom"]["mean_paired_difference"],an["primary_headroom"]["p_exact_two_sided"])
ok={a:[all(p<=1.6e9 for p in P[a][s]) for s in SEEDS] for a in P}
b=sum(h and not q for h,q in zip(ok["hard_verified"],ok["penalty_only"]));c=sum(q and not h for h,q in zip(ok["hard_verified"],ok["penalty_only"]))
print("1600 success hard",sum(ok["hard_verified"]),"penalty",sum(ok["penalty_only"]),"McNemar",mc(b,c),"saved",an["competitive_binary"]["success"])
bad=0;fam=0
def check(name,tests,getter):
    global bad,fam
    ps={}
    for k,t in tests.items():
        a,bb=getter(k); df=[a[s]-bb[s] for s in a]
        ps[k]=wil(df)
        if t["p_exact_two_sided"] is None or t["mean_paired_difference"] is None: print("saved null",name,k,{x:t[x] for x in t if not isinstance(t[x],(dict,list))},"ours",ps[k],fmean(df));continue
        # saved values flip sign for higher-is-better endpoints, so magnitudes are compared
        if abs(ps[k]-t["p_exact_two_sided"])>1e-12 or abs(abs(fmean(df))-abs(t["mean_paired_difference"]))>1e-6*max(1,abs(fmean(df))): bad+=1;print("MISMATCH",name,k,ps[k],t["p_exact_two_sided"])
    h=holm(ps)  # all-tied endpoints stay in the family with p=1, as the project does
    for k,t in tests.items():
        if t.get("p_holm") is None: continue
        if abs(h[k]-t["p_holm"])>1e-12: bad+=1;print("HOLM MISMATCH",name,k,h[k],t["p_holm"])
    fam+=1;print(name,"tests",len(ps),"min Holm p",min(h.values()),"significant",[k for k in h if h[k]<.05])
o={s:cases[str(s)]["observations"] for s in SEEDS}
g=lambda k:tuple({s:o[s][m]["quality"][k] for s in SEEDS} for m in("phasecert_de","activation"))
check("matched_quality",an["matched_tests"]["matched_quality"],g)
def raw(m,s,k):
    dd=draw(s);v=[dd["visits"][x["visit"]] for x in dd["plan"]["matched"]["order"] if x["method"]==m]
    return fmean(x["peak_working_set_bytes"] for x in v) if k=="peak_working_set_bytes" else o[s][m]["deployment"][k]["mean"]
check("matched_deployment",an["matched_tests"]["matched_deployment"],lambda k:tuple({s:raw(m,s,k) for s in SEEDS} for m in("phasecert_de","activation")))
# traces, recomputed from the 840 raw run files
T={};nfile=0
for s in SEEDS:
    pth=ROOT/cases[str(s)]["optimizer"]["path"]; opt=read(pth/"milp.json")["reference"]["objective"]
    for f in sorted(pth.glob("??-*.json")):
        r=read(f)["run"];nfile+=1;h=[x-opt for x in r["best_objective_history"]]
        T.setdefault((s,r["arm"]),[]).append(dict(first_hit=h.index(0) if 0 in h else len(h),gap_area=(sum(h[1:-1])+(h[0]+h[-1])/2)/(len(h)-1),final_gap=h[-1],infeasible_fraction=r["pre_repair_over_cap_candidates"]/r["fitness_evaluations"],repair_moves=r["repair_steps"],seconds=r["seconds"]))
print("trace files",nfile)
import math
for a in("phasecert_de","fixed_mutation","plain_repair","random_search"):
    x=[r for s in SEEDS for r in T[s,a]]; e=sorted(32*(r["first_hit"]+1) for r in x)
    print(a,"hits",sum(r["final_gap"]==0 for r in x),"/",len(x),"mean first-hit gen",round(fmean(r["first_hit"] for r in x),3),"evals 50%",e[math.ceil(.5*len(e))-1],"95%",e[math.ceil(.95*len(e))-1],"sec",round(fmean(r["seconds"] for r in x),3))
for f in("adaptive_vs_fixed","optimizer_controls_exploratory"):
    check(f,an["nested_optimizer_tests"][f],lambda k:tuple({s:fmean(r[k.split("/")[1]] for r in T[s,a]) for s in SEEDS} for a in("phasecert_de",k.split("/")[0])))
for cap in(1500,1700):
    J=read(M/f"cpu-de-budget-v1-{cap}.json");res={}
    for a in("hard_verified","penalty_only"): res[a]=[all(J["visits"][v]["peak_working_set_bytes"]<=cap*1e6 for v in J["cases"][str(s)]["visits"][a]) for s in SEEDS]
    b=sum(h and not q for h,q in zip(*res.values()));c=sum(q and not h for h,q in zip(*res.values()));print(cap,{k:sum(v) for k,v in res.items()},"McNemar p",mc(b,c))
print("families",fam,"mismatches",bad)
V=ROOT/"runs/raw/cpu-de-prospective/cpu-de-prospective-validation/score-cache"
n=Counter()
for f in V.glob("*.json"):
    m=read(f)["measurement"]; n["items" if "items" in m else "ppl"]+=1
    if n.total()<3 or "items" in m and n["items"]==1: print(f.name[:12],{k:(v if not isinstance(v,list) else (len(v),v[0])) for k,v in m.items()})
print("score receipts",dict(n))
