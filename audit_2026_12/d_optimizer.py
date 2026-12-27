"""Question D. NEW EXPLORATORY RUNS on saved sensitivity tables only. No model is loaded.
Arms: saved code's DE / random (with greedy repair); the same two with repair removed (infeasible candidates ranked by
excess bytes, always behind feasible ones); one random start + repair; greedy from all-Q8_0; exact DP; HiGHS MILP."""
from common import *
from concurrent.futures import ProcessPoolExecutor
from random import Random
from statistics import fmean, median
from time import perf_counter
import phasecert.discrete_de as dd
from phasecert.cpu_de_study import problem_for, exact_reference
CAPS={"study_cap":1369654304,"q5_file_cap":1403208736,"resident_derived_cap":1409172512}
BIG=10**15
class Ranked(dd.Problem):
    def objective(self,c):
        x=self.bytes(c)-self.cap_bytes
        return super().objective(c)+(BIG+x*10**9 if x>0 else 0)
def no_repair(p,c,_):
    s=p.bytes(c); return tuple(c),s,0,0,s>p.cap_bytes
REAL=dd.repair
def dp(p):
    st={p.fixed_bytes:(0,())}
    for c,s in zip(p.costs,p.sizes):
        n={}
        for b,(j,v) in st.items():
            for r in range(4):
                k=b+s[r]
                if k>p.cap_bytes: continue
                x=(j+c[r],v+(r,))
                if k not in n or x<n[k]: n[k]=x
        st=n
    return min(st.values())
def job(a):
    draw_seed,capname=a
    signed=read(M/"p1-p5-blocks.json"); loss=draw(draw_seed)["draw_losses"]; p=problem_for(signed,loss,CAPS[capname]); out=[]
    def add(arm,seed,obj,first,evals,sec,feasible=True): out.append(dict(cap=capname,draw=draw_seed,arm=arm,seed=seed,objective=obj,gap=obj-opt if feasible else None,first_hit_evals=first,evals=evals,seconds=sec,feasible=feasible))
    t=perf_counter(); opt,_=dp(p); add("exact_dp",0,opt,None,None,perf_counter()-t)
    t=perf_counter(); r=exact_reference(signed,p,loss); add("milp_highs",0,r["objective"],None,None,r["seconds"])
    t=perf_counter(); v,_,st,cmp_,_=REAL(p,(3,)*28,False); add("greedy_from_q8_plain",0,p.objective(v),None,1,perf_counter()-t)
    t=perf_counter(); v,*_=REAL(p,(3,)*28,True); add("greedy_from_q8_excess_aware",0,p.objective(v),None,1,perf_counter()-t)
    for s in range(1,31):
        rng=Random(s); t=perf_counter(); v,*_=REAL(p,tuple(rng.randrange(4) for _ in range(28)),True); add("one_random_start_repair",s,p.objective(v),1 if p.objective(v)==opt else None,1,perf_counter()-t)
        for arm,name,rep,q in (("phasecert_de","DE_repair",REAL,p),("fixed_mutation","DE_fixed_mutation_repair",REAL,p),("random_search","random_repair",REAL,p),
                               ("phasecert_de","DE_no_repair",no_repair,Ranked(*[getattr(p,f) for f in ("units","formats","costs","sizes","fixed_bytes","cap_bytes")])),
                               ("random_search","random_no_repair",no_repair,Ranked(*[getattr(p,f) for f in ("units","formats","costs","sizes","fixed_bytes","cap_bytes")]))):
            dd.repair=rep; t=perf_counter(); r=dd.optimize(q,s,arm=arm); sec=perf_counter()-t; dd.repair=REAL
            h=r["best_objective_history"]; g=h.index(opt) if opt in h else None
            add(name,s,r["objective"],None if g is None else 32*(g+1),r["fitness_evaluations"],sec,r["encoded_bytes"]<=p.cap_bytes)
    return out
if __name__=="__main__":
    t=perf_counter()
    with ProcessPoolExecutor(5) as ex: rows=[r for x in ex.map(job,[(s,c) for c in CAPS for s in SEEDS]) for r in x]
    write_csv("d_optimizer_runs.csv",rows); out=[]
    def q(v,n,frac):   # evaluations by which >= frac of all n runs hit the optimum
        import math; k=math.ceil(frac*n); v=sorted(v); return v[k-1] if len(v)>=k else "not reached"
    for c in CAPS:
        q5=30
        for a in dict.fromkeys(r["arm"] for r in rows):
            x=[r for r in rows if r["cap"]==c and r["arm"]==a]; ok=[r for r in x if r["feasible"]]
            hits=[r["first_hit_evals"] for r in x if r["first_hit_evals"]]
            optobj={r["draw"]:r["objective"] for r in rows if r["cap"]==c and r["arm"]=="exact_dp"}
            rel=[100*r["gap"]/optobj[r["draw"]] for r in ok]
            out.append(dict(cap=c,arm=a,exact_hits=f"{sum(r['gap']==0 for r in ok)}/{len(x)}",mean_gap_pct=round(fmean(rel),3) if rel else "",worst_gap_pct=round(max(rel),3) if rel else "",infeasible=len(x)-len(ok),evals_50pct=q(hits,len(x),.5) if hits else "",evals_95pct=q(hits,len(x),.95) if hits else "",mean_ms=round(1000*fmean(r["seconds"] for r in x),3)))
    table(out); write_csv("d_optimizer_summary.csv",out); print("wall",perf_counter()-t)
