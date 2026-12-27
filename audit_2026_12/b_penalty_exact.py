"""Exact optimum of the penalty arm's own objective (exploratory, cached profiles only), via DP over format counts/bytes."""
from common import *
from phasecert.cpu_de_study import problem_for
from phasecert.cpu_budget_protocol import ScopedPenalty
signed=read(M/"p1-p5-blocks.json"); CAP=1_600_000_000
def pareto_dp(problem):
    """best (J, vector) for each reachable byte total; block costs are identical so this stays small"""
    st={problem.fixed_bytes:(0,())}
    for c,s in zip(problem.costs,problem.sizes):
        n={}
        for b,(j,v) in st.items():
            for r in range(len(c)):
                k=b+s[r];x=(j+c[r],v+(r,))
                if k not in n or x<n[k]: n[k]=x
        st=n
    return st
rows=[]
for s in SEEDS:
    d=draw(s); p=problem_for(signed,d["draw_losses"],CAP); st=pareto_dp(p); pen=ScopedPenalty(p,CAP)
    vals=sorted((pen.objective(v),v,b) for b,(j,v) in st.items())
    mixed=next(x for x in vals if len(set(x[1]))>1)
    q5=(1,)*28; ret=d["competitive"][str(s)]["penalty_only"]["candidate"]; rv=p.vector(ret["allocation"])
    fm=lambda v:counts(p.assignment(v))
    rows.append(dict(draw=s,byte_totals=len(st),returned=fm(rv),returned_obj=pen.objective(rv),q5_obj=pen.objective(q5),exact_map=fm(vals[0][1]),exact_obj=vals[0][0],exact_bytes=vals[0][2],exact_mixed=fm(mixed[1]),exact_mixed_obj=mixed[0],exact_mixed_bytes=mixed[2],returned_excess_pct=round(100*(pen.objective(rv)/vals[0][0]-1),1)))
table(rows);write_csv("b_penalty_exact.csv",rows)
