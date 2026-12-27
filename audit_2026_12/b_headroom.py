"""Question B: per-draw proposals, screening and the post-hoc 'uniform Q5_K allowed' counterfactual."""
from common import *
from statistics import fmean, stdev
from scipy.stats import wilcoxon, t as tdist
CAP=1_600_000_000
cor=read(M/"cpu-de-corrective.json")
q5=[(k,v["peak_working_set_bytes"]) for k,v in cor["visits"].items() if k.startswith("fixed-") and k.endswith("q5_k")]
print("Saved fixed Q5_K visits (cpu-de-corrective.json visits):",q5)
q5mean=fmean(p for _,p in q5)
slots=[];soft=[];summ=[]
for s in SEEDS:
    d=draw(s); caps=d["plan"]["ablation"]["hard_file_caps"]; prop=d["proposals"][str(s)]; case=d["competitive"][str(s)]
    screens={int(r["visit"].rsplit("-",1)[-1]):r for r in case["hard_verified"]["screening"]}
    peaks={a:[d["visits"][v]["peak_working_set_bytes"] for v in case[a]["visits"]] for a in ("hard_verified","penalty_only")}
    done=False
    for i,r in enumerate(prop["hard_verified"],1):
        uni=len(set(r["allocation"].values()))==1
        sc=screens.get(i)
        st=("skipped: uniform map" if uni and not done else "screened: accepted" if sc and not sc["rejected"] else "screened: rejected" if sc else "not reached")
        slots.append(dict(draw=s,slot=i,seed=r["seed"],file_cap=caps[i-1],q4_q5_q6_q8=counts(r["allocation"]),file_bytes=r["encoded_bytes"],objective=r["objective"],status=st,
            screened_peak=d["visits"][sc["visit"]]["peak_working_set_bytes"] if sc else "",returned=bool(sc and not sc["rejected"])))
        done|=bool(sc and not sc["rejected"])
    ch=case["penalty_only"]["candidate"]
    allbest=min(prop["penalty_only"],key=lambda r:(r["objective"],r["seed"]))
    for r in prop["penalty_only"]:
        soft.append(dict(draw=s,seed=r["seed"],q4_q5_q6_q8=counts(r["allocation"]),file_bytes=r["encoded_bytes"],penalised_objective=r["objective"],uniform=len(set(r["allocation"].values()))==1,returned=r==ch,best_if_uniform_allowed=r==allbest))
    h,p=fmean(peaks["hard_verified"]),fmean(peaks["penalty_only"])
    first_uni=len(set(prop["hard_verified"][0]["allocation"].values()))==1
    ch_uni=len(set(allbest["allocation"].values()))==1
    cf=q5mean if first_uni else h
    cp=q5mean if ch_uni else p
    summ.append(dict(draw=s,hard_map=counts(case["hard_verified"]["candidate"]["allocation"]),hard_peak_1=peaks["hard_verified"][0],hard_peak_2=peaks["hard_verified"][1],penalty_map=counts(ch["allocation"]),penalty_peak_1=peaks["penalty_only"][0],penalty_peak_2=peaks["penalty_only"][1],
        first_slot_uniform=first_uni,penalty_best_uniform=ch_uni,diff_reported_MB=round((p-h)/1e6,3),diff_cf_hard_only_MB=round((p-cf)/1e6,3),diff_cf_both_MB=round((cp-cf)/1e6,3)))
table(slots);print();table(soft);print();table(summ)
write_csv("b_hard_slots.csv",slots);write_csv("b_penalty_proposals.csv",soft);write_csv("b_counterfactual.csv",summ)
for k in ("diff_reported_MB","diff_cf_hard_only_MB","diff_cf_both_MB"):
    x=[r[k] for r in summ];nz=[v for v in x if v]
    m,sd=fmean(x),stdev(x);h=tdist.ppf(.975,6)*sd/7**.5
    print(k,"mean %.3f sd %.3f CI %.3f..%.3f p=%s W/T/L %d/%d/%d"%(m,sd,m-h,m+h,wilcoxon(nz,method='exact').pvalue if nz else None,sum(v>0 for v in x),x.count(0),sum(v<0 for v in x)))
print("Sensitivity of hard-only mean to Q5_K peak choice:")
