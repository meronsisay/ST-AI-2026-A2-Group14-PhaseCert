"""Question E: how many maps sit within the observed additive error of the surrogate optimum? Plus control-map check, timings."""
from common import *
import numpy as np
from statistics import fmean, stdev
CAP=1369654304; BIN=5
signed=read(M/"p1-p5-blocks.json"); b=[26320896,32169984,38384640,49717248]; fixed=signed["fixed_tensor_bytes"]+signed["gguf_non_tensor_bytes"]
from phasecert.cpu_de_study import problem_for
out=[]
for s in SEEDS:
    L=draw(s)["draw_losses"]; units=sorted(L); c=[[round(L[u][f]*1e6/BIN) for f in FMT] for u in units]
    W=max(1,0)+int(20000/BIN); off=200   # surrogate units of BIN*1e-6; offset allows small negative deltas
    st={(0,0,0):np.zeros(W)}; st[0,0,0][off]=1
    for i,row in enumerate(c):
        n={}
        for k,v in st.items():
            for r in range(4):
                kk=tuple(k[x]+(r==x) for x in range(3))
                # n6+n8 <= 6 keeps only the relevant low-byte region (checked: optima use none)
                if kk[2]+(i+1-sum(kk))>6: continue
                a=np.zeros(W); d=row[r]
                if d>=0: a[d:]=v[:W-d]
                else: a[:d]=v[-d:]
                n[kk]=n.get(kk,0)+a
        st=n
    tot=np.zeros(W)
    for k,v in st.items():
        if fixed+sum(x*y for x,y in zip(k,b))+(28-sum(k))*b[3]<=CAP: tot+=v
    o=int(np.nonzero(tot)[0][0]); cum=np.cumsum(tot)
    out.append(dict(draw=s,opt_delta_kl=round((o-off)*BIN/1e6,6),**{f"maps_within_{x}":int(cum[o+int(x*1e6/BIN)]) for x in(0.0001,0.0003,0.0006)}))
table(out);write_csv("e_near_ties.csv",out)
