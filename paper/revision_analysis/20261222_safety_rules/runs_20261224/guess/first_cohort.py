"""What happened at the first cohort treated at a target, for cKG without a guess (none), cKG with the true surface (GP) and Comb-BOIN12 with
continuous efficacy (CB), same replicates. Class of a trial: R = target never treated; 0, 1, 2 = DLTs in the first cohort at a target.
Correct selection = sum over classes of share x correct selection in the class (checked here against the direct count).
DLTs are rebuilt from the latent variables of the trial (seed = replicate); for every GP trial the rebuilt total is checked against the stored count.
usage: first_cohort.py LO HI -> FIRST_{LO}_{HI}.csv (percentages; d_* = differences; se by the binomial formula, classes as independent samples)"""
import sys, glob, csv, math
import numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent; W=str(HERE.parent/"known_efficacy"); sys.dont_write_bytecode=True; sys.path.insert(0,W)
import oracle as O
S=str(HERE.parents[1]/"design_fix_20261220")+"/"; csv.field_size_limit(10**8)
ORDER=["CB12-S12","CANCER","CB12-S4","OSA-severe","OSA-mild","CB12-S19","CB12-S8","CB12-S10","CB12-S11","CB12-S1","CB12-S2","CB12-S18","CB12-S6","CB12-S14","CB12-S13","CB12-S15","CB12-S3","CB12-S7","CB12-S16","CB12-S17","CB12-S5"]
lo,hi=int(sys.argv[1]),int(sys.argv[2]); N=hi-lo; out=[]; bad=0
for n in ORDER:
    s,tau,td,lev,T=O.setup(n); h=np.asarray(s["h"]); D={}
    P={"none":([S+f"out_formal/{n}__{O.CK}__{tau:.4f}__fix85__0*.csv",S+f"out_rep5k/{n}__{O.CK}__*__fix85__*.csv"],"selected"),
       "GP":([str(HERE/"out"/f"{n}__GP__*.csv")],"selected"),
       "CB":([S+f"out_cb12c/{n}__0*.csv",S+f"out_rep5k/{n}__CB12-cont__*__fix85__*.csv"],"contour")}
    for a,(pats,col) in P.items():
        w=np.zeros(4); q=np.zeros(4); seen=set(); direct=0
        for p in pats:
            for f in glob.glob(p):
                for r in csv.DictReader(open(f)):
                    i=int(r["replicate"])
                    if not lo<=i<hi or i in seen: continue
                    seen.add(i); al=[int(x) for x in r["alloc"].split() if int(x)>=0]; t=next((k for k,x in enumerate(al) if x in T),None); ok=int(r[col].split()[-1]) in T
                    g=np.random.default_rng(i).standard_normal(120).reshape(-1,2)
                    if a=="GP": bad+=(sum(int((g[2*k:2*k+2,1]>-h[x]).sum()) for k,x in enumerate(al))!=int(r["events"]))
                    c=3 if t is None else int((g[2*t:2*t+2,1]>-h[al[t]]).sum()); assert not (c==3 and ok)
                    w[c]+=1; q[c]+=ok; direct+=ok
        if len(seen)!=N: D=None; break
        assert abs(q.sum()-direct)<1e-9; D[a]=(w.copy(),q.copy())
    if D is None: continue
    pc=lambda a,c: 100*D[a][1][c]/D[a][0][c] if D[a][0][c] else float("nan")
    sep=lambda a,c: 100*math.sqrt(max(D[a][1][c]/D[a][0][c]*(1-D[a][1][c]/D[a][0][c]),0)/D[a][0][c]) if D[a][0][c] else float("nan")
    for a in ("none","GP","CB"):
        w,q=D[a]; r=dict(setting=n,arm=a,lo=lo,hi=hi,correct=round(100*q.sum()/N,4),never=round(100*w[3]/N,4))
        for c in range(3): r[f"share{c}"]=round(100*w[c]/N,4); r[f"correct{c}"]=round(pc(a,c),4)
        if a!="CB":
            r["d_never"]=round(100*(w[3]-D["CB"][0][3])/N,4)                                    # this arm minus Comb-BOIN12: trials without the target
            for c in (0,1): r[f"d_correct{c}"]=round(pc(a,c)-pc("CB",c),4); r[f"se_correct{c}"]=round(math.hypot(sep(a,c),sep("CB",c)),4)
            wb,qb=D["CB"]; qa=lambda A,c: A[1][c]/A[0][c] if A[0][c] else 0.
            r["gap_reach"]=round(100*sum((wb[c]-w[c])/N*qa(D[a],c) for c in range(3)),4)       # Comb-BOIN12 minus this arm, split exactly
            for c in range(3): r[f"gap_after{c}"]=round(100*wb[c]/N*(qa(D["CB"],c)-qa(D[a],c)),4)
            assert abs(r["gap_reach"]+sum(r[f"gap_after{c}"] for c in range(3))-100*(qb.sum()-q.sum())/N)<1e-3
        out.append(r)
keys=sorted({k for r in out for k in r}); csv.DictWriter(open(HERE/f"FIRST_{lo}_{hi}.csv","w",newline=""),keys).writeheader()
with open(HERE/f"FIRST_{lo}_{hi}.csv","a",newline="") as f: csv.DictWriter(f,keys).writerows(out)
print(f"FIRST_{lo}_{hi}.csv: {len(out)//3} scenarios | GP trials whose rebuilt DLT count differs from the stored count: {bad}")
