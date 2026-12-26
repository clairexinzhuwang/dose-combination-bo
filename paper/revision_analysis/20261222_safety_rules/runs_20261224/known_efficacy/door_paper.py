"""Replay of stored cKG trials (no new outcome): decisions before the target was treated. For each decision: open = an untested pair on the way to the target (at or below it in both drugs) was admissible; taken = such a pair was chosen; if open and not taken: lower = the best of them (by score) had a lower posterior mean efficacy than the pair chosen; A = chosen instead when P is set to 1 in the score; B = chosen instead when an untested pair is predicted as good as the best treated pair.
usage: door_paper.py pool NPROC  (blocks of 50 trials, files out_door/NAME__LO.csv) ; door_paper.py read"""
import sys,os,math,csv,types,time,glob
W=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,W)
import why_parts as Y0, numpy as np
from pathlib import Path
O=Y0.O; C,V,E,NB=Y0.C,Y0.V,Y0.E,Y0.NB
def go(n,rec,rows,total=60):
    rep=int(rec["replicate"]); stored=[int(x) for x in rec["alloc"].split() if int(x)>=0]
    s,tau,td,lev,T=O.setup(n); NG=E.NG; M=NB.NB_M[0]; e,h,sf=np.asarray(s["e"],float),np.asarray(s["h"],float),float(s["sf"]); g=np.random.default_rng(rep).standard_normal(2*total).reshape(-1,2); nn,kk=np.zeros(NG),np.zeros(NG); X,Y=[],[]; step=np.abs(lev[:,None]-lev[None]).sum(2)==1; up=(lev[:,None]<=lev[None]).all(2); ids=np.arange(NG); gone=np.zeros(NG,bool); th=ls=None; seq=[]
    way=np.array([any((lev[j]<=lev[t]).all() for t in T) for j in ids])
    def treat(j):
        i=len(Y); ev=int((g[i:i+2,1]>-h[j]).sum()); X.extend([E.G[j]]*2); Y.extend(e[j]+sf*g[i:i+2,0]); nn[j]+=2; kk[j]+=ev; seq.append(int(j)); return ev
    last=[j for j in s["start"] if treat(j)]
    while len(Y)<total and not nn[T].sum():
        ex=nn>0; at=np.flatnonzero(ex); eff=C.Eff(np.array(X),np.array(Y),theta0=th); th=eff.theta; tox=C.Tox(at,nn[at],kk[at],ls0=ls); ls=tox.ls
        for j in np.flatnonzero(ex&(nn>=3)&(1-tox.pf>=.95)): gone|=up[j]
        for j in s["start"]:
            if ex[j] and nn[j]>=3 and 1-tox.pf[j]>=.85 and not gone[j]: gone|=up[j]
        live=ex&~gone
        if not live.any(): break
        open_=ex|((step&up)[ex].any(0))
        for j in s["start"]: open_[j]=True
        coh=np.ones(NG,bool)
        for j in last: coh&=~(up[j]&(ids!=j))
        adm=open_&coh&~gone&(tox.pf>=np.where(ex,td,tau))
        for j in np.flatnonzero(adm&ex): adm[j]=V.own_pf(s,nn[j],kk[j])>=td
        r=dict(setting=n,replicate=rep,N=len(Y),open=0,taken=0,lower="",A="",B="")
        if not adm.any(): fb=live&coh if (live&coh).any() else live; j=C.top(tox.pf,fb,C.PFTIE)
        else:
            z=C.scores(O.CK,eff,tox,tau,live,adm); tol=1e-9*math.sqrt(eff.noise_var); j=C.top(z,adm,tol); d=adm&~ex&way
            if d.any():
                r["open"]=1; r["taken"]=int(d[j])
                if not d[j]:
                    b=max(np.flatnonzero(d),key=lambda i:z[i]); best=eff.mu[live].max(); eB=types.SimpleNamespace(mu=np.where(ex,eff.mu,np.maximum(eff.mu,best)),cov=eff.cov,noise_var=eff.noise_var); top=lambda q:int(d[C.top(q,adm,tol)])
                    r["lower"]=int(eff.mu[b]<eff.mu[j]); r["A"]=top(Y0.sc(eff,Y0.T1(tox),live,adm,M)); r["B"]=top(Y0.sc(eB,tox,live,adm,M))
        rows.append(r); last=[j] if treat(j) else []
    assert seq==stored[:len(seq)],(n,rep,seq,stored)
def job(a):
    n,lo,hi=a; p=Path(W)/"out_door"/f"{n}__{lo:04d}.csv"; p.parent.mkdir(exist_ok=True); t=time.time()
    if p.exists(): return p.name,0.
    F=glob.glob(f"{O.RF.S if hasattr(O.RF,'S') else os.path.join(W,'..','..','design_fix_20261220')}/out_formal/{n}__{O.CK}__{O.RF.SET[n][1]:.4f}__fix85__0*.csv"); D={int(r["replicate"]):r for f in F for r in csv.DictReader(open(f))}; rows=[]
    for i in range(lo,hi): go(n,D[i],rows)
    q=p.with_suffix(".part")
    with open(q,"w",newline="") as fh: w=csv.DictWriter(fh,list(rows[0]),lineterminator="\n"); w.writeheader(); w.writerows(rows)
    os.replace(q,p); return p.name,time.time()-t
K=["CB12-S1","CB12-S2","CB12-S6","CB12-S10","CB12-S11","CB12-S14","CB12-S18","CB12-S12","CB12-S8","CB12-S19","CB12-S3","CB12-S7","CB12-S4","CANCER","OSA-severe"]
if __name__=="__main__":
    if sys.argv[1]=="pool":
        from multiprocessing import get_context
        os.nice(10); J=[(n,b,b+50) for b in (0,50,100,150) for n in K[:7]]+[(n,b,b+50) for b in (0,50) for n in K[7:]]
        with get_context("spawn").Pool(int(sys.argv[2])) as P:
            for name,sec in P.imap(job,J): print(time.strftime("%T"),name,f"{sec:.0f}s",flush=True)
        print("complete",flush=True)
    else:
        for n in K:
            R=[r for f in sorted(glob.glob(f"{W}/out_door/{n}__*.csv")) for r in csv.DictReader(open(f))]
            if not R: continue
            G=sorted({int(r["replicate"]) for r in R}); f=lambda c:[r for r in R if c(r)]; o=f(lambda r:r["open"]=="1"); d=[r for r in o if r["taken"]=="0"]
            def ratio(num,den):   # ratio of totals with a cluster (trial) SE
                a=np.array([sum(num(r) for r in R if int(r["replicate"])==i) for i in G],float); b=np.array([sum(den(r) for r in R if int(r["replicate"])==i) for i in G],float); q=a.sum()/b.sum(); return 100*q,100*np.sqrt(((a-q*b)**2).sum())/b.sum()
            c=lambda k:sum(r[k]=="1" for r in d)
            x,sx=ratio(lambda r:r["open"]=="1",lambda r:1); y,sy=ratio(lambda r:r["taken"]=="1",lambda r:r["open"]=="1"); l,sl=ratio(lambda r:r["lower"]=="1",lambda r:r["lower"]!=""); A,sA=ratio(lambda r:r["A"]=="1",lambda r:r["A"]!=""); B,sB=ratio(lambda r:r["B"]=="1",lambda r:r["B"]!="")
            print(f"{n:10s} trials {len(G)}, decisions before the target {len(R)}: open {x:.0f}% ({sx:.0f}), taken when open {y:.0f}% ({sy:.0f}); not taken {len(d)}: lower posterior mean {l:.0f}% ({sl:.0f}); taken with P = 1 {A:.0f}% ({sA:.0f}); with the untested pair predicted as good as the best treated {B:.0f}% ({sB:.0f})")
