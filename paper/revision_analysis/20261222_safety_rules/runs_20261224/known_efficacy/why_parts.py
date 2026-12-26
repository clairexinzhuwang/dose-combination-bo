"""At every look of our stored trials (replayed) at which the target had not been treated and an untried pair on the way to it was admissible but NOT chosen: change one part of the score at a time and see whether an untried pair on the way would then have been chosen. The admissible set (toxicity rule) is untouched. No new outcome.
A  no toxicity probability inside the score (P = 1 for every pair)
B  no regression to the mean: an untried pair is predicted as good as the best treated pair (its uncertainty untouched)
C  look-ahead over all remaining cohorts at the pair instead of one (value per cohort, best block length)
D  maximum of the look-ahead over all pairs that are not eliminated, treated or not
F  H infinite (look-ahead alone)
G  M at a 50% response rate instead of 20%
E  efficacy known (true means)
usage: why_parts.py NAME LO HI"""
import sys,os,math,csv,types
W=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,W)
import oracle as O, numpy as np
C,V,E,NB=O.C,O.V,O.E,O.NB; PROD=NB.R.product
class T1:                                                              # toxicity ignored inside the score
    def __init__(s,tox): s.n=tox.n; s.pf=np.ones(len(tox.pf)); s.ls=tox.ls; s.sd=getattr(tox,"sd",None)
    def look(s,j,cols): return np.array([1.,0.,0.]),np.ones((3,len(cols)))
def left(tox): return NB.O.left(tox)
def sc(eff,tox,live,adm,M,H=100.,noise=None,ex=None):
    e2=types.SimpleNamespace(mu=eff.mu-M,cov=eff.cov,noise_var=eff.noise_var if noise is None else noise); k=PROD(e2,tox,live if ex is None else ex,adm)
    return k if H is None else e2.mu*tox.pf+(left(tox)+H/2)*k
def go(n,rep,rows,total=60):
    s,tau,td,lev,T=O.setup(n); NG=E.NG; M=NB.NB_M[0]; e,h,sf=np.asarray(s["e"],float),np.asarray(s["h"],float),float(s["sf"]); g=np.random.default_rng(rep).standard_normal(2*total).reshape(-1,2); nn,kk=np.zeros(NG),np.zeros(NG); X,Y=[],[]; step=np.abs(lev[:,None]-lev[None]).sum(2)==1; up=(lev[:,None]<=lev[None]).all(2); ids=np.arange(NG); gone=np.zeros(NG,bool); th=ls=None
    way=np.array([any((lev[j]<=lev[t]).all() for t in T) for j in ids])
    def treat(j):
        i=len(Y); ev=int((g[i:i+2,1]>-h[j]).sum()); X.extend([E.G[j]]*2); Y.extend(e[j]+sf*g[i:i+2,0]); nn[j]+=2; kk[j]+=ev; return ev
    last=[j for j in s["start"] if treat(j)]
    while len(Y)<total and not nn[T].sum():
        ex=nn>0; at=np.flatnonzero(ex); eff=C.Eff(np.array(X),np.array(Y),theta0=th); th=eff.theta; tox=C.Tox(at,nn[at],kk[at],ls0=ls); ls=tox.ls
        for j in np.flatnonzero(ex&(nn>=3)&(1-tox.pf>=.95)): gone|=up[j]
        for j in s["start"]:
            if ex[j] and nn[j]>=3 and 1-tox.pf[j]>=.85 and not gone[j]: gone|=up[j]
        live=ex&~gone
        if not live.any(): return
        open_=ex|((step&up)[ex].any(0))
        for j in s["start"]: open_[j]=True
        coh=np.ones(NG,bool)
        for j in last: coh&=~(up[j]&(ids!=j))
        adm=open_&coh&~gone&(tox.pf>=np.where(ex,td,tau))
        for j in np.flatnonzero(adm&ex): adm[j]=V.own_pf(s,nn[j],kk[j])>=td
        if not adm.any(): fb=live&coh if (live&coh).any() else live; j=C.top(tox.pf,fb,C.PFTIE)
        else:
            z=C.scores(O.CK,eff,tox,tau,live,adm); tol=1e-9*math.sqrt(eff.noise_var); j=C.top(z,adm,tol); d=adm&~ex&way
            if d.any() and not d[j]:
                top=lambda q:int(d[C.top(q,adm,tol)]); best=eff.mu[live].max(); eB=types.SimpleNamespace(mu=np.where(ex,eff.mu,np.maximum(eff.mu,best)),cov=eff.cov,noise_var=eff.noise_var); L=int(left(tox))
                r=dict(setting=n,replicate=rep,N=len(Y),base=top(sc(eff,tox,live,adm,M)))
                r["A"]=top(sc(eff,T1(tox),live,adm,M)); r["B"]=top(sc(eB,tox,live,adm,M))
                imm=(eff.mu-M)*tox.pf; w=L+50.; q=np.full(NG,-np.inf)
                for m in sorted({1,2,3,5,8,L+1}):
                    if m<=L+1: q=np.maximum(q,imm+(w-m+1)*sc(eff,tox,live,adm,M,H=None,noise=eff.noise_var/m)/m)
                r["C"]=top(q); r["D"]=top(sc(eff,tox,live,adm,M,ex=~gone)); r["F"]=top(sc(eff,tox,live,adm,M,H=None)); r["G"]=top(sc(eff,tox,live,adm,0.)) if M<0 else ""
                eT=types.SimpleNamespace(mu=e.copy(),cov=np.eye(NG)*1e-18,noise_var=eff.noise_var); r["E"]=top(sc(eT,tox,live,adm,M))
                r["AB"]=top(sc(eB,T1(tox),live,adm,M)); rows.append(r)
        last=[j] if treat(j) else []
if __name__=="__main__":
    n,lo,hi=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); rows=[]; os.nice(10)
    for r in range(lo,hi): go(n,r,rows)
    p=f"{W}/parts_{n}_{lo:04d}.csv"; w=csv.DictWriter(open(p,"w",newline=""),list(rows[0])); w.writeheader(); w.writerows(rows)
    for lab,q in (("all looks",rows),("after 20 participants",[r for r in rows if r["N"]>20])):
        if q: print(n,lab,len(q),"not taken; share that would step up when: "+"; ".join(f"{k} {100*np.mean([float(r[k]) for r in q]):.0f}%" for k in ("base","A","B","AB","C","D","F","G","E") if q[0][k]!=""),flush=True)
