"""Reference runs with one endpoint known. Same seeds and outcomes as the stored trials, 60 participants.
usage: oracle.py NAME ARM LO HI -> out/{NAME}__{ARM}__{LO}.csv ; oracle.py test ; oracle.py check NAME[,NAME]
Efficacy known, the target is headed for by the shortest way (treat the target when admissible, else the admissible pair on the way that is nearest to it):
  Es   our toxicity rule (opening, staying, restriction after a DLT, elimination, final bar)
  El   toxicity rule of Comb-BOIN12 (dropped only at 95%, 85% at the start; no restriction after a DLT); final: its elimination and contour
Efficacy known, but used through our score (true means, no uncertainty):
  Vs   our score, our toxicity rule
Toxicity known (a pair is admissible when its true DLT probability is within the limit; one level at a time; no DLT-based rule), efficacy learned:
  Tk   our score and model
  Tc   the moves of Comb-BOIN12 (its desirability and futility rule with no DLT counted), final choice by our posterior mean
Nothing known:
  O1   our design, with the calibration of the opening rule applied at every level: own counts of each treated pair one level below
Checks of the program (must reproduce the stored trials): B0 = nothing known, our design; B1 = nothing known, moves of Comb-BOIN12 with its own toxicity rule"""
import os,sys
SP=__import__("tempfile").gettempdir(); os.environ["NUMBA_CACHE_DIR"]=SP+"/numba_cache"
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[k]="1"
sys.dont_write_bytecode=True; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","design_fix_20261220"))
import csv,math,time,types
from pathlib import Path
import numpy as np
from scipy.stats import norm, beta as Bt
import run_fix as RF, engine_split_v3 as V, engine_online_nb as NB, run_formal as FM, run_cb12c as RC
C=V.C; E=V.E; CC=RC.CC; CB=CC.C; CK="cKG-onlineNB-H100"
def setup(n):
    s,tau,td=RF.SET[n]; E.configure(s); NB.NB_M[0]=FM.Mdef(s); lev=np.array(s["levels"]); T=[t for t in (s.get("targets") or [s["target"]]) if t is not None and t>=0]
    return s,tau,td,lev,T
class KnownEff:                                                        # efficacy known: posterior mean = truth, no uncertainty
    def __init__(self,mu,nv): self.mu=mu.copy(); self.cov=np.zeros((len(mu),len(mu))); self.noise_var=nv; self.sd=np.full(len(mu),1e-12); self.theta=None; self.refit=0
class KnownTox:                                                        # toxicity known: P is 1 or 0 and never changes
    def __init__(self,ok,n): self.pf=ok.astype(float); self.n=n; self.ls=None; self.sd=np.zeros(len(ok))
    def look(self,j,cols): return np.array([1.,0.,0.]),np.tile(self.pf[cols],(3,1))
def contour(s,phi,n1,k1,tab):                                          # elimination and contour of Comb-BOIN12 on the final DLT counts (cb12c.py select and cells, toxicity parts only)
    lev=np.array(s["levels"]); I,J=lev.max(0)+1; hole=np.ones((I,J),bool); hole[lev[:,0],lev[:,1]]=False; D,Tb,Ef,T0,le,ld,ub=tab
    def m(v,t=float): M=np.zeros((I,J),t); M[lev[:,0],lev[:,1]]=v; return M
    n=m(n1,np.int64); y=m(k1,np.int64); A=~hole.copy()
    for j in range(I):
        for k in range(J):
            if n[j,k]>0 and not (T0 if j==0 and k==0 else Tb)[n[j,k],y[j,k]]: A[j:,k:]=False
    raw=(y+.05)/(n+.1)
    if hole.any(): raw[hole]=raw[~hole].min()
    iso=CB.biso(raw,n+.1); L=np.add.outer(np.arange(1,I+1),np.arange(1,J+1)); tr=n>0; d=np.where(tr,np.abs(iso+1e-5*L-phi),np.inf)
    cont=np.zeros((I,J),bool)
    for k in range(J):
        if tr[:,k].any(): cont[:min(j for j in range(I) if d[j,k]<=d[:,k].min()+1e-8)+1,k]=True
    ok=A&cont&tr; return ok[lev[:,0],lev[:,1]]
PN={}
def pnext(n,a,b,m,k):
    key=(n,int(a),int(b),int(m),int(k))
    if key not in PN: PN[key]=float(C.Tox([a],np.array([m]),np.array([k]),ls0=np.array([1/3,1/3]),fit=False).pf[b])
    return PN[key]
def run(n,arm,rep,total=60):
    s,tau,td,lev,T=setup(n); NG=E.NG; e,h,sf=np.asarray(s["e"],float),np.asarray(s["h"],float),float(s["sf"]); g=np.random.default_rng(rep).standard_normal(2*total).reshape(-1,2); phi=s["phi"]; true_ok=norm.cdf(h)<=phi+1e-9
    nn,kk=np.zeros(NG),np.zeros(NG); X,Y,al=[],[],[]; step=np.abs(lev[:,None]-lev[None]).sum(2)==1; up=(lev[:,None]<=lev[None]).all(2); ids=np.arange(NG); gone=np.zeros(NG,bool); th=ls=None
    lenient=arm=="El"; knownT=arm[0]=="T"; dist=np.array([min((abs(lev[t]-lev[j]).sum() if (lev[j]<=lev[t]).all() else 99) for t in T) if T else 99 for j in ids])
    def treat(j):
        i=len(Y); ev=int((g[i:i+2,1]>-h[j]).sum()); X.extend([E.G[j]]*2); Y.extend(e[j]+sf*g[i:i+2,0]); nn[j]+=2; kk[j]+=ev; al.append(int(j)); return ev
    last=[j for j in s["start"] if treat(j)]; pick=-1; u=np.random.default_rng([20261217,rep]).random(total); _,_,c,b00,_=RC.F[n]; tab=RC.tab(n)
    while True:
        ex=nn>0; at=np.flatnonzero(ex); needE=arm in("Tk","B0","O1") or (arm in("Tc","B1") and len(Y)>=total)
        if needE: eff=C.Eff(np.array(X),np.array(Y),theta0=th); th=eff.theta
        else: eff=KnownEff(e,sf*sf)
        if knownT: tox=KnownTox(true_ok,nn.copy())
        else:
            tox=C.Tox(at,nn[at],kk[at],ls0=ls); ls=tox.ls
            for j in np.flatnonzero(ex&(nn>=3)&(1-tox.pf>=.95)): gone|=up[j]
            for j in s["start"]:
                if ex[j] and nn[j]>=3 and 1-tox.pf[j]>=.85 and not gone[j]: gone|=up[j]
        live=ex&~gone
        if arm!="B1" and not live.any(): pick=-1; break
        if arm=="B1" and len(Y)>=total: break
        if len(Y)>=total:
            if knownT: ok=live&true_ok
            elif lenient: ok=live&contour(s,phi,nn,kk,tab)
            else: ok=live&(tox.pf>=tau)
            pick=int(np.argmax(np.where(ok,eff.mu,-np.inf))) if ok.any() else -1; break
        if arm in("Tc","B1"):                                          # moves of Comb-BOIN12 with no DLT counted (B1: with its own DLT counts and rule)
            I,J=lev.max(0)+1; hole=np.ones((I,J),bool); idx=np.full((I,J),-1); hole[lev[:,0],lev[:,1]]=False; idx[lev[:,0],lev[:,1]]=ids
            def m(v,t=float): M=np.zeros((I,J),t); M[lev[:,0],lev[:,1]]=v; return M
            y_=np.array(Y); p_=np.repeat(al,2); N=m(nn,np.int64); S1=m(np.bincount(p_,weights=y_,minlength=NG)); S2=m(np.bincount(p_,weights=y_*y_,minlength=NG)); tr=N>0; df=N[tr].sum()-tr.sum(); ss=(S2[tr]-S1[tr]**2/N[tr]).sum(); sd=math.sqrt(max(ss,0.)/df) if df>0 else sf
            x=np.zeros((I,J)); x[tr]=N[tr]*norm.cdf((S1[tr]/N[tr]-c)/max(sd,1e-12))
            if arm=="B1": Z=m(kk,np.int64); A,Dc=CC.cells(N,Z,x,hole,tab[1],tab[3],tab[6])
            else: Z=np.zeros((I,J),np.int64); A,Dc=CC.cells(N,Z,x,hole,np.ones_like(tab[1],bool),np.ones_like(tab[3],bool),tab[6]); A=A&(m(true_ok.astype(float))>0)
            q=CC.step(*map(int,lev[al[-1]]),N,Z,A,Dc,tab[4],tab[5],6,u[len(Y)//2])
            if q<0: pick=-1; break
            last=[]; treat(int(idx.flat[q])); continue
        open_=ex|((step&up)[ex].any(0))
        for j in s["start"]: open_[j]=True
        if knownT: adm=open_&true_ok
        else:
            coh=np.ones(NG,bool)
            if not lenient:
                for j in last: coh&=~(up[j]&(ids!=j))
            bar=.05 if lenient else np.where(ex,td,tau); adm=open_&coh&~gone&(tox.pf>=bar)
            if arm=="O1":                                              # the paper's calibration at every level: own counts of each treated pair one level below
                for b in np.flatnonzero(open_&~ex&coh&~gone): adm[b]=all(pnext(n,a,b,nn[a],kk[a])>=tau for a in np.flatnonzero(step[:,b]&up[:,b]&ex))
            if not lenient:
                for j in np.flatnonzero(adm&ex): adm[j]=V.own_pf(s,nn[j],kk[j])>=td
        if not adm.any():
            fb=live&coh if (live&coh).any() else live; j=C.top(tox.pf,fb,C.PFTIE)
        elif arm in("Es","El"):
            d=np.where(adm,dist,999); b=np.flatnonzero(d==d.min()); j=int(b[np.argmax(tox.pf[b])])
        else: j=C.top(C.scores(CK,eff,tox,tau,live,adm),adm,1e-9*math.sqrt(eff.noise_var))
        last=[j] if treat(j) else []
    return dict(setting=n,arm=arm,replicate=rep,alloc=" ".join(map(str,al)),selected=pick,correct=int(pick in T),toxic=int(pick>=0 and not true_ok[pick]),treated=int(nn[T].sum()>0),n_target=int(nn[T].sum()),above=int(nn[~true_ok].sum()),events=int(kk.sum()))
if __name__=="__main__":
    W=Path(__file__).resolve().parent
    if sys.argv[1]=="check":
        import glob
        D=Path(__file__).resolve().parents[2]/"design_fix_20261220"; names=sys.argv[2].split(",")
        for n in names:
            tau=RF.SET[n][1]; A={}; B={}
            for f in glob.glob(str(D/f"out_formal/{n}__{CK}__{tau:.4f}__fix85__0000.csv")):
                for r in csv.DictReader(open(f)): A[int(r["replicate"])]=r
            for f in glob.glob(str(D/f"out_cb12c/{n}__0000.csv")):
                for r in csv.DictReader(open(f)): B[int(r["replicate"])]=r
            q=lambda t:" ".join(x for x in t.split() if int(x)>=0); a=b=0
            for i in range(12):
                x=run(n,"B0",i); a+=(q(A[i]["alloc"])==x["alloc"]) and int(A[i]["selected"].split()[-1])==x["selected"]; y=run(n,"B1",i); b+=q(B[i]["alloc"])==y["alloc"]
            print(n,"our design: allocation and recommendation identical to the stored trial in",a,"of 12; Comb-BOIN12: allocation identical in",b,"of 12",flush=True)
        sys.exit()
    if sys.argv[1]=="test":
        for n in ("CB12-S12","CB12-S6"):
            for arm in ("Es","El","Vs","Tk","Tc"):
                t=time.time(); R=[run(n,arm,r) for r in range(3)]; print(n,arm,f"{(time.time()-t)/3:.2f}s/trial",[(r["selected"],r["correct"],r["n_target"]) for r in R],R[0]["alloc"][:60],flush=True)
        sys.exit()
    n,arm,lo,hi=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); out=W/"out"/f"{n}__{arm}__{lo:04d}.csv"; out.parent.mkdir(exist_ok=True)
    if out.exists(): sys.exit()
    t0=time.time(); R=[run(n,arm,r) for r in range(lo,hi)]; tmp=out.with_suffix(".part")
    with open(tmp,"w",newline="") as fh: w=csv.DictWriter(fh,list(R[0]),lineterminator="\n"); w.writeheader(); w.writerows(R)
    os.replace(tmp,out); print(out.name,len(R),f"{time.time()-t0:.0f}s correct {100*np.mean([r['correct'] for r in R]):.1f}",flush=True)
