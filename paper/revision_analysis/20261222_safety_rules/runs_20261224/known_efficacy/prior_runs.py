"""Same efficacy prior. Arms Q1, Q2 (our design, efficacy prior of Comb-BOIN12), C0 (Comb-BOIN12 continuous, prior of our model). Seeds and everything else as stored.
usage: prior_runs.py test | pool NPROC"""
import sys,os,math,csv,time
W=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,W)
import oracle as O, numpy as np
from pathlib import Path
from scipy.stats import beta as Bt
C,V,E,NB,CC,RC=O.C,O.V,O.E,O.NB,O.CC,O.RC; Base=C.Eff; NOW=dict(c0=0.,tie=False)
class EffP(Base):                                                      # prior mean fixed at c0 on the outcome scale; tie=True: kernel variance = noise variance
    def _fit(self,th0):
        c=(NOW["c0"]-self.ybar)/self.ysd; tie=NOW["tie"]
        def full(t): return np.array([t[0],t[1],t[2] if tie else t[3],t[2],c])
        def f(t):
            th=full(t); v,g=self._negobj(th)
            if tie: var=math.exp(th[2]); v+=float(E._lgamma_pdf(var,*E.OS_PRIOR)); d=g[3]+g[2]+((E.OS_PRIOR[0]-1)-E.OS_PRIOR[1]*var); return v,np.array([g[0],g[1],d])   # the prior on the kernel variance is dropped, the variance is tied
            return v,np.array([g[0],g[1],g[3],g[2]])
        bd=[(-7,7),(-7,7),(math.log(E.NZ_MIN),12)]+([] if tie else [(-12,12)]); t0=[th0[0],th0[1],th0[3]]+([] if tie else [th0[2]]); lo,hi=np.array(bd).T; best=None
        for s0 in (np.clip(t0,lo,hi),np.array([math.log(1/3),math.log(1/3),0.]+([] if tie else [0.]))):
            r=E.minimize(f,s0,jac=True,method="L-BFGS-B",bounds=bd,options=dict(maxiter=200,ftol=1e-12,gtol=1e-8))
            if best is None or r.fun<best.fun: best=r
            if r.success: break
        self.refit=0; return full(best.x)
def cells_avg(n,y,x,hole,T,T0,ub,phi_e=.2,ce=.90):
    A,_=ORIG(n,y,x,hole,T,T0,ub,phi_e,ce); tr=n>0; q=x+CC.C.P00*(n-y-x); m=min(max(q[tr].sum()/n[tr].sum(),1e-3),1-1e-3); D=np.full(n.shape,np.nan)
    for i in range(n.shape[0]):
        for j in range(n.shape[1]): D[i,j]=Bt.sf(ub,2*m+(q[i,j] if tr[i,j] else 0.),2*(1-m)+(n[i,j]-q[i,j] if tr[i,j] else 0.))
    return A,D
ORIG=CC.cells
def one(n,arm,rep):
    s,tau,td=O.RF.SET[n]; lev=np.array(s["levels"]); T=set(s.get("targets") or [s["target"]]); ok=O.norm.cdf(np.asarray(s["h"],float))<=s["phi"]+1e-9
    if arm in("Q1","Q2"):
        NOW.update(c0=float(RC.F[n][2]),tie=arm=="Q2"); C.Eff=EffP; NB.NB_M[0]=O.FM.Mdef(s)
        try: r=V.run_trial(s,O.CK,tau,rep,total=60,taud=td,elim=.95,coh_all=True,rec_tau0=True,elim_start=.85)
        finally: C.Eff=Base
        al=[int(x) for x in r["alloc"].split() if int(x)>=0]; sel=int(r["selected"].split()[-1])
    else:
        s1,phi,c,b00,_=RC.F[n]; CC.cells=cells_avg if arm=="C0" else ORIG
        try: r=CC.trial(s1,phi,c,rep,RC.tab(n),"cont")
        finally: CC.cells=ORIG
        al=[int(x) for x in r["alloc"].split() if int(x)>=0]; sel=int(r["contour"].split()[-1])
    a=np.array(al); return dict(setting=n,arm=arm,replicate=rep,alloc=" ".join(map(str,al)),selected=sel,correct=int(sel in T),toxic=int(sel>=0 and not ok[sel]),treated=int(bool(T&set(al))),n_target=2*int(sum(x in T for x in al)),above=2*int((~ok[a]).sum()))
def job(a):
    n,arm,lo,hi=a; p=Path(W)/"out"/f"{n}__{arm}__{lo:04d}.csv"; p.parent.mkdir(exist_ok=True)
    if p.exists(): return p.name,0.,""
    t=time.time()
    try:
        R=[one(n,arm,r) for r in range(lo,hi)]; q=p.with_suffix(".part")
        with open(q,"w",newline="") as fh: w=csv.DictWriter(fh,list(R[0]),lineterminator="\n"); w.writeheader(); w.writerows(R)
        os.replace(q,p); return p.name,time.time()-t,O.RF.RS.R.guard()
    except Exception as ex: return p.name,time.time()-t,f"ERROR {type(ex).__name__}: {ex}"[:200]
FAR=["CB12-S1","CB12-S2","CB12-S6","CB12-S11","CB12-S14","CB12-S10","CB12-S18","CB12-S12","CB12-S7","CB12-S4","CANCER","OSA-severe","OSA-mild","CB12-S3","CB12-S8","CB12-S19","CB12-S5","CB12-S16","CB12-S17","CB12-S13","CB12-S15"]
if __name__=="__main__":
    if sys.argv[1]=="test":
        # the unpatched copy of Comb-BOIN12 must equal the stored trials; the tied fit must reach a stationary point
        import glob
        D=Path(__file__).resolve().parents[2]/"design_fix_20261220"/"out_cb12c"
        for n in ("CB12-S6","CANCER"):
            B={int(r["replicate"]):r for r in csv.DictReader(open(D/f"{n}__0000.csv"))}; print(n,"Comb-BOIN12 identical to the stored trials:",sum(one(n,"CC",i)["alloc"]==" ".join(x for x in B[i]["alloc"].split() if int(x)>=0) and one(n,"CC",i)["selected"]==int(B[i]["contour"].split()[-1]) for i in range(10)),"of 10")
            for arm in ("Q2","Q1","C0"):
                t=time.time(); R=[one(n,arm,i) for i in range(4)]; print(" ",arm,f"{(time.time()-t)/4:.2f}s",[(r["selected"],r["correct"],r["n_target"]) for r in R],R[0]["alloc"][:70],flush=True)
        s=O.setup("CB12-S6")[0]; NOW.update(c0=0.,tie=True); rng=np.random.default_rng(1); X=E.G[[0,0,1,1,5,5,6,6]]; Y=np.array([-1.,-.2,-.9,.1,-.7,.4,-.6,.2]); m=EffP(X,Y); print("prior mean on the outcome scale",m.ybar+m.ysd*m.c,"kernel variance / noise variance",m.var/m.nz,"untried far pair predicted",round(float(m.mu[15]),3),"now:",round(float(Base(X,Y).mu[15]),3))
        sys.exit()
    from multiprocessing import get_context
    os.nice(10); J=[(n,"Q2",b,b+50) for b in (0,) for n in FAR]+[(n,"C0",b,b+100) for b in (0,) for n in FAR]+[(n,"Q2",50,100) for n in FAR]+[(n,"C0",b,b+100) for b in (100,200) for n in FAR]+[(n,"Q1",0,50) for n in FAR]+[(n,"Q2",b,b+50) for b in (100,150) for n in FAR]+[(n,"Q1",50,100) for n in FAR]
    print(time.strftime("%F %T"),len(J),flush=True)
    with get_context("spawn").Pool(int(sys.argv[2])) as P:
        for name,sec,g in P.imap(job,J):
            print(time.strftime("%T"),name,f"{sec:.0f}s",g,flush=True)
            if g and not g.startswith("ERROR"): print("STOP",g); P.terminate(); break
    print("complete",flush=True)
