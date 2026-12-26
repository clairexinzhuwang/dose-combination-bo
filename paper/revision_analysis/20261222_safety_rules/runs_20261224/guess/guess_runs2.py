"""Further arms. Same engine, seeds and settings as guess_runs.py.
  LV  flat guess: the prior mean of efficacy is fixed at the response threshold of Comb-BOIN12 (what its uniform prior says of an untested pair), not estimated
  U1  the true surface moved one level up in both drugs   (g(i,j) = e(i-1,j-1); edge values repeated; a pair without a source keeps its own value)
  D1  the true surface moved one level down in both drugs (g(i,j) = e(i+1,j+1); same edge rule)
Every arm also stores the weight of the prior at one pair, noise variance / kernel variance (participants), at the first and the last fit.
usage: guess_runs2.py test | pool NPROC LO HI ARMS NAMES [OUTDIR]"""
import os,sys,csv,time,math
sys.dont_write_bytecode=True
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import numpy as np
import guess_runs as GR
RF,FM,V,NB,C,E,Base,CK=GR.RF,GR.FM,GR.V,GR.NB,GR.C,GR.E,GR.Base,GR.CK
sys.path.insert(0,str(HERE.parent/"known_efficacy"))
NOW=dict(g=None,c0=None,w=[])
class EffW(Base):                         # guess g (prior mean g + estimated constant), weight recorded
    def __init__(self,X,y,theta0=None):
        X=np.asarray(X,float); g=NOW["g"]; idx=np.argmin(((X[:,None,:]-E.G[None,:,:])**2).sum(2),1); assert np.allclose(E.G[idx],X)
        Base.__init__(self,X,np.asarray(y,float)-g[idx],theta0); self.mu=self.mu+g; NOW["w"].append(float(self.nz/self.var))
class EffL(Base):                         # prior mean fixed at c0 on the outcome scale (arm Q1 of prior_runs.py, tie off), weight recorded
    def _fit(self,th0):
        c=(NOW["c0"]-self.ybar)/self.ysd
        full=lambda t: np.array([t[0],t[1],t[3],t[2],c])
        def f(t):
            v,g=self._negobj(full(t)); return v,np.array([g[0],g[1],g[3],g[2]])
        bd=[(-7,7),(-7,7),(math.log(E.NZ_MIN),12),(-12,12)]; t0=[th0[0],th0[1],th0[3],th0[2]]; lo,hi=np.array(bd).T; best=None
        for s0 in (np.clip(t0,lo,hi),np.array([math.log(1/3),math.log(1/3),0.,0.])):
            r=E.minimize(f,s0,jac=True,method="L-BFGS-B",bounds=bd,options=dict(maxiter=200,ftol=1e-12,gtol=1e-8))
            if best is None or r.fun<best.fun: best=r
            if r.success: break
        self.refit=0; return full(best.x)
    def __init__(self,X,y,theta0=None):
        Base.__init__(self,X,y,theta0); NOW["w"].append(float(self.nz/self.var))
def moved(n,k):                           # k=+1: up (value of the pair one level lower in both drugs); k=-1: down
    s=RF.SET[n][0]; lev=[tuple(int(v) for v in x) for x in s["levels"]]; e=np.asarray(s["e"],float); ix={l:i for i,l in enumerate(lev)}
    I=max(a for a,_ in lev); J=max(b for _,b in lev); g=np.empty_like(e)
    for i,(a,b) in enumerate(lev):
        src=(min(max(a-k,0),I),min(max(b-k,0),J)); g[i]=e[ix[src]] if src in ix else e[i]
    return g
def thr(n):
    import oracle as O
    return float(O.RC.F[n][2])
def one(n,arm,rep):
    s,tau,td=RF.SET[n]; NB.NB_M[0]=FM.Mdef(s); NOW["w"]=[]
    if arm=="LV": NOW["c0"]=THR[n]; C.Eff=EffL
    else: NOW["g"]={"U1":lambda: moved(n,1),"D1":lambda: moved(n,-1),"GP":lambda: GR.guess(n,"GP"),"GM":lambda: GR.guess(n,"GM"),"GX":lambda: GR.guess(n,"GX"),"G0":lambda: GR.guess(n,"G0")}[arm](); C.Eff=EffW
    try: r=V.run_trial(s,CK,tau,rep,total=60,taud=td,elim=.95,**RF.VAR["fix85"])
    finally: C.Eff=Base
    from scipy.stats import norm
    T=set(s.get("targets") or [s["target"]]); ok=norm.cdf(np.asarray(s["h"],float))<=s["phi"]+1e-9
    al=[int(x) for x in r["alloc"].split() if int(x)>=0]; sel=int(r["selected"].split()[-1]); a=np.array(al)
    return dict(setting=n,arm=arm,replicate=rep,alloc=r["alloc"],selected=r["selected"],final=sel,correct=int(sel in T),toxic=int(sel>=0 and not ok[sel]),none=int(sel<0),
                treated=int(bool(T&set(al))),n_target=2*int(sum(x in T for x in al)),above=2*int((~ok[a]).sum()),events=r["events"],given_up=r["given_up"],stopped=r["stopped"],
                w_first=round(NOW["w"][0],4),w_last=round(NOW["w"][-1],4))
def job(a):
    n,arm,lo,hi,out=a; p=Path(out)/f"{n}__{arm}__{lo:05d}.csv"
    if p.exists(): return p.name,0.
    global THR
    t=time.time(); R=[one(n,arm,r) for r in range(lo,hi)]; tmp=p.with_suffix(".part")
    with open(tmp,"w",newline="") as fh: w=csv.DictWriter(fh,list(R[0]),lineterminator="\n"); w.writeheader(); w.writerows(R)
    os.replace(tmp,p); return p.name,time.time()-t
import oracle as _O
THR={n:float(_O.RC.F[n][2]) for n in RF.SET if n in _O.RC.F}
if __name__=="__main__":
    if sys.argv[1]=="test":
        import prior_runs as PR
        for n,rep in (("CB12-S1",900001),("OSA-mild",900002),("CANCER",900003)):
            a=one(n,"LV",rep); b=PR.one(n,"Q1",rep); print(n,"LV same as arm Q1 of prior_runs:",a["alloc"].split()==[x for x in a["alloc"].split()] and [int(x) for x in a["alloc"].split() if int(x)>=0]==[int(x) for x in b["alloc"].split()] and a["final"]==b["selected"],"threshold",THR[n],"w",a["w_first"],a["w_last"],flush=True)
        a=one("CB12-S12","G0",7); b=GR.stored_row("CB12-S12",7); print("G0 through EffW same as stored:",a["alloc"]==b["alloc"] and a["selected"]==b["selected"],"w",a["w_first"],a["w_last"])
        for n in ("CB12-S12","OSA-severe","CANCER"):
            s=RF.SET[n][0]; e=np.asarray(s["e"],float); print(n,"levels",len(s["levels"]),"\n  truth",np.round(e,1).tolist(),"\n  up   ",np.round(moved(n,1),1).tolist(),"\n  down ",np.round(moved(n,-1),1).tolist())
        from scipy.stats import norm
        print("best acceptable pair under each guess (index; * = a target):")
        for n in GR.MAIN+GR.REST:
            s=RF.SET[n][0]; T=set(s.get("targets") or [s["target"]]); ok=norm.cdf(np.asarray(s["h"],float))<=s["phi"]+1e-9; o=[]
            for lab,g in (("up",moved(n,1)),("down",moved(n,-1)))+((("other",GR.guess(n,"GX")),) if n in GR.OTHER else ()):
                j=int(np.argmax(np.where(ok,g,-np.inf))); o.append(f"{lab} {j}{'*' if j in T else ''}")
            print(" ",n,"target",sorted(T),"|"," ".join(o))
    else:
        from multiprocessing import get_context
        os.nice(10); npr,lo,hi=int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); arms=sys.argv[5].split(","); N={"MAIN":GR.MAIN,"REST":GR.REST,"ALL":GR.MAIN+GR.REST}.get(sys.argv[6]) or sys.argv[6].split(",")
        out=sys.argv[7] if len(sys.argv)>7 else str(HERE/"out"); Path(out).mkdir(exist_ok=True); B=50
        J=[(n,arm,b,min(b+B,hi),out) for b in range(lo,hi,B) for n in N for arm in arms if arm!="GX" or n in GR.OTHER]
        print(time.strftime("%F %T"),"blocks",len(J),flush=True); tot=0.
        with get_context("spawn").Pool(npr) as Pl:
            for i,(name,sec) in enumerate(Pl.imap_unordered(job,J,chunksize=1)):
                tot+=sec
                if i%40==0: print(time.strftime("%T"),i+1,"/",len(J),name,f"{sec:.0f}s","cpu-h",round(tot/3600,2),flush=True)
        print(time.strftime("%F %T"),"complete","cpu-h",round(tot/3600,2),flush=True)
