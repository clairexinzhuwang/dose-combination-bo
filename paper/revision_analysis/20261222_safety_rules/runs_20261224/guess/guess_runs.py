"""Prior guess of the efficacy surface. The design of the paper with one change: the efficacy model is fitted to the outcomes minus a
guessed surface g, and g is added back to its predictions (prior mean function = g + constant; nothing else changes).
Arms:  GP  g = the true efficacy surface            (correct guess)
       GM  g = minus the true efficacy surface      (inverted guess: ranks the pairs in the opposite order)
       GX  g = the true surface of the other patient group, sleep apnea only (severe <-> mild to moderate)
       G0  g = 0, through the same code path        (check: must reproduce the stored trials)
Seeds = replicate numbers of the stored trials (paired). usage: guess_runs.py test | pool NPROC LO HI ARMS NAMES(comma or MAIN/REST/ALL) [OUTDIR]"""
import os,sys,csv,time,glob
sys.dont_write_bytecode=True; os.environ.setdefault("NUMBA_CACHE_DIR",os.path.join(__import__("tempfile").gettempdir(),"numba_cache"))
from pathlib import Path
HERE=Path(__file__).resolve().parent; D=str(HERE.parents[1]/"design_fix_20261220"); sys.path.insert(0,D)
import numpy as np
import run_fix as RF, run_formal as FM, engine_split_v3 as V, engine_online_nb as NB
C,E=V.C,V.E; Base=C.Eff; CK=FM.CK; NOW=dict(g=None)
MAIN=["CB12-S12","CANCER","CB12-S4","OSA-severe","OSA-mild"]; REST=[n for n in RF.SET if n not in MAIN and n!="CB12-S9"]; OTHER={"OSA-severe":"OSA-mild","OSA-mild":"OSA-severe"}
class EffG(Base):
    def __init__(self,X,y,theta0=None):
        X=np.asarray(X,float); g=NOW["g"]; idx=np.argmin(((X[:,None,:]-E.G[None,:,:])**2).sum(2),1)
        assert np.allclose(E.G[idx],X)
        Base.__init__(self,X,np.asarray(y,float)-g[idx],theta0); self.mu=self.mu+g
def guess(n,arm):
    e=np.asarray(RF.SET[n][0]["e"],float)
    if arm=="GP": return e.copy()
    if arm=="GM": return -e
    if arm=="GX":
        o=np.asarray(RF.SET[OTHER[n]][0]["e"],float); assert np.allclose(np.array(RF.SET[n][0]["levels"]),np.array(RF.SET[OTHER[n]][0]["levels"])); return o.copy()
    if arm=="G0": return np.zeros_like(e)
    raise ValueError(arm)
def one(n,arm,rep):
    s,tau,td=RF.SET[n]; NB.NB_M[0]=FM.Mdef(s); NOW["g"]=guess(n,arm); C.Eff=EffG
    try: r=V.run_trial(s,CK,tau,rep,total=60,taud=td,elim=.95,**RF.VAR["fix85"])
    finally: C.Eff=Base
    T=set(s.get("targets") or [s["target"]]); ok=FM.RF.norm.cdf(np.asarray(s["h"],float))<=s["phi"]+1e-9 if hasattr(FM.RF,"norm") else None
    if ok is None:
        from scipy.stats import norm; ok=norm.cdf(np.asarray(s["h"],float))<=s["phi"]+1e-9
    al=[int(x) for x in r["alloc"].split() if int(x)>=0]; sel=int(r["selected"].split()[-1]); a=np.array(al)
    return dict(setting=n,arm=arm,replicate=rep,alloc=r["alloc"],selected=r["selected"],final=sel,correct=int(sel in T),toxic=int(sel>=0 and not ok[sel]),none=int(sel<0),
                treated=int(bool(T&set(al))),n_target=2*int(sum(x in T for x in al)),above=2*int((~ok[a]).sum()),events=r["events"],given_up=r["given_up"],stopped=r["stopped"])
def job(a):
    n,arm,lo,hi,out=a; p=Path(out)/f"{n}__{arm}__{lo:05d}.csv"
    if p.exists(): return p.name,0.
    t=time.time(); R=[one(n,arm,r) for r in range(lo,hi)]; tmp=p.with_suffix(".part")
    with open(tmp,"w",newline="") as fh: w=csv.DictWriter(fh,list(R[0]),lineterminator="\n"); w.writeheader(); w.writerows(R)
    os.replace(tmp,p); return p.name,time.time()-t
def stored_row(n,rep):
    for f in glob.glob(f"{D}/out_formal/{n}__{CK}__{RF.SET[n][1]:.4f}__fix85__0*.csv"):
        for r in csv.DictReader(open(f)):
            if int(r["replicate"])==rep: return r
if __name__=="__main__":
    if sys.argv[1]=="test":
        for n,reps in (("CB12-S12",(0,7,511)),("CANCER",(1,333)),("OSA-mild",(2,640)),("CB12-S6",(5,)),("OSA-severe",(9,))):
            for rep in reps:
                t=time.time(); a=one(n,"G0",rep); b=stored_row(n,rep); print(n,rep,"G0 same as stored:",a["alloc"]==b["alloc"] and a["selected"]==b["selected"],f"{time.time()-t:.2f}s",flush=True)
        for n in ("CB12-S6","OSA-mild"):
            for arm in ("GP","GM")+(("GX",) if n in OTHER else ()):
                t=time.time(); a=one(n,arm,123456); print(n,arm,"final",a["final"],"correct",a["correct"],"toxic",a["toxic"],"n_target",a["n_target"],"above",a["above"],f"{time.time()-t:.2f}s",a["alloc"][:60],flush=True)
    else:
        from multiprocessing import get_context
        os.nice(10); npr,lo,hi=int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); arms=sys.argv[5].split(","); N={"MAIN":MAIN,"REST":REST,"ALL":MAIN+REST}.get(sys.argv[6]) or sys.argv[6].split(",")
        out=sys.argv[7] if len(sys.argv)>7 else str(HERE/"out"); Path(out).mkdir(exist_ok=True); B=50
        J=[(n,arm,b,min(b+B,hi),out) for b in range(lo,hi,B) for n in N for arm in arms if arm!="GX" or n in OTHER]
        print(time.strftime("%F %T"),"blocks",len(J),flush=True); tot=0.
        with get_context("spawn").Pool(npr) as Pl:
            for i,(name,sec) in enumerate(Pl.imap_unordered(job,J,chunksize=1)):
                tot+=sec
                if i%20==0: print(time.strftime("%T"),i+1,"/",len(J),name,f"{sec:.0f}s","cpu-h",round(tot/3600,2),flush=True)
        print(time.strftime("%F %T"),"complete","cpu-h",round(tot/3600,2),flush=True)
