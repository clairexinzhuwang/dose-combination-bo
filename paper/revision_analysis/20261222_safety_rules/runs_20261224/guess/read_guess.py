"""Reader for the guess arms. Levels of each arm and paired differences from the stored trials of the proposed design (none) and of Comb-BOIN12 with
continuous efficacy and the contour, same replicates. usage: read_guess.py [LO HI] -> prints and writes GUESS_{LO}_{HI}.csv"""
import os,sys,csv,glob,math
sys.dont_write_bytecode=True; os.environ.setdefault("NUMBA_CACHE_DIR",os.path.join(__import__("tempfile").gettempdir(),"numba_cache"))
from pathlib import Path
HERE=Path(__file__).resolve().parent; D=str(HERE.parents[1]/"design_fix_20261220"); sys.path.insert(0,D)
import numpy as np; from scipy.stats import norm
import run_fix as RF
ARMS=("LV","GP","U1","D1","GX","GM"); WT={}
CK="cKG-onlineNB-H100"; K=("correct","toxic","treated","n_target","above"); SC=(100,100,100,1,1)
ORDER=["CB12-S12","CANCER","CB12-S4","OSA-severe","OSA-mild","CB12-S19","CB12-S8","CB12-S10","CB12-S11","CB12-S1","CB12-S2","CB12-S18","CB12-S6","CB12-S14","CB12-S13","CB12-S15","CB12-S3","CB12-S7","CB12-S16","CB12-S17","CB12-S5"]
def truth(n):
    s=RF.SET[n][0]; T=set(s.get("targets") or [s["target"]]); ok=norm.cdf(np.asarray(s["h"],float))<=s["phi"]+1e-9; return s,T,ok
def row(al,sel,T,ok):
    a=np.array(al,int); return [100.*(sel in T),100.*(sel>=0 and not ok[sel]),100.*bool(T&set(al)),2.*sum(x in T for x in al),2.*float((~ok[a]).sum())]
def stored(n,cb):
    s,T,ok=truth(n); tau=RF.SET[n][1]; R={}
    pats=[f"{D}/out_cb12c/{n}__0*.csv",f"{D}/out_rep5k/{n}__CB12-cont__*__fix85__*.csv"] if cb else [f"{D}/out_formal/{n}__{CK}__{tau:.4f}__fix85__0*.csv",f"{D}/out_rep5k/{n}__{CK}__*__fix85__*.csv"]
    for p in pats:
        for f in glob.glob(p):
            for r in csv.DictReader(open(f)):
                i=int(r["replicate"]); al=[int(x) for x in r["alloc"].split() if int(x)>=0]; sel=int((r["contour"] if cb else r["selected"]).split()[-1])
                assert i not in R or R[i]==row(al,sel,T,ok),(n,cb,i); R[i]=row(al,sel,T,ok)
    return R
def arm(n,a):
    s,T,ok=truth(n); R={}
    for f in glob.glob(str(HERE/"out"/f"{n}__{a}__*.csv")):
        for r in csv.DictReader(open(f)):
            i=int(r["replicate"]); al=[int(x) for x in r["alloc"].split() if int(x)>=0]; sel=int(r["selected"].split()[-1]); assert i not in R; R[i]=row(al,sel,T,ok)
            if "w_last" in r: WT.setdefault((n,a),{})[i]=(float(r["w_first"]),float(r["w_last"]))
            assert int(r["correct"])==int(sel in T) and int(r["final"])==sel
    return R
if __name__=="__main__":
    lo,hi=(int(sys.argv[1]),int(sys.argv[2])) if len(sys.argv)>2 else (0,1000); ids=list(range(lo,hi)); out=[]
    for n in ORDER:
        A={a:arm(n,a) for a in ARMS}; A={a:v for a,v in A.items() if all(i in v for i in ids)}
        if not A: continue
        N0,CB=stored(n,False),stored(n,True)
        if not all(i in N0 and i in CB for i in ids): print(n,"stored trials missing for the range"); continue
        m=lambda R: np.array([R[i] for i in ids]); n0,cb=m(N0),m(CB); se=lambda x: x.std(0,ddof=1)/math.sqrt(len(ids))
        print(f"\n{n}  trials {lo}-{hi-1}   correct | toxic | target treated | at target | above")
        for lab,v in (("none (cKG)",n0),("Comb-BOIN12 cont.",cb)):
            print(f"  {lab:18s} "+" | ".join(f"{x:5.1f}" for x in v.mean(0))); out.append(dict(setting=n,arm=lab,lo=lo,hi=hi,n=len(ids),**{k:round(float(x),4) for k,x in zip(K,v.mean(0))}))
        for a,R in A.items():
            v=m(R); d0,dc=v-n0,v-cb
            print(f"  {a:18s} "+" | ".join(f"{x:5.1f}" for x in v.mean(0))+"   minus none: "+" ".join(f"{x:+5.1f}({s:.1f})" for x,s in zip(d0.mean(0),se(d0)))+"   minus CB: "+" ".join(f"{x:+5.1f}({s:.1f})" for x,s in zip(dc.mean(0),se(dc))))
            o=dict(setting=n,arm=a,lo=lo,hi=hi,n=len(ids),**{k:round(float(x),4) for k,x in zip(K,v.mean(0))})
            for k,x,s,y,t in zip(K,d0.mean(0),se(d0),dc.mean(0),se(dc)): o.update({f"d_none_{k}":round(float(x),4),f"se_none_{k}":round(float(s),4),f"d_cb_{k}":round(float(y),4),f"se_cb_{k}":round(float(t),4)})
            w=WT.get((n,a))
            if w and all(i in w for i in ids):
                ww=np.array([w[i] for i in ids]); o.update(w_first_median=round(float(np.median(ww[:,0])),2),w_last_median=round(float(np.median(ww[:,1])),2),w_last_q10=round(float(np.quantile(ww[:,1],.1)),2),w_last_q90=round(float(np.quantile(ww[:,1],.9)),2))
            out.append(o)
    if out:
        F=sorted({k for o in out for k in o},key=lambda k:(k not in("setting","arm","lo","hi","n")+K,k))
        with open(HERE/f"GUESS_{lo}_{hi}.csv","w",newline="") as fh: w=csv.DictWriter(fh,F,lineterminator="\n"); w.writeheader(); w.writerows(out)
