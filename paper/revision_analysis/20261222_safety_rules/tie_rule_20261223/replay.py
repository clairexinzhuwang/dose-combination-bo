"""Replays stored trials (same design, same seeds) and logs, at each score-based decision, whether the 0.1% tie rule changed the pair chosen,
and for entropy reduction whether the literal current entropy would change it. usage: replay.py NPROC TRIALS OUT.csv; the decisions are written to OUT.csv in this folder (stored gzipped as rep200.csv.gz)."""
import sys, os, csv, glob, time
from pathlib import Path
D = Path(__file__).resolve().parents[1] / "design_fix_20261220"; sys.path.insert(0, str(D)); sys.dont_write_bytecode = True
import numpy as np
import run_formal as F
V, C, E, RF = F.V, F.V.C, F.V.E, F.RF
LOG = []; CUR = {}
_top, _sc, _look = C.top, C.scores, C.Tox.look
def look(self, j, cols):
    pk, pf = _look(self, j, cols)
    if CUR.get("rule") == "entropy": CUR.setdefault("base", {})[int(j)] = float(np.sum(E._h(pk @ pf)))
    return pk, pf
def scores(rule, eff, tox, tau, ex, adm):
    CUR.update(rule=rule, base={}, tox=tox); return _sc(rule, eff, tox, tau, ex, adm)
def top(v, ok, floor=0.):
    j = _top(v, ok, floor)
    if floor != C.PFTIE and CUR.get("on"):
        w = np.where(ok, v, -np.inf); a = int(np.argmax(w)); lev = CUR["lev"]; t = CUR["tox"]
        r = dict(setting=CUR["n"], rule=CUR["r"], rep=CUR["rep"], n=int(np.sum(t.n)), nadm=int(ok.sum()), chosen=j, best=a, gap=float(w[a] - w[j]), top=float(w[a]),
                 dlev=int(lev[j].sum() - lev[a].sum()), pf_c=float(t.pf[j]), pf_a=float(t.pf[a]), ess=float(t.ess), lit="", neg="")
        if CUR["r"] == "entropy":
            h0 = float(np.sum(E._h(t.pf))); L = np.full(len(v), -np.inf)
            for x in np.flatnonzero(ok): L[x] = v[x] - CUR["base"][int(x)] + h0
            r["lit"] = _top(L, ok, floor); r["neg"] = int((L[ok] < 0).sum())
        LOG.append(r)
    return j
C.top, C.scores = top, scores; C.Tox.look = look
def work(a):
    n, rule, b, m = a; LOG.clear(); same = 0; tau = RF.SET[n][1]; st = {}
    for f in glob.glob(str(D / "out_formal" / f"{n}__{rule}__{tau:.4f}__fix85__*.csv")):
        for r in csv.DictReader(open(f)): st[int(r["replicate"])] = r
    t0 = time.time()
    for rep in range(b, b + m):
        CUR.update(on=True, n=n, r=rule, rep=rep, lev=np.array(RF.SET[n][0]["levels"])); row = F.trial(n, rule, "fix85", rep); same += all(str(row[k]) == st[rep][k] for k in ("alloc", "selected"))
    return n, rule, b, m, same, time.time() - t0, list(LOG)
if __name__ == "__main__":
    from multiprocessing import get_context
    P, M, B = int(sys.argv[1]), int(sys.argv[2]), 20; out = Path(__file__).resolve().parent / sys.argv[3]; os.nice(10)
    J = [(n, r, b, B) for b in range(0, M, B) for n in F.FIVE for r in (F.CK, "cEI", "tMSE", "entropy")]
    w = None
    with get_context("spawn").Pool(P) as pool, open(out, "w", newline="") as fh:
        S = T = 0; sec = 0
        for n, r, b, m, same, s, L in pool.imap_unordered(work, J):
            S += same; T += m; sec += s
            if w is None: w = csv.DictWriter(fh, list(L[0])); w.writeheader()
            w.writerows(L); fh.flush()
        print("replayed", T, "identical to stored", S, "core-min", round(sec / 60, 1))
