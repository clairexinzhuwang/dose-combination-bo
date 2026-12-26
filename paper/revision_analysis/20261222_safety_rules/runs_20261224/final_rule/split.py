#!/usr/bin/env python3
"""Cross the final data of each design with each design's final rule; no new trial. For every stored trial (cKG,
H = 100, final rules; Comb-BOIN12 with continuous efficacy) the outcomes are rebuilt from the seed; the final posterior of our models and the final
quantities of Comb-BOIN12 are computed on the same data; picks are recorded for every filter x ranking.
filters: tau = P(d) >= tau0 and not eliminated (ours); cont / rect = estimated contour / rectangle of the stated rule, not eliminated (Comb-BOIN12);
none = every treated pair. rankings: mu = our posterior mean; u = utility of Comb-BOIN12; pe = its estimated response probability alone.
usage: split.py SCENARIO[,SCENARIO] NPROC OUT.csv"""
import csv, glob, math, os, sys, time
from pathlib import Path
SP = Path(__import__("tempfile").gettempdir()); os.environ["NUMBA_CACHE_DIR"] = str(SP / "numba_cache")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.dont_write_bytecode = True
R2 = Path(__file__).resolve().parents[2]; D = R2 / "design_fix_20261220"; sys.path.insert(0, str(D))
import numpy as np                                                              # noqa: E402
import run_cb12c as RC, run_fix as RF, engine_split_v3 as V                     # noqa: E402
CC = RC.CC; CB = CC.C; C = V.C; E = C.E


def rows(n, design):
    s, tau, td = RF.SET[n]
    if design == "cKG": pats = [f"out_formal/{n}__cKG-onlineNB-H100__{tau:.4f}__fix85__*.csv", f"out_rep5k/{n}__cKG-onlineNB-H100__{tau:.4f}__fix85__*.csv"]
    else: pats = [f"out_cb12c/{n}__*.csv", f"out_rep5k/{n}__CB12-cont__{tau:.4f}__fix85__*.csv"]
    out = {}
    for p in pats:
        for f in glob.glob(str(D / p)):
            for r in csv.DictReader(open(f)): assert int(r["replicate"]) not in out, (f, r["replicate"]); out[int(r["replicate"])] = r
    return [out[k] for k in sorted(out)]


def rebuild(s, al, rep):
    e, h, sf = np.asarray(s["e"], float), np.asarray(s["h"], float), float(s["sf"]); g = np.random.default_rng(rep).standard_normal(120).reshape(-1, 2); X, Y, at = [], [], []; n, k = np.zeros(E.NG), np.zeros(E.NG)
    for t, j in enumerate(al):
        if j < 0: break
        X += [E.G[j]] * 2; Y += list(e[j] + sf * g[2 * t:2 * t + 2, 0]); at += [j] * 2; n[j] += 2; k[j] += int((g[2 * t:2 * t + 2, 1] > -h[j]).sum())
    return np.array(X), np.array(Y), np.array(at), n, k


def cb_parts(s, phi, c, tab, Y, at, n, k):
    """per grid id: allowed (not eliminated), inside contour, inside rectangle, utility, response estimate, isotonic DLT estimate; from CC.select and CC.cells"""
    lev = np.array(s["levels"]); I, J = lev.max(0) + 1; hole = np.ones((I, J), bool); hole[lev[:, 0], lev[:, 1]] = False; D_, T, Ef, T0, le, ld, ub = tab
    n2, y2, S1, S2 = (np.zeros((I, J)) for _ in range(4))
    for j in range(len(lev)): a, b = lev[j]; v = Y[at == j]; n2[a, b] = n[j]; y2[a, b] = k[j]; S1[a, b] = v.sum(); S2[a, b] = (v * v).sum()
    n2 = n2.astype(np.int64); y2 = y2.astype(np.int64); tr = n2 > 0; df = n2[tr].sum() - tr.sum(); ss = (S2[tr] - S1[tr] ** 2 / n2[tr]).sum(); sd = math.sqrt(max(ss, 0.) / df) if df > 0 else float(s["sf"])
    x = np.zeros((I, J)); x[tr] = n2[tr] * CC.norm.cdf((S1[tr] / n2[tr] - c) / max(sd, 1e-12)); A, _ = CC.cells(n2, y2, x, hole, T, T0, ub); pk = CC.select(n2, y2, x, A, hole, phi, range(I), range(J))[:2]
    raw = (y2 + .05) / (n2 + .1)
    if hole.any(): raw[hole] = raw[~hole].min()
    iso = CB.biso(raw, n2 + .1); lv = np.add.outer(np.arange(1, I + 1), np.arange(1, J + 1)); d = np.where(tr, np.abs(iso + 1e-5 * lv - phi), np.inf); cc = np.argwhere(tr); a, b = CB.std(range(I))[cc[:, 0]], CB.std(range(J))[cc[:, 1]]
    pe, _ = CB.response(np.c_[np.ones(len(cc)), a, b, a * a, b * b], n2[tr].astype(float), x[tr].astype(float), CB.TP, CB.DF); pt = iso[tr]; u = pe * (1 - pt) + CB.P00 * (1 - pt) * (1 - pe) + CB.P11 * pt * pe
    f = d <= d.min() + 1e-8; mk = min((q, p) for p, q in np.argwhere(f)); rect = (cc[:, 0] <= mk[1]) & (cc[:, 1] <= mk[0]); top = np.array([min(p for p in range(I) if d[p, q] <= d[:, q].min() + 1e-8) if tr[:, q].any() else -1 for q in range(J)]); cont = cc[:, 0] <= top[cc[:, 1]]
    idx = np.full((I, J), -1); idx[lev[:, 0], lev[:, 1]] = np.arange(len(lev)); G = len(lev); o = dict(al=np.zeros(G, bool), cont=np.zeros(G, bool), rect=np.zeros(G, bool), u=np.full(G, -np.inf), pe=np.full(G, -np.inf), iso=np.full(G, np.nan)); g = idx[cc[:, 0], cc[:, 1]]
    o["al"][g] = A[tr]; o["cont"][g] = cont; o["rect"][g] = rect; o["u"][g] = u; o["pe"][g] = pe; o["iso"][g] = iso[tr]; o["key"] = {int(j): (int(cc[i].sum()), int(cc[i, 1]), int(cc[i, 0])) for i, j in enumerate(g)}
    f2 = lambda q: int(idx.flat[q]) if q >= 0 else -1
    return o, (f2(pk[0]), f2(pk[1]))


def one(a):
    n, design, r = a; s, tau, td = RF.SET[n]; E.configure(s); rep = int(r["replicate"]); al = [int(v) for v in r["alloc"].split()]; X, Y, at, m, k = rebuild(s, al, rep); lev = np.array(s["levels"]); up = (lev[:, None] <= lev[None]).all(2)
    ex = m > 0; eff = C.Eff(X, Y); tox = C.Tox(np.flatnonzero(ex), m[ex], k[ex]); pf, mu = np.asarray(tox.pf), np.asarray(eff.mu); gone = np.zeros(E.NG, bool)
    if design == "cKG":
        for x in (r["given_up_seq"] or "").split(): gone[int(x.split("@")[0])] = True
    gl = np.zeros(E.NG, bool)                                                   # our elimination judged at the final look only (for the crossing on both data sets)
    for j in np.flatnonzero(ex & (m >= 3)):
        if 1 - pf[j] >= (.85 if j in s["start"] else .95): gl |= up[j]
    sc, phi, c, b00, _ = RC.F[n]; tab = CB.tables(phi, b00=b00) if b00 else CB.tables(phi); o, pk = cb_parts(sc, phi, c, tab, Y, at, m, k)
    F = dict(tau=ex & ~gl & (pf >= tau), cont=ex & o["al"] & o["cont"], rect=ex & o["al"] & o["rect"], none=ex.copy()); Q = dict(mu=mu, u=o["u"], pe=o["pe"])
    own = ex & ~gone & (pf >= tau); own_pick = int(np.argmax(np.where(own, mu, -np.inf))) if own.any() else -1; stored = int((r["selected"] if design == "cKG" else r["contour"]).split()[-1]); same = int((own_pick if design == "cKG" else pk[0]) == stored)
    T = [t for t in (s.get("targets") or [s["target"]]) if t is not None and t >= 0]; out = dict(setting=n, design=design, replicate=rep, stored=stored, same=same, n_target=int(m[T].sum()) if T else 0, k_target=int(k[T].sum()) if T else 0, n_above=int(m[CC.norm.cdf(np.asarray(s["h"], float)) > phi + 1e-9].sum()))
    for fn, f in F.items():
        out["pass_" + fn] = int(any(f[t] for t in T)); out["passU_" + fn] = " ".join(str(int(j)) for j in np.flatnonzero(f))
        for qn, q in Q.items():
            if not f.any(): out[f"{fn}_{qn}"] = -1; continue
            v = np.where(f, q, -np.inf)
            if qn == "mu": out[f"{fn}_{qn}"] = int(np.argmax(v))
            else: out[f"{fn}_{qn}"] = int(min(np.flatnonzero(f & (v >= v.max() - 1e-6)), key=lambda j: o["key"][int(j)]))
    if design != "cKG": assert out["cont_u"] == pk[0] and out["rect_u"] == pk[1], (out, pk)
    out["treated"] = " ".join(f"{j}:{int(m[j])}/{int(k[j])}" for j in np.flatnonzero(ex)); return out


if __name__ == "__main__":
    names = sys.argv[1].split(","); names = list(RF.SET) if names == ["all"] else names; jobs = [(n, d, r) for n in names for d in ("cKG", "CB12c") for r in rows(n, d)]; t0 = time.time(); (SP / "numba_cache").mkdir(exist_ok=True)
    one(jobs[0]); from multiprocessing import get_context
    with get_context("spawn").Pool(int(sys.argv[2])) as P: O = P.map(one, jobs, chunksize=25)
    with open(sys.argv[3], "w", newline="") as fh: w = csv.DictWriter(fh, list(O[0]), lineterminator="\n"); w.writeheader(); w.writerows(O)
    for n in names:
        for d in ("cKG", "CB12c"): x = [o for o in O if o["setting"] == n and o["design"] == d]; print(n, d, len(x), "own rule reproduces the stored pick in", round(100 * sum(o["same"] for o in x) / len(x), 2), "%")
    print(f"{time.time() - t0:.0f}s")
