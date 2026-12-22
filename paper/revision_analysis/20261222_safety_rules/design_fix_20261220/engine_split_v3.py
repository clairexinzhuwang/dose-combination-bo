#!/usr/bin/env python3
"""The three-decision design with the final safety rules. engine_split.py (v2) is imported
unchanged for tau_d, own_pf and the engine of record; run_trial below is v2's line for line except three switches:
  coh_all=True  : coherence. After a cohort with a DLT at pair j, the next cohort may not go to any pair at or above j in both agents other than j
                  itself, treated or untried, and the fallback obeys the same restriction (v2 closed untried pairs only; the fallback ignored it).
  rec_tau0=True : recommendation. A pair is recommended only if its PF >= tau0; when none passes, no pair is recommended (v2 recommended the pair with
                  the largest PF).
  elim_start=c  : optional. The start pair(s) are given up, with every pair above, when Pr(DLT probability > phi) >= c with >= 3 participants (Comb-BOIN12 uses
                  0.85 at its starting pair, 0.95 elsewhere); None keeps 0.95 everywhere.
With all three off this is v2 (test in run_fix.py). The score is whatever C.scores holds (engine_online_h sets the online cKG)."""
import math, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent)); import engine_split as X   # noqa: E402
C = X.C; E = X.E; tau_d = X.tau_d; own_pf = X.own_pf


def run_trial(s, rule, tau, rep, total=60, taud=None, elim=None, coh_all=False, rec_tau0=False, elim_start=None):
    E.configure(s); e, h, sf = np.asarray(s["e"], float), np.asarray(s["h"], float), float(s["sf"]); lev = np.array(s["levels"]); g = np.random.default_rng(rep).standard_normal(2 * total).reshape(-1, 2)
    n, k = np.zeros(E.NG), np.zeros(E.NG); X_, Y, alloc, sel, fb, pas, hit = [], [], [], [], [], [], []; th = ls = None; refit = 0; step = np.abs(lev[:, None] - lev[None]).sum(2) == 1; up = (lev[:, None] <= lev[None]).all(2)
    gone = np.zeros(E.NG, bool); stop = 0; k0 = len(s["start"]); gseq = []; ids = np.arange(E.NG)

    def treat(j):
        i = len(Y); ev = int((g[i:i + C.R_K, 1] > -h[j]).sum()); X_.extend([E.G[j]] * C.R_K); Y.extend(e[j] + sf * g[i:i + C.R_K, 0]); n[j] += C.R_K; k[j] += ev; alloc.append(int(j)); return ev
    last = [j for j in s["start"] if treat(j)]
    while True:
        ex = n > 0; at = np.flatnonzero(ex); eff = C.Eff(np.array(X_), np.array(Y), theta0=th); th = eff.theta; refit += eff.refit; tox = C.Tox(at, n[at], k[at], ls0=ls); ls = tox.ls
        if elim is not None:
            for j in np.flatnonzero(ex & (n >= 3) & (1 - tox.pf >= elim)): gseq += [f"{int(i)}@{len(Y)}" for i in np.flatnonzero(up[j] & ~gone)]; gone |= up[j]
            if elim_start is not None:
                for j in s["start"]:
                    if ex[j] and n[j] >= 3 and 1 - tox.pf[j] >= elim_start and not gone[j]: gseq += [f"{int(i)}@{len(Y)}s" for i in np.flatnonzero(up[j] & ~gone)]; gone |= up[j]
        live = ex & ~gone
        if not live.any(): stop = len(Y)
        open_ = ex | ((step & up)[ex].any(0))
        for j in s["start"]: open_[j] = True
        a, f = C.final(eff.mu, tox.pf, tau, live) if live.any() else (-1, 1)
        if rec_tau0 and f == 1: a = -1
        sel.append(a); fb.append(f); pas.append(int((open_ & ~gone & (tox.pf >= tau)).any()))
        if len(Y) >= total: break
        if not live.any(): break
        coh = np.ones(E.NG, bool)
        for j in last:
            open_ &= ~(up[j] & ~ex)                                        # v2 coherence: untried pairs at or above j
            if coh_all: coh &= ~(up[j] & (ids != j))                       # coh_all: every pair at or above j except j itself
        open_ &= coh
        bar = tau if taud is None else np.where(ex, taud, tau)
        adm = open_ & ~gone & (tox.pf >= bar)
        if taud is not None:
            for j in np.flatnonzero(adm & ex): adm[j] = own_pf(s, n[j], k[j]) >= taud
        hit.append(int(adm.any()))
        fbset = live & coh if (live & coh).any() else live
        j = C.top(C.scores(rule, eff, tox, tau, live, adm), adm, 1e-9 * math.sqrt(eff.noise_var) if rule != "greedy" else 0.) if adm.any() else C.top(tox.pf, fbset, C.PFTIE); last = [j] if treat(j) else []
    looks = (total - C.R_K * k0) // C.R_K + 1
    sel += [-1] * (looks - len(sel)); fb += [1] * (looks - len(fb)); pas += [0] * (looks - len(pas)); hit += [0] * (looks - 1 - len(hit)); alloc += [-1] * (total // C.R_K - len(alloc))
    js = lambda v: " ".join(map(str, v))
    return dict(setting=s["name"], rule=rule, cutoff=float(tau), replicate=int(rep), alloc=js(alloc), selected=js(sel), sel_fallback=js(fb), open_passes=js(pas), assigned_by_score=js(hit),
                events=int(k.sum()), refits=refit, entropy="", p_none="", tau_d="" if taud is None else taud, given_up=int(gone.sum()), given_up_seq=" ".join(gseq), stopped=stop)
