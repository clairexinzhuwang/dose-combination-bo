#!/usr/bin/env python3
"""The design with its three decisions separated. Everything else is the engine of record, imported unchanged:
../new_sims_20261216/doe/engine_final.py (models, posterior, cutoff tau0, opening rule, coherence, final rule, ties, random numbers) and the published cKG
score of ../new_sims_20261216/review_runs_20261217/run_rev.py (product). Changes, each a convention of standard dose finding:
(1) give up for good: after every cohort, a treated pair with at least three participants and Pr(DLT probability > phi | data) >= 0.95 is given up, with every pair
    at or above it in both agents (elimination rule of BOIN and Comb-BOIN12); a pair given up is never treated or recommended again; if every treated pair
    is given up, the trial stops and recommends no pair (as BOIN);
(2) next cohort, by current evidence: an untreated pair may receive it when PF >= tau0 (unchanged); a treated pair that is not given up when both its
    PF and its own-data PF (the same posterior computed from that pair's own participants only) are >= tau_d = own-data PF after 1 event among 2 participants
    - 0.001 (the strictest bar under which a pair with one event in its first cohort of two receives more participants, as in 2+4; with its own data the bar
    continues at 1/2, 1/4, 2/6, 3/8, 3/10 and stops at 2/4, 3/6, 4/10 at a 30% limit (at 35% own 4/10 continues), close to BOIN's stay rule, which also judges
    a dose by its own data (BOIN de-escalates at 3/8); borrowing from clean neighbours cannot carry a pair past it in a score-assigned cohort); the score chooses among those pairs; if none qualifies, the treated pair not given up with the largest
    PF (fallback, unchanged);
(3) recommendation: unchanged (PF >= tau0, largest posterior mean efficacy), over pairs not given up; the score's current value and look-ahead also run over
    pairs not given up.
With taud=None and elim=None this is engine_final.run_trial line for line (test in run_split.py). A stopped trial records selection -1 and allocation -1 for
every later look, which the analysis chain of record scores as 'no pair recommended'."""
import math, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
RV = Path(__file__).resolve().parents[1] / "new_sims_20261216" / "review_runs_20261217"; sys.path.insert(0, str(RV))
import run_rev as R                                                          # noqa: E402  (sets the published cKG score as C.scores; engine_final untouched)
C = R.C; E = C.E


def tau_d(s):                                                                 # own-data PF after 1 event among 2, minus 0.001
    E.configure(s); st = s["start"][0]
    T = C.Tox([st], np.array([2.]), np.array([1.]), ls0=np.array([1 / 3, 1 / 3]), fit=False); return round(float(T.pf[st]) - .001, 4)


_OWN = {}


def own_pf(s, m, y):                                                          # PF of a pair from its own m participants, y events (lone pair, lengthscales 1/3; depends on the limit only)
    key = (s["phi"], int(m), int(y))
    if key not in _OWN: st = s["start"][0]; _OWN[key] = float(C.Tox([st], np.array([float(m)]), np.array([float(y)]), ls0=np.array([1 / 3, 1 / 3]), fit=False).pf[st])
    return _OWN[key]


def run_trial(s, rule, tau, rep, total=60, taud=None, elim=None):
    E.configure(s); e, h, sf = np.asarray(s["e"], float), np.asarray(s["h"], float), float(s["sf"]); lev = np.array(s["levels"]); g = np.random.default_rng(rep).standard_normal(2 * total).reshape(-1, 2)
    n, k = np.zeros(E.NG), np.zeros(E.NG); X, Y, alloc, sel, fb, pas, hit = [], [], [], [], [], [], []; th = ls = None; refit = 0; step = np.abs(lev[:, None] - lev[None]).sum(2) == 1; up = (lev[:, None] <= lev[None]).all(2)
    gone = np.zeros(E.NG, bool); stop = 0; k0 = len(s["start"]); gseq = []

    def treat(j):
        i = len(Y); ev = int((g[i:i + C.R_K, 1] > -h[j]).sum()); X.extend([E.G[j]] * C.R_K); Y.extend(e[j] + sf * g[i:i + C.R_K, 0]); n[j] += C.R_K; k[j] += ev; alloc.append(int(j)); return ev
    last = [j for j in s["start"] if treat(j)]
    while True:
        ex = n > 0; at = np.flatnonzero(ex); eff = C.Eff(np.array(X), np.array(Y), theta0=th); th = eff.theta; refit += eff.refit; tox = C.Tox(at, n[at], k[at], ls0=ls); ls = tox.ls
        if elim is not None:
            for j in np.flatnonzero(ex & (n >= 3) & (1 - tox.pf >= elim)): gseq += [f"{int(i)}@{len(Y)}" for i in np.flatnonzero(up[j] & ~gone)]; gone |= up[j]
        live = ex & ~gone
        if not live.any(): stop = len(Y)
        open_ = ex | ((step & up)[ex].any(0))
        for j in s["start"]: open_[j] = True
        a, f = C.final(eff.mu, tox.pf, tau, live) if live.any() else (-1, 1); sel.append(a); fb.append(f); pas.append(int((open_ & ~gone & (tox.pf >= tau)).any()))
        if len(Y) >= total: break
        if not live.any(): break
        for j in last: open_ &= ~(up[j] & ~ex)                              # coherence: for this cohort only
        bar = tau if taud is None else np.where(ex, taud, tau)
        adm = open_ & ~gone & (tox.pf >= bar)
        if taud is not None:
            for j in np.flatnonzero(adm & ex): adm[j] = own_pf(s, n[j], k[j]) >= taud
        hit.append(int(adm.any()))
        j = C.top(C.scores(rule, eff, tox, tau, live, adm), adm, 1e-9 * math.sqrt(eff.noise_var) if rule != "greedy" else 0.) if adm.any() else C.top(tox.pf, live, C.PFTIE); last = [j] if treat(j) else []
    looks = (total - C.R_K * k0) // C.R_K + 1
    sel += [-1] * (looks - len(sel)); fb += [1] * (looks - len(fb)); pas += [0] * (looks - len(pas)); hit += [0] * (looks - 1 - len(hit)); alloc += [-1] * (total // C.R_K - len(alloc))
    js = lambda v: " ".join(map(str, v))
    return dict(setting=s["name"], rule=rule, cutoff=float(tau), replicate=int(rep), alloc=js(alloc), selected=js(sel), sel_fallback=js(fb), open_passes=js(pas), assigned_by_score=js(hit),
                events=int(k.sum()), refits=refit, entropy="", p_none="", tau_d="" if taud is None else taud, given_up=int(gone.sum()), given_up_seq=" ".join(gseq), stopped=stop)
