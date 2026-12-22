#!/usr/bin/env python3
"""Two more scores under the same safety rules. engine_online_nb imported unchanged; rules added:
  'greedyM'  : {mu(d) - M} PF(d), the first term of the cKG score alone (M = NB_M, as for cKG).
  'thompson' : Willard et al. (2026) Supporting Information S5.2, eq. (10): one joint posterior draw of efficacy and toxicity; the admissible
               pair of largest drawn efficacy among those with drawn DLT probability <= the limit; if none, the admissible pair of smallest
               drawn DLT probability. The caller sets TS_RNG[0] = np.random.default_rng([20261221, rep]) before each trial.
The selected pair gets score 1 and every other pair 0, so C.top picks it."""
import sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent)); import engine_online_nb as NB   # noqa: E402
C = NB.C; _prev = C.scores; TS_RNG = [None]


def ts_draw(eff, tox, rng):
    """One joint posterior draw: efficacy on the grid and the probit DLT probability minus the limit's probit (<= 0: acceptable)."""
    y = eff.mu + C._root(eff.cov) @ rng.standard_normal(len(eff.mu))
    i = int(rng.choice(len(tox.w), p=tox.w)); Cu = np.where(tox.tr[:, None] | tox.tr[None], 0., tox.C)
    t = tox.M[i] + C._root(Cu) @ rng.standard_normal(len(eff.mu))
    return y, t


def scores(rule, eff, tox, tau, ex, adm):
    if rule == "greedyM": return (eff.mu - NB.NB_M[0]) * tox.pf
    if rule == "thompson":
        y, t = ts_draw(eff, tox, TS_RNG[0]); out = np.zeros(len(eff.mu)); ok = adm & (t <= 0)
        j = int(np.flatnonzero(ok)[np.argmax(y[ok])]) if ok.any() else int(np.flatnonzero(adm)[np.argmin(t[adm])]); out[j] = 1.; return out
    return _prev(rule, eff, tox, tau, ex, adm)


C.scores = scores
