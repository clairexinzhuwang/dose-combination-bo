#!/usr/bin/env python3
"""Product-form online cKG with a toxic pick worth "no benefit" M on the endpoint's scale.
engine_online_h imported unchanged; one rule added:
    'cKG-onlineNB-H<H>':  (mu_j - M) PF_j + (L + H / 2) x KG_j[mu - M],   M = NB_M, set by the caller before each trial; 'cKG-onlineNB-Hinf': KG_j[mu - M]
M = 0 reproduces 'cKG-online-H<H>'. For the Comb-BOIN12 scenarios, whose continuous score is probit(response probability) with SD 1, M is the
score at the efficacy limit of their source papers, a 20% response rate: probit(0.2) = -0.8416."""
import sys, types
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent)); import engine_online_h as OH   # noqa: E402
O, R, C = OH.O, OH.R, OH.C; _prev = C.scores; NB_M = [0.0]


def scores(rule, eff, tox, tau, ex, adm):
    if rule.startswith("cKG-onlineNB-H"):
        h = rule[len("cKG-onlineNB-H"):]; M = NB_M[0]
        e2 = types.SimpleNamespace(mu=eff.mu - M, cov=eff.cov, noise_var=eff.noise_var)   # the only fields R.product reads
        if h == "inf": return R.product(e2, tox, ex, adm)                                  # H -> infinity: the look-ahead alone (published cKG)
        Hf = float(h); L = O.left(tox); return e2.mu * tox.pf + (L + Hf / 2) * R.product(e2, tox, ex, adm)
    return _prev(rule, eff, tox, tau, ex, adm)


C.scores = scores
