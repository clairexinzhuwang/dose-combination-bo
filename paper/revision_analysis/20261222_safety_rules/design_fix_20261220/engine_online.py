#!/usr/bin/env python3
"""Online cKG score. The design of engine_split.py (three decisions separated), imported unchanged, with one change, the score:
    score_j = mu_j PF_j + L x KG_j,
KG_j = the published cKG look-ahead (run_rev.product: expected rise of max mu x PF over the treated pairs and j after one cohort at j), L = cohorts still
to be assigned after this one. This is the finite-horizon online knowledge gradient of Ryzhov, Powell and Frazier (2012, Oper. Res. 60:180-195): what the
next cohort gains itself plus what it teaches every later cohort of the trial. Bartroff and Lai (2011, Biometrics 67:596-603) weigh the same two parts
for one agent with a free weight; here the weight is the count of cohorts left. Rules: 'cKG-online'; 'cKG-online-test' = KG alone (must reproduce the
published cKG, plumbing check). Total sample size 60 (TOTAL), as every run of record."""
import sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent)); import engine_split as X   # noqa: E402
R, C = X.R, X.C; TOTAL = 60; _base = C.scores; LOG = []


def left(tox): L = (TOTAL - float(np.sum(tox.n))) / C.R_K - 1; assert L >= 0 and L == int(L), L; return int(L)


def scores(rule, eff, tox, tau, ex, adm):
    if rule == "cKG-online-test": return R.product(eff, tox, ex, adm)
    if rule == "cKG-online": L = left(tox); LOG.append(L); return eff.mu * tox.pf + L * R.product(eff, tox, ex, adm)
    return _base(rule, eff, tox, tau, ex, adm)


C.scores = scores
run_trial = X.run_trial
