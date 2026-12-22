#!/usr/bin/env python3
"""Online cKG with patients after the trial. engine_online.py imported unchanged, one more rule family:
    'cKG-online-H<H>':  score_j = mu_j PF_j + (L + H / 2) x KG_j,
L = cohorts still to be assigned after this one, H = participants who will receive the recommended pair after the trial (a user input, shown as a curve;
H / 2 converts them to cohorts of two). The value of a cohort is its own benefit plus what it teaches every later in-trial cohort and the H later
patients; H = 0 is engine_online's 'cKG-online', H -> infinity the published cKG (same choices as the KG term alone)."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent)); import engine_online as O   # noqa: E402
R, C = O.R, O.C; _prev = C.scores


def scores(rule, eff, tox, tau, ex, adm):
    if rule.startswith("cKG-online-H"):
        Hf = float(rule[len("cKG-online-H"):]); L = O.left(tox); return eff.mu * tox.pf + (L + Hf / 2) * R.product(eff, tox, ex, adm)
    return _prev(rule, eff, tox, tau, ex, adm)


C.scores = scores
run_trial = O.run_trial
