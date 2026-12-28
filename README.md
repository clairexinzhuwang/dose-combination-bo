# Bayesian Optimization for Two-Drug Dose Finding

When is Bayesian optimization worth its complexity in an early-phase trial of
two drugs? This repository holds our design, its simulations and the results,
for trials with binary toxicity and continuous efficacy.

> Xinzhu Wang and Tanzy Love. *Bayesian Optimization with Safety Rules for
> Two-Drug Dose Finding*. In preparation.

## What is new

The *target* is the most effective dose combination within the toxicity limit.

| Contribution | Idea | Code |
|---|---|---|
| **When to use it** | Is the most effective combination within the toxicity limit?<br>**Yes:** efficacy alone identifies the target, and the simpler Comb-BOIN12, adapted to continuous efficacy, was preferable in our simulations.<br>**No:** Comb-BOIN12 generally found the target more often, and our design recommended combinations above the limit less often. Ours is preferable if such a recommendation is considered more than *w*\* times as serious as any other error, where *w*\* = 1 + correct recommendations forgone per recommendation above the limit avoided. | [condition](paper/revision_analysis/20261222_safety_rules/design_fix_20261220/ana_surfaces.py), [threshold *w*\*](paper/revision_analysis/20261222_safety_rules/paper/r23_formal_20261221/threshold.py) |
| **Online cKG** | A cohort forgoes expected gain only if the people treated later are expected to gain more in total. This online constrained knowledge gradient combines two published functions (Ungredda and Branke, 2024; Ryzhov, Powell and Frazier, 2012). | [acquisition function](paper/revision_analysis/20261222_safety_rules/design_fix_20261220/engine_online_nb.py) |
| **Safety rules** | Two cutoffs calibrated to the 2+4 design decide which combinations may be assigned and recommended, alongside published elimination and escalation rules. | [safety rules](paper/revision_analysis/20261222_safety_rules/design_fix_20261220/engine_split_v3.py) |

## Try it

The demo replays the worked example of the paper, one simulated sleep apnea
trial, cohort by cohort (tested with Python 3.12):

```bash
git clone https://github.com/clairexinzhuwang/dose-combination-bo.git
cd dose-combination-bo/paper/revision_analysis/20261222_safety_rules
python -m pip install numpy==1.26.4 scipy==1.14.1 numba==0.60.0
python demo.py
```

## Contents

- [Current study](paper/revision_analysis/20261222_safety_rules/): code, results,
  tables, figures and trial records
- [Version 1 of the paper](paper/README.md):
  [arXiv:2610.09245](https://arxiv.org/abs/2610.09245)
- [Software guide](GETTING_STARTED.md): the Python package `dose-combination-bo`
  of version 1

The code is for simulation studies; a clinical trial needs its own validated
protocol. Software: [MIT license](LICENSE). Papers, tables and figures:
[manuscript terms](paper/LICENSE.md). To cite version 1:
[CITATION.cff](CITATION.cff).
