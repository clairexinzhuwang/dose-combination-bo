# Sources of the tables and figures

`make_tables.py` writes each table from the result files below (names without
`.csv`; in `design_fix_20261220/` unless a folder is given).

| Table file | Content | Result files |
|---|---|---|
| `tab_main.tex` | cKG, two published designs and Comb-BOIN12 with continuous efficacy (main text) | `FORMAL_TABLE1`, `FORMAL_APPD`, `FORMAL_MJ2`, `FORMAL_OTHER`, `FORMAL_REP5K` |
| `tab_scores.tex` | Selection and allocation under the same safety rules, by score | `FORMAL_TABLE1`, `FORMAL_MORE`, `FORMAL_REP5K` |
| `tab_pairs.tex` | Differences between cKG and each other design, with Monte Carlo SEs | `FORMAL_REP5K`, `FORMAL_MORE_DIFF`, `FORMAL_MJ2` |
| `tab_rule.tex`, `tab_review.tex` | What the safety rules add to each score | `FORMAL_RULE`; `REVIEW2_A`, `REVIEW2_B` |
| `tab_mech.tex` | Allocation by score; trials that treated and recommended the target | `FORMAL_MECH`, `FORMAL_MORE_MECH`, `FORMAL_REACH` |
| `tab_h.tex`, `tab_m.tex` | cKG against the number of later patients H and the utility M (values of `fig_m.pdf`) | `FORMAL_H`; `FORMAL_MCURVE` |
| `tab_truth.tex`, `tab_open.tex` | The sleep apnea surfaces; the cutoffs, computed from their formula | the settings files; none |
| `tab_extra.tex`, `tab_value.tex` | Efficacy shortfall and DLTs per trial; total gain of participants and later patients | `FORMAL_EXTRA`, `FORMAL_MORE_EXTRA`; `FORMAL_VALUE` |
| `tab_appc.tex` | The other 17 Comb-BOIN12 scenarios | `FORMAL_APPC`, `FORMAL_APPC_MORE` |
| `tab_appd.tex`, `tab_cbrule.tex` | Comb-BOIN12 with continuous efficacy; Comb-BOIN12 under two final rules | `FORMAL_APPD`; `FORMAL_CB12RULE`, `FORMAL_REP5K` |
| `tab_other.tex` | Cohorts of three | `FORMAL_OTHER`, `FORMAL_COH3` |
| `tab_corr.tex` | Correlated outcomes | `corr_20261222/FORMAL_CORR`, `FORMAL_CORR_MECH` |
| `tab_expath.tex`, `tab_exdec.tex` | The simulated trial followed cohort by cohort | `example_20261222/EXAMPLE_PATH`, `EXAMPLE_DECISIONS` |

| Figure | Script | Result files |
|---|---|---|
| `fig_osa.pdf` | `fig_osa.py` | the settings files |
| `fig_size.pdf`, `fig_loss.pdf` | `fig_size.py` | `FORMAL_SIZE`, `FORMAL_MORE` |
| `fig_h.pdf` | `fig_h.py` | `FORMAL_H` |
| `fig_m.pdf` | `fig_m.py` | `FORMAL_MCURVE` |
| `fig_thr.pdf` | `fig_thr.py` | `FORMAL_MCURVE`, `REVIEW2_C` |

Each result file is written from the trial records by the script below, run from
its own folder.

| Result files | Script |
|---|---|
| `FORMAL_TABLE1`, `FORMAL_H`, `FORMAL_M`, `FORMAL_MECH`, `FORMAL_PAIRS`, `FORMAL_RULE`, `FORMAL_APPC`, `FORMAL_AUDIT` | `ana_formal.py` |
| `FORMAL_MORE`, `FORMAL_MORE_DIFF`, `FORMAL_MORE_EXTRA`, `FORMAL_MORE_MECH` | `ana_more.py` |
| `FORMAL_APPC_MORE`, `FORMAL_APPC_MORE_DIFF` | `ana_more_held.py` |
| `FORMAL_MCURVE`, `FORMAL_MCURVE_VS`, `FORMAL_MCURVE_ENDS`, `FORMAL_MCURVE_STEPS`, `FORMAL_APPD` | `ana_mcurve.py` |
| `FORMAL_CB12RULE`; `FORMAL_CB12OUTCOME` | `ana_cb12_rule.py`; `ana_cb12_outcome.py` |
| `FORMAL_REP5K`; `FORMAL_COH3` | `ana_rep5k_coh3.py A`; `ana_rep5k_coh3.py B` |
| `FORMAL_EXTRA`; `FORMAL_OTHER`; `FORMAL_PAIRED` | `ana_extra.py`; `ana_other.py`; `ana_paired.py` |
| `FORMAL_SIZE`, `FORMAL_SIZE_DIFF` | `ana_size.py` |
| `FORMAL_REACH`, `FORMAL_REC_PAIRS`, `FORMAL_MISSES`, `FORMAL_SEVERE_PAIRS`, `FORMAL_SHARE` (numbers in the text) | `ana_trials.py` |
| `FORMAL_H_VS`, `FORMAL_H_CEI`, `FORMAL_MCURVE_TS` (numbers in the text) | `ana_h_m.py` |
| `FORMAL_VALUE`; `FORMAL_VALUE_SENS`; `FORMAL_VALUE_HELD` | `ana_value_paper.py`; `ana_value_sens.py`; `ana_value_held_paper.py` |
| `FORMAL_SURFACES`, `FORMAL_SURFACES_ALL` | `ana_surfaces.py` (from the settings files) |
| `REVIEW2_A`, `REVIEW2_B`, `REVIEW2_C` | `ana_review2.py` |
| `corr_20261222/FORMAL_CORR`; `FORMAL_CORR_MECH`, `FORMAL_CORR_SPLIT` | `ana_corr.py -0.8,-0.2,0.2,0.8`; `ana_corr_mech.py` |
| `example_20261222/EXAMPLE_PATH`, `EXAMPLE_DECISIONS`, `EXAMPLE_SUMMARY.txt`; `EXAMPLE_CONTEXT` | `trace_example.py OSA-severe 7`; `example_context.py` |
| `fallback_check_20261222/CHECK_FALLBACK` | `check_fallback.py` |
| `FORMAL_MJ`, `FORMAL_MJ2` | `run_mj.py`, `run_mj2.py`, which run the published R code |

Inputs kept as they were used, whose writers are not part of this folder: the
settings files (`SETTINGS_*.json`, `SCEN19.json`), the stored Comb-BOIN12 trials
(`cb12_*.csv`, `comb12/out/cb12.csv`) and `VALUE_REALIZED_HELD.csv`.
