# Sources of the tables, figures and numbers

`D/` is `design_fix_20261220/`, `P/` is `paper/r23_formal_20261221/`, `G/` is
`runs_20261224/guess/` and `E/` is `efficacy_models_20261230/`. Result files are `.csv`. Scenario names in the files:
`CB12-S12`, `CANCER` and `CB12-S4` are Cancer 1, 2 and 3; `OSA-severe` and
`OSA-mild` are severe and mild to moderate sleep apnea.

## Tables and figures

| Paper | File (in `P/` unless marked) | Result files | Script |
|---|---|---|---|
| Figure 1 | `fig_osa.pdf` | scenario settings | `P/fig_osa.py` |
| Figure 2 | `fig_size.pdf` | `D/FORMAL_SIZE`, `D/FORMAL_MORE`, `P/SIZE_CB12C` | `P/fig_size.py` |
| Figure S1 | `fig_h.pdf` | `D/FORMAL_H` | `P/fig_h.py` |
| Figure S2 | `fig_m.pdf` | `D/FORMAL_MCURVE` | `P/fig_m.py` |
| Table 1 | `tab_scen.tex` | scenario settings | |
| Table 2 | `tab_main.tex` | `D/FORMAL_REP5K`, `P/SAME_RULE` | `D/ana_rep5k_coh3.py A`, `P/miss_split.py` |
| Table S1 | `tab_open.tex` | formula of Appendix A | |
| Table S2 | `tab_told.tex` | text | |
| Table S3 | `tab_appc1.tex` | `D/FORMAL_APPC`, `D/FORMAL_APPC_MORE` | `D/ana_formal.py`, `D/ana_more_held.py` |
| Table S4 | `tab_appd.tex` | `D/FORMAL_APPD` | `D/ana_mcurve.py appd` |
| Table S5 | `tab_cbrule.tex` | `P/FAIR_RULES`, `P/INTEGRATION` | `P/fair_rules.py sum`, `P/integration_check.py sum` |
| Table S6 | `tab_scores.tex` | `D/FORMAL_REP5K`, `D/FORMAL_MORE` | `D/ana_rep5k_coh3.py A`, `D/ana_more.py` |
| Table S7 | `tab_pairs.tex` | `D/FORMAL_REP5K` | `D/ana_rep5k_coh3.py A` |
| Table S8 | `tab_mech.tex` | `D/FORMAL_MECH`, `D/FORMAL_MORE_MECH`, `P/REACH_RAW` | `D/ana_formal.py`, `D/ana_more.py`, `P/reach_raw.py` |
| Table S9 | `tab_rule.tex` | `D/FORMAL_RULE`, `P/RULE_DROP` | `D/ana_formal.py`, `P/rule_drop.py` |
| Table S10 | `tab_value.tex` | `D/FORMAL_VALUE` | `D/ana_value_paper.py` |
| Table S11 | `tab_extra.tex` | `P/TOXIC_PICKS` | `P/toxic_picks.py` |
| Table S12 | `tab_size12.tex` | `P/SIZE_CB12C` | `P/size_cb12c.py` |
| Table S13 | `tab_other.tex` | `D/FORMAL_COH3` | `D/ana_rep5k_coh3.py B` |
| Table S14 | `tab_corr.tex` | `corr_20261222/FORMAL_CORR` | `corr_20261222/ana_corr.py -0.8,-0.2,0.2,0.8` |
| Table S15 | `tab_expath.tex` | `P/EXAMPLE_PATH` | `P/example_replay.py` |
| Table S16 | `tab_guessall.tex` | `G/GUESS_0_5000`, `G/GUESS_0_1000` | `G/read_guess.py LO HI` |
| Table S17 | `E/tab_effmodel.tex` | `E/TABLE_S17` | `E/table_s17.py` |
| Table S18 | `E/tab_effother.tex` | `E/TABLE_S18` | `E/table_s18.py` |

## Numbers in the text

They come from the files above and from the further summaries below. In `P/`,
the script `name.py` writes `NAME.csv`; the exceptions are listed.

| Result files | Script |
|---|---|
| `D/FORMAL_TABLE1`, `FORMAL_M`, `FORMAL_PAIRS`, `FORMAL_AUDIT` | `D/ana_formal.py` |
| `D/FORMAL_MORE_DIFF`, `FORMAL_MORE_EXTRA`; `FORMAL_APPC_MORE_DIFF` | `D/ana_more.py`; `D/ana_more_held.py` |
| `D/FORMAL_MCURVE_VS`, `_ENDS`, `_STEPS` | `D/ana_mcurve.py` |
| `D/FORMAL_H_VS`, `FORMAL_H_CEI`, `FORMAL_MCURVE_TS` | `D/ana_h_m.py` |
| `D/FORMAL_REACH`, `FORMAL_REC_PAIRS`, `FORMAL_MISSES`, `FORMAL_SEVERE_PAIRS`, `FORMAL_SHARE` | `D/ana_trials.py` |
| `D/FORMAL_SIZE_DIFF`; `FORMAL_EXTRA`; `FORMAL_OTHER`; `FORMAL_PAIRED` | `D/ana_size.py`; `ana_extra.py`; `ana_other.py`; `ana_paired.py` |
| `D/FORMAL_CB12RULE`; `FORMAL_CB12OUTCOME` | `D/ana_cb12_rule.py`; `ana_cb12_outcome.py` |
| `D/FORMAL_VALUE_SENS`; `FORMAL_VALUE_HELD` | `D/ana_value_sens.py`; `ana_value_held_paper.py` |
| `D/FORMAL_SURFACES`, `FORMAL_SURFACES_ALL` | `D/ana_surfaces.py` |
| `D/REVIEW2_A`, `REVIEW2_B`, `REVIEW2_C` | `D/ana_review2.py` |
| `D/FORMAL_MJ`; `FORMAL_MJ2` | `D/run_mj.py`; `run_mj2.py` (published R code) |
| `corr_20261222/FORMAL_CORR_MECH`, `FORMAL_CORR_SPLIT` | `corr_20261222/ana_corr_mech.py` |
| `P/THRESHOLD`: *w*\* and its intervals in Appendix D | `P/threshold.py` |
| `P/LEAST_LOSS` | `P/break_even_scores.py` |
| `E/W_STAR_INTERVAL`: *w*\* and its intervals in Appendix G | `E/w_star_interval.py` |
| `P/GREEDY_STAY` | `P/early_dlt.py` |
| `P/EXAMPLE_DECISION`, `P/EXAMPLE_SUMMARY` | `P/example_replay.py` |
| `P/M_ADJ` | `P/h_adj.py` |
| `P/M0_CB` | `P/m0_against_cb.py` |
| `P/NOADM_ENDS` | `P/reach_further.py` |
| `P/RULE_DROP_ALL` | `P/rule_drop.py` |
| `P/SAME_PRIOR` | `P/same_prior_summary.py` |
| `P/SAME_RULE`, a copy of `cross_rules.csv` | `runs_20261224/final_rule/cross_rules.py` |
| `G/GUESS_1000_5000`; `G/FIRST_0_1000`, `G/FIRST_0_5000`; `G/GUESS_FAVORS` | `G/read_guess.py LO HI`; `G/first_cohort.py LO HI`; `G/favors.py` |

The cutoffs of the safety rules follow from Appendix A: `tau0` is stored in
`D/run_split.py` and the scenario settings, and `D/engine_split.py` computes
`tau_d`, the cutoff for treated combinations. In the scripts of `D/`, Table 1, Appendix C and Appendix D stand for `FORMAL_TABLE1`,
`FORMAL_APPC` and `FORMAL_APPD`.

## Trial records

| Records | Script |
|---|---|
| `D/out_*/`, `corr_20261222/out_corr/` | the `run_*.py` files of the same folder |
| `G/out/` | `G/guess_runs.py`, `G/guess_runs2.py` |
| `E/out/` | `E/run.py`, with the models in `E/engine.py` |
| `runs_20261224/fairness/` | `P/fair_rules.py run`, `P/drug_order.py run`, `P/integration_check.py run`, `same_prior.py` |
| `runs_20261224/final_rule/split_*.csv` | `split.py` |
| `runs_20261224/known_efficacy/out_door/` | `door_paper.py` |
| `tie_rule_20261223/` | `replay.py` |

Stored inputs, not all of whose scripts are included: the scenario settings
(`SETTINGS_*.json`, `SCEN19.json`), the earlier Comb-BOIN12 trials (`cb12*.csv`),
`D/VALUE_REALIZED_HELD.csv`, the one-cutoff trials of cEI and tMSE in Table S9
(`new_sims_20261216/review_runs_20261217/out/`), the preliminary trials in the nine scenarios of
Willard et al. (`willard9/`, `J9-*`) and `G/FLAT_GUESS_LEVEL.txt`.
