# Sources of the tables and figures

The tables are in `paper/r23_formal_20261221/` as printed in the paper. Result files are named without `.csv`; they are in
`design_fix_20261220/` unless a folder is given, with `P/` for `paper/r23_formal_20261221/` and `G/` for `runs_20261224/guess/`.

| Table | File | Content | Result files |
|---|---|---|---|
| 1 | `tab_scen.tex` | True efficacy and DLT probability in the main scenarios not shown in Figure 1 | the settings files |
| 2 | `tab_main.tex` | cKG and Comb-BOIN12 with 60 participants in cohorts of two | `FORMAL_REP5K`, `P/SAME_RULE` |
| 3 | `tab_guess.tex` | cKG with a prior guess of the efficacy surface, main scenarios | `G/GUESS_0_5000` |
| A1 | `tab_open.tex` | Participants without a DLT that open the next level; the probabilities that set the cutoff | none (computed from the formula of Appendix A) |
| S1 | `tab_told.tex` | What each design is told before the trial | none (text) |
| S2, S3 | `tab_appc1.tex`, `tab_appc2.tex` | The other Comb-BOIN12 scenarios | `FORMAL_APPC`, `FORMAL_APPC_MORE` |
| S4 | `tab_appd.tex` | cKG and Comb-BOIN12 with continuous efficacy in all scenarios | `FORMAL_APPD` |
| S5 | `tab_cbrule.tex` | Comb-BOIN12 under other versions of its rules | `P/FAIR_RULES`, `P/INTEGRATION` |
| S6 | `tab_scores.tex` | Selection and allocation under the same safety rules, by score | `FORMAL_REP5K`, `FORMAL_MORE` |
| S7 | `tab_pairs.tex` | Differences between cKG and each other design, with Monte Carlo SEs | `FORMAL_REP5K`, `FORMAL_MORE_DIFF`, `FORMAL_MJ2` |
| S8 | `tab_mech.tex` | Allocation by score; trials that treated and recommended the target | `FORMAL_MECH`, `FORMAL_MORE_MECH`, `P/REACH_RAW` |
| S9 | `tab_extra.tex` | Efficacy shortfall and DLT probability of the recommended pairs; DLTs per trial | `P/TOXIC_PICKS` |
| S10 | `tab_size12.tex` | cKG and Comb-BOIN12 with 20 to 50 participants | `P/SIZE_CB12C` |
| S11 | `tab_rule.tex` | What the three safety rules add to each score and to Comb-BOIN12 | `FORMAL_RULE`, `REVIEW2_A`, `P/RULE_DROP` |
| S12 | `tab_review.tex` | The safety rules, one at a time | `REVIEW2_A`, `REVIEW2_B` |
| S13 | `tab_h.tex` | cKG against the number of later patients H | `FORMAL_H` |
| S14 | `tab_value.tex` | Total gain of participants and later patients | `FORMAL_VALUE` |
| S15 | `tab_other.tex` | Cohorts of three | `FORMAL_OTHER`, `FORMAL_COH3` |
| S16 | `tab_mmatch.tex` | cKG at larger values of the utility M against Comb-BOIN12 with continuous efficacy | `P/MMATCH_ADJ` |
| S17 | `tab_corr.tex` | Correlated outcomes | `corr_20261222/FORMAL_CORR`, `corr_20261222/FORMAL_CORR_MECH` |
| S18, S19 | `tab_expath.tex`, `tab_exdec.tex` | The simulated trial followed cohort by cohort | `P/EXAMPLE_PATH`, `P/EXAMPLE_DECISION` |
| S20, S21 | `tab_guessall.tex`, `tab_guessmech.tex` | Each guess in all scenarios; participants at the target and above the limit, weight of the guess | `G/GUESS_0_5000`, `G/GUESS_0_1000`, `G/GUESS_1000_5000` |

| Figure | File | Script | Result files |
|---|---|---|---|
| 1 | `fig_osa.pdf` | `fig_osa.py` | the settings files |
| 2 | `fig_size.pdf` | `fig_size.py` | `FORMAL_SIZE`, `FORMAL_MORE` |
| 3 | `fig_h.pdf` | `fig_h.py` | `FORMAL_H` |
| S1 | `fig_m.pdf` | `fig_m.py` | `FORMAL_MCURVE` |
| S2 | `fig_thr.pdf` | `fig_thr.py` | `FORMAL_MCURVE`, `REVIEW2_C` |

Each result file is written from the trial records, or from other result files, by the script below, run from its own folder.

| Result files | Script |
|---|---|
| `FORMAL_TABLE1`, `FORMAL_H`, `FORMAL_M`, `FORMAL_MECH`, `FORMAL_PAIRS`, `FORMAL_RULE`, `FORMAL_APPC`, `FORMAL_AUDIT` | `ana_formal.py` |
| `FORMAL_MORE`, `FORMAL_MORE_DIFF`, `FORMAL_MORE_EXTRA`, `FORMAL_MORE_MECH` | `ana_more.py` |
| `FORMAL_APPC_MORE`, `FORMAL_APPC_MORE_DIFF` | `ana_more_held.py` |
| `FORMAL_MCURVE`, `FORMAL_MCURVE_VS`, `FORMAL_MCURVE_ENDS`, `FORMAL_MCURVE_STEPS`, `FORMAL_APPD` | `ana_mcurve.py` |
| `FORMAL_CB12RULE`; `FORMAL_CB12OUTCOME` | `ana_cb12_rule.py`; `ana_cb12_outcome.py` |
| `FORMAL_REP5K`, `REP5K_OSA_SEVERE_SEL.npy`; `FORMAL_COH3` | `ana_rep5k_coh3.py A`; `ana_rep5k_coh3.py B` |
| `FORMAL_EXTRA`; `FORMAL_OTHER`; `FORMAL_PAIRED` | `ana_extra.py`; `ana_other.py`; `ana_paired.py` |
| `FORMAL_SIZE`, `FORMAL_SIZE_DIFF` | `ana_size.py` |
| `FORMAL_REACH`, `FORMAL_REC_PAIRS`, `FORMAL_MISSES`, `FORMAL_SEVERE_PAIRS`, `FORMAL_SHARE` (numbers in the text) | `ana_trials.py` |
| `FORMAL_H_VS`, `FORMAL_H_CEI`, `FORMAL_MCURVE_TS` (numbers in the text) | `ana_h_m.py` |
| `FORMAL_VALUE`; `FORMAL_VALUE_SENS`; `FORMAL_VALUE_HELD` | `ana_value_paper.py`; `ana_value_sens.py`; `ana_value_held_paper.py` |
| `FORMAL_SURFACES`, `FORMAL_SURFACES_ALL` | `ana_surfaces.py` (from the settings files) |
| `REVIEW2_A`, `REVIEW2_B`, `REVIEW2_C` | `ana_review2.py` |
| `corr_20261222/FORMAL_CORR`; `FORMAL_CORR_MECH`, `FORMAL_CORR_SPLIT` | `ana_corr.py -0.8,-0.2,0.2,0.8`; `ana_corr_mech.py` |
| `FORMAL_MJ`, `FORMAL_MJ2` | `run_mj.py`, `run_mj2.py`, which run the published R code |
| `P/BREAK_EVEN` | `P/break_even.py` |
| `P/BREAK_EVEN_SCORES`, `P/LEAST_LOSS` | `P/break_even_scores.py` |
| `P/DRUG_ORDER` | `P/drug_order.py sum` |
| `P/EARLY_DLT`, `P/GREEDY_STAY` | `P/early_dlt.py` |
| `P/EXAMPLE_DECISION`, `P/EXAMPLE_PATH`, `P/EXAMPLE_SUMMARY` | `P/example_replay.py` |
| `P/FAIR_RULES` | `P/fair_rules.py sum` |
| `P/FIRST_COHORT` | `P/first_cohort.py` |
| `P/FIRST_COHORT_BELOW` | `P/first_cohort_below.py` |
| `P/FIRST_COHORT_FURTHER` | `P/first_cohort_further.py` |
| `P/H_ADJ`, `P/M_ADJ` | `P/h_adj.py` |
| `P/INTEGRATION` | `P/integration_check.py sum` |
| `P/M0_CB` | `P/m0_against_cb.py` |
| `P/MISS_SPLIT`, `P/SAME_RULE` | `P/miss_split.py` |
| `P/MMATCH_ADJ` | `P/mmatch_adj.py` |
| `P/NEVER_TREATED` | `P/never_treated.py` |
| `P/NO_ADMISSIBLE` | `P/no_admissible.py` |
| `P/PASSED_OVER` | `P/passed_over.py` |
| `P/NOADM_ENDS`, `P/REACH_FURTHER` | `P/reach_further.py` |
| `P/REACH_RAW` | `P/reach_raw.py` |
| `P/RULE_DROP`, `P/RULE_DROP_ALL` | `P/rule_drop.py` |
| `P/SAME_PRIOR` | `P/same_prior_summary.py` |
| `P/SECONDS` | `P/seconds.py` |
| `P/SIZE_ADJ` | `P/size_adj.py` |
| `P/SIZE_CB12C` | `P/size_cb12c.py` |
| `P/SIZE_SWAPPED` | `P/size_swapped.py 3` |
| `P/SPLIT4K` | `P/split4k.py` |
| `P/START_BOUND` | `P/start_bound.py` |
| `P/TIE_RULE` | `P/tie_rule.py` |
| `P/TOXIC_PICKS` | `P/toxic_picks.py` |
| `P/WILLARD_MAX` | `P/willard_max.py` |
| `runs_20261224/final_rule/cross_rules` | `runs_20261224/final_rule/cross_rules.py` |
| `G/GUESS_FAVORS` | `G/favors.py` (from the settings files) |
| `G/FIRST_0_1000`, `G/FIRST_0_5000` | `G/first_cohort.py LO HI` |
| `G/GUESS_0_1000`, `G/GUESS_0_5000`, `G/GUESS_1000_5000` | `G/read_guess.py LO HI` |

Trial records of `runs_20261224/` and `tie_rule_20261223/` and the scripts that wrote them: `G/out/` (`guess_runs.py`, `guess_runs2.py`);
`fairness/out_rules/`, `out_order/`, `out_integ/` (`P/fair_rules.py run`, `P/drug_order.py run`, `P/integration_check.py run`); `fairness/same_prior.csv`
(`same_prior.py`); `final_rule/split_*.csv` (`split.py`); `known_efficacy/out_door/` (`door_paper.py`); `tie_rule_20261223/rep200.csv.gz` and `RESULTS.txt`, its last printed line (`replay.py`).
`known_efficacy/oracle.py`, `prior_runs.py` and `why_parts.py` are modules of the scripts above; their own run modes are not used in the paper, and no results of them
are included.

`P/SAME_RULE` is a copy of `runs_20261224/final_rule/cross_rules`. In the scripts of `design_fix_20261220/`, Table 1, Appendix C and Appendix D stand for the result
files `FORMAL_TABLE1`, `FORMAL_APPC` and `FORMAL_APPD`.

Inputs kept as they were used; not all of their writers are part of this folder: the settings files (`SETTINGS_*.json`, `SCEN19.json`), the stored Comb-BOIN12 trials
(`cb12_*.csv`, `comb12/out/cb12.csv`), `VALUE_REALIZED_HELD.csv`, the stored preliminary trials of the nine scenarios of Willard et al. (the `J9-*` records and
`new_sims_20261216/willard9/TABLE_ALL.csv`),
and `G/FLAT_GUESS_LEVEL.txt`.
