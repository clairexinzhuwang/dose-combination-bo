# Changelog

## Research record — 2026-12-30

- Add the comparison of efficacy models (Tables S17 and S18) under `paper/revision_analysis/20261222_safety_rules/efficacy_models_20261230/`; its trial records are a second archive of the release `safety-rules-study-20261226`. Earlier results and trial records are unchanged.

## Research record — 2026-12-28

- Update the tables, figures and source list of the safety-rules study to the current manuscript, add `demo.py`, and move the installation of the version-1 package to the software guide. Trial records are unchanged.

## Research record — 2026-12-26

- Update the study under `paper/revision_analysis/20261222_safety_rules/` to the current manuscript: its tables and figures, and the scripts, results and trial records behind the additions (a prior guess of the efficacy surface; Comb-BOIN12 under other versions of its rules; one final rule for both designs; decisions before the target was treated). The trial records are the release download `safety-rules-study-20261226`.

## Research record — 2026-12-24

- Update the tables and figures under `paper/revision_analysis/20261222_safety_rules/` to the current manuscript, and add the scripts and results for the numbers in its text. Simulated trials and earlier results are unchanged.

## Research record — 2026-12-23

- Update the study under `paper/revision_analysis/20261222_safety_rules/`: Comb-BOIN12 in the cancer scenario uses its article's elimination bound at the starting pair (0.85), and the results that depend on it are regenerated. The trial records are the release download `safety-rules-study-20261223`. The software and the version-1 files are unchanged.

## Research record — 2026-12-22

- Add the simulation study of the revised manuscript under `paper/revision_analysis/20261222_safety_rules/`; its trial records are the release download `safety-rules-study-20261222`. The software and the version-1 files are unchanged.

## 0.2.1rc5 — 2026-10-06

- Use `dose-combination-bo` for the software and command, and `dose_combination_bo` for Python imports.
- Update installation files, examples, tests and manuscript references together.
- Keep the numerical algorithms and saved research results unchanged.

## Documentation revision — 2026-10-06

- Link the current article, supporting information and examples from the README.
- Clarify installation from a downloaded or cloned repository.
- Remove review-package links and update the reading guide and release status.
- Update links for the repository name `dose-combination-bo`; the then-current software name was unchanged.
- Keep software version 0.2.1rc4; algorithms and reported simulation results are unchanged.

## Documentation revision — 2026-09-08

- Shorten the README and explain how to install the package and read its output.
- Combine scope and reporting definitions; remove unimplemented extension plans.
- Preserve the historical analysis specification and all result tables.
- Rebuild distributions with the current documentation. Package version remains 0.2.1rc4; Python modules, tests and examples are unchanged.

## 0.2.1rc4 — 2026-09-07

- Stabilize probabilities and log probabilities for narrow normal intervals using a bounded local-density expansion and scaled tails.
- Keep log probabilities finite when ordinary probabilities underflow; retain negative cKG values.
- Add ten regression tests and sixty high-precision integral cases.

## 0.2.1rc3 — 2026-09-07

- Restore isolated builds; add regression tests and real GP/Ray checks.
- Test the installed wheel in CI and compare 31 matched runs with the study code.

## 0.2.1rc2 — integrated v12 baseline

- Check inputs and callback scores; enforce assignment restrictions and select only opened doses in short-budget trials.
- Record the version and source in checkpoints; distinguish distance to the grid optimum from the earlier distance metric.
