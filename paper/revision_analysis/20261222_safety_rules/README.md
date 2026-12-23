# Safety-rules study (December 2026)

Simulation code, results and trial records for the revised manuscript
*Bayesian Optimization with Safety Rules for Two-Drug Dose Finding* (Xinzhu Wang
and Tanzy Love; in preparation). The rest of the repository corresponds to
version 1 of the paper.

## Contents

- `design_fix_20261220/`: the design (`engine_split_v3.py`: safety rules;
  `engine_online*.py`, `engine_more.py`: scores), the runners (`run_*.py`), the
  analysis scripts (`ana_*.py`) and their outputs (`FORMAL_*.csv`,
  `REVIEW2_*.csv`).
- `corr_20261222/`, `example_20261222/`, `fallback_check_20261222/`: correlated
  outcomes; one simulated trial followed cohort by cohort; the fallback rule.
- `paper/r23_formal_20261221/`: `make_tables.py` and the tables (`tab_*.tex`);
  the figure scripts and figures.
- The other folders hold modules and inputs that the engines import: the dose
  surfaces and stored Comb-BOIN12 trials.
- [SOURCES.md](SOURCES.md) lists the result files and script behind each table
  and figure. `MANIFEST.sha256` and `RECORDS.sha256` hold the checksums of the
  committed files and of the trial records.

## Reproducing the numbers

The trial records (9,171 files, 165 MB unpacked) are the download
`trial_records_20261223.tar.gz` of the release `safety-rules-study-20261223`.
Unpack it in this folder:

```bash
tar -xzf trial_records_20261223.tar.gz
shasum -a 256 -c RECORDS.sha256
```

Each analysis script, run from its own folder, then rewrites its result files,
and `make_tables.py` the tables. With Python 3.12.7, NumPy 1.26.4, SciPy 1.14.1,
Numba 0.60.0, pandas 2.2.2 and Matplotlib 3.11.0, every file they write came
out byte-identical to the committed one.

## Notes

- Updated 2026-12-23. In the cancer scenario Comb-BOIN12 now uses the elimination
  bound its article gives for the starting pair, 0.85 (0.95 in the first
  release); its trial records there and the results that depend on them were
  regenerated. The SEs of `tab_appd.tex` are now paired by trial, and
  `check_fallback.py` sets the prior of each scenario.
- The runners are kept as the record of how the trial files were produced. They
  were run on macOS (their resource guard calls `sysctl`), and their `test`
  modes compare with earlier record folders that are not included.
- The published code of Mozgunov and Jaki (2019),
  <https://github.com/dose-finding/cont-phase-I-II>, is not redistributed here.
  `run_mj.py` and `run_mj2.py` expect its `main-code.R` (SHA-256 `aae9a567686b7a3808860dbd327b53f9f45946b53196a16bfdcd4486cde44084`
  for the copy used) at `mj2019_code_20261221/main-code.R`; the driver supplies
  `rmvnorm` in place of the mvtnorm package.
- The scripts are the ones that were run. For this copy, comments and four
  printed labels were edited, the figure scripts import an optional layout
  checker only if it is present, one label that no script reads was reworded in
  a settings file, and one folder was renamed.
- The scripts are under the repository's MIT license. The tables, figures,
  result files and trial records are manuscript material under
  [the manuscript terms](../../LICENSE.md).
