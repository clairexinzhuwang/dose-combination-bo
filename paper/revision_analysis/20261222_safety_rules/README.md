# Safety-rules study (December 2026)

Code, results and trial records for *Bayesian Optimization with Safety Rules for
Two-Drug Dose Finding* (Xinzhu Wang and Tanzy Love; in preparation). The rest of
the repository corresponds to version 1 of the paper.

| Folder | Content |
|---|---|
| `design_fix_20261220/` | Safety rules (`engine_split_v3.py`), scores (`engine_online*.py`, `engine_more.py`), simulations (`run_*.py`), analyses (`ana_*.py`) and results (`*.csv`) |
| `paper/r23_formal_20261221/` | Tables and figures of the paper, with their scripts |
| `corr_20261222/`, `example_20261222/`, `fallback_check_20261222/` | Correlated outcomes; one trial followed cohort by cohort; decisions with no admissible pair |
| Other folders | Modules and inputs used by the code above |

[SOURCES.md](SOURCES.md) lists the script and result files behind each table and
figure.

## Reproduce the numbers

Download `trial_records_20261223.tar.gz` (165 MB unpacked) from the release
`safety-rules-study-20261223` and unpack it in this folder:

```bash
tar -xzf trial_records_20261223.tar.gz
shasum -a 256 -c RECORDS.sha256
```

Then run an analysis script from its own folder, and `make_tables.py` for the
tables. Tested with Python 3.12.7, NumPy 1.26.4, SciPy 1.14.1, Numba 0.60.0,
pandas 2.2.2 and Matplotlib 3.11.0.

## Notes

- The simulation scripts are the record of how the trials were produced; they
  were run on macOS.
- The code of Mozgunov and Jaki (2019),
  <https://github.com/dose-finding/cont-phase-I-II>, is not redistributed.
  `run_mj.py` and `run_mj2.py` expect its `main-code.R` in
  `mj2019_code_20261221/` (SHA-256
  `aae9a567686b7a3808860dbd327b53f9f45946b53196a16bfdcd4486cde44084`).
- Scripts: MIT license. Tables, figures, results and trial records:
  [manuscript terms](../../LICENSE.md).
