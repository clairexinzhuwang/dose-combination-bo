# Bayesian Optimization with Safety Rules for Two-Drug Dose Finding

Code, results and trial records of the paper by Xinzhu Wang and Tanzy Love (in
preparation). [SOURCES.md](SOURCES.md) gives the result files and script behind
each table and figure.

| Part | Where |
|---|---|
| Online cKG | `design_fix_20261220/engine_online_nb.py` |
| Safety rules | `design_fix_20261220/engine_split_v3.py` |
| Comb-BOIN12 adapted to continuous efficacy | `design_fix_20261220/cb12c.py` |
| Simulations and their results | `design_fix_20261220/` |
| Prior guess of the efficacy surface | `runs_20261224/guess/` |
| Correlated outcomes | `corr_20261222/` |
| Other efficacy models | `efficacy_models_20261230/` |
| Tables, figures and further summaries | `paper/r23_formal_20261221/` |

The other folders hold inputs and modules of this code. `python demo.py` runs one
simulated trial.

## Reproduce the numbers

Download `trial_records_20261226.tar.gz` (288 MB unpacked) and
`trial_records_efficacy_models.tar.gz` (20 MB unpacked) from the
[release](https://github.com/clairexinzhuwang/dose-combination-bo/releases/tag/safety-rules-study-20261226)
into this folder, then:

```bash
tar -xzf trial_records_20261226.tar.gz
tar -xzf trial_records_efficacy_models.tar.gz
shasum -a 256 -c RECORDS.sha256
```

Run any script from its own folder; its first lines give the usage. Tested with
Python 3.12.7, NumPy 1.26.4, SciPy 1.14.1, Numba 0.60.0, pandas 2.2.2 and
Matplotlib 3.11.0 on macOS.

The code of [Mozgunov and Jaki (2019)](https://github.com/dose-finding/cont-phase-I-II)
is not redistributed; `run_mj.py` and `run_mj2.py` expect its `main-code.R` in
`mj2019_code_20261221/`.

Scripts: MIT license. Tables, figures, results and trial records:
[manuscript terms](../../LICENSE.md).
