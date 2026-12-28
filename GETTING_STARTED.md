# Software guide

The Python package `dose-combination-bo` simulates the four rules of version 1 of
the paper, with continuous toxicity. It does not contain online cKG or the safety
rules of the current study.

[What the four rules do](docs/objective_alignment.md) explains cKG, cEI, tMSE
and entropy in one place. All four use the same models and trial settings.

## Install and run

Python 3.10 or later is required; Python 3.12 is the tested configuration.
Clone the repository and install it in a virtual environment:

```bash
git clone https://github.com/clairexinzhuwang/dose-combination-bo.git
cd dose-combination-bo
python -m venv .venv
source .venv/bin/activate
python -m pip install -c requirements-lock.txt ".[tables]"
dose-combination-bo list
dose-combination-bo run --acquisitions cKG,cEI,tmse,entropy --surfaces osa --seeds 2 --budget 12 --serial
```

If you downloaded a ZIP instead, open the extracted directory and start with
the `python -m venv .venv` step.
On Windows, activate with `.venv\Scripts\activate` instead. The last command
runs a small demonstration. Increase the budget and replicate count for a
simulation study. The [wheel and source distribution](distributions/) are also
available.

For one trial in Python:

```python
import dose_combination_bo as dcb

result = dcb.run_trial("cKG", seed=0, z=0, gamma=0.7, sim="osa", budget=12)
print(result["selection_status"])
print(result["rec_true_eff"], result["rec_true_tox"])
```

## Settings and output

In the Python example, `gamma` is the required chance, according to the model,
that a combination's mean toxicity is below the limit. The paper calls it
`tau`. `z` chooses patient group 0 or 1. With the default settings, `budget=12`
means four simulated starting observations followed by eight participant
assignments. More settings are described [here](docs/scope_and_limitations.md).

| Output | Meaning |
|---|---|
| `selection_status` | Whether the final choice met the toxicity requirement, used the fallback, or the trial stopped without a choice |
| `rec_true_eff`, `rec_true_tox` | Simulated mean efficacy and toxicity at the final choice |
| `rec_passed_criterion` | Whether the final choice met the model's toxicity requirement |
| `rec_direct_observations` | Number of observations at the chosen combination |
| `grid_dose_units` | Distance from the best acceptable combination on the dose grid, measured in grid steps |

When none meets the requirement, the fallback chooses the combination most
likely to meet the mean-toxicity limit according to the model. This does not
mean it is known to be safe. Stopped trials make no choice. Full output
definitions are [here](docs/reporting.md).

## Add your own rule or scenario

After installation, run either example from the repository directory:

```bash
python examples/add_your_own_acquisition.py
python examples/add_your_own_surface.py
```

Each adds a rule or a dose-response scenario and runs a small comparison.
[Adding your own code](docs/extending.md) explains how they work.
For parallel runs, install `.[parallel]` and omit `--serial`.

## Check the results and software

The paper's results were generated with the original study code.
[Checking the paper's results](docs/reproducibility.md) explains which records
are included and how to run the analysis scripts. The saved summaries are
described [here](docs/extended_results.md).

To run the software tests:

```bash
python -m pip install -c requirements-lock.txt -r requirements-test.txt ".[dev]"
python -m pytest -q tests
python -m pytest -q verification/test_numerics_and_controller.py
```

See the [test results](ACCEPTANCE_RESULT.md), [version changes](CHANGELOG.md)
and [release status](RELEASE.md). The model and calculation details are linked
from the page explaining the four rules.
