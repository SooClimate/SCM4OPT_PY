# openscm-runner acceptance data

`generate_acceptance_data.py` generates the acceptance test data of the SCM4OPT adapters
in [openscm-runner](https://github.com/openscm/openscm-runner)
(`tests/acceptance/scm4opt-v4/data/`).
It runs SCM4OPT along a route independent of the adapters
(the RCMIP phase 3 driver and export, and DOECLIM directly for the ERF-driven case)
and never imports `openscm_runner` or `scm4opt.api`.

```bash
SCM4OPT_DATA=/path/to/SCM4OPT_PY_DAT uv run --script tools/openscm_runner/generate_acceptance_data.py \
    /path/to/openscm-runner/tests/acceptance/scm4opt-v4/data
```

`SCM4OPT_DATA` is SCM4OPT's input data (https://doi.org/10.5281/zenodo.24734703).
Rerun it, and open a pull request in openscm-runner with the new data,
whenever a scm4opt release changes the adapters' results.
