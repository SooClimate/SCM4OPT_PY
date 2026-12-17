# SCM4OPT_PY

[![PyPI](https://img.shields.io/pypi/v/scm4opt)](https://pypi.org/project/scm4opt/)

The Python implementation of SCM4OPT (RCMIP3 model name `SCM4OPT(PY)v4.0`).
SCM4OPT — **S**imple **C**limate **M**odel for **OPT**imization — is a reduced-complexity
coupled climate model: carbon cycle (land, ocean, atmosphere), atmospheric chemistry,
radiative forcing and the DOECLIM energy-balance model, at a 1/6-year time step.
It runs scenario experiments (contribution analysis, RCMIP3) and parameter ensembles.

Version 4.3.2.

## Documentation

`docs/`: the [user guide](https://github.com/SooClimate/SCM4OPT_PY/blob/main/docs/user_guide.md), the [developer guide](https://github.com/SooClimate/SCM4OPT_PY/blob/main/docs/developer_guide.md),
and references generated from the code: [options](https://github.com/SooClimate/SCM4OPT_PY/blob/main/docs/options.md),
[variables](https://github.com/SooClimate/SCM4OPT_PY/blob/main/docs/variables.md) and the [API](https://github.com/SooClimate/SCM4OPT_PY/blob/main/docs/api/README.md).

## Install

```bash
pip install scm4opt         # from PyPI
# or, from a clone of this repository:
pip install -e .            # numpy, pandas, scipy
pip install -e ".[test]"    # pytest
```

Python >= 3.10. Ensembles also need GNU parallel. All inputs and outputs are CSV.

## Data

The parameter tables (CMIP6 calibrations, natural forcing, RCMIP3 output mapping,
ensemble members, ...) are in `scm4opt/data/`, tracked in git and installed with the
package. This repository also holds 84 scenario input files, in
`scm4opt/data/RCMIP3/`, `contrib/` (land cover), `AGAGE/` and `NOAA/`: those of the tests
and of the RCMIP3 experiments
`historical`, `esm-hist`, `esm-allGHG-hist`, `piControl`, `esm-piControl`,
from 1850 and, with `--first_year=1750`, from 1750. They are listed with their size and
SHA-256 checksum in `scm4opt/data/inputs_manifest.csv` and installed with the package
(also by `pip install scm4opt`). These runs need no other download:

```bash
scm4opt --scen=rcmip3 --rname=historical --load_conc=all --rout3=out/
scm4opt --scen=rcmip3 --rname=esm-hist --load_conc=nco2 --first_year=1750 --rout3=out/
scm4opt ensemble --rname=esm-allGHG-hist -j 8 --cases=0-49
scm4opt data verify                              # files against inputs_manifest.csv
```

The inputs of the other experiments and of the contribution runs are distributed
separately as SCM4OPT_PY_DAT, published on Zenodo:
[doi:10.5281/zenodo.24734703](https://doi.org/10.5281/zenodo.24734703). Download it into a
folder (unzip the full archive first, then any update archive over it) and point the
model to that folder with `export SCM4OPT_DATA=/path/to/SCM4OPT_PY_DAT` (or `--dat_dir=...`
per run); parameter tables missing there are taken from `scm4opt/data/`. Further input files copied into
`scm4opt/data/` are git-ignored.

## Run

```bash
scm4opt --scen=contrib --psrc=IAMC --psce=SSP1_19
scm4opt --scen=rcmip3 --rname=ssp585 --load_conc=all --rout3=out/
scm4opt --scen=rcmip3 --rname=ssp126 --ocean_model=hector --cm6mdl=MIROC6
scm4opt ensemble --rname=ssp585 -j 8 --cases=0-49
scm4opt export --sce=ssp585 --out_dir=ens/      # members -> RCMIP3 ensemble file
bash scm4opt/run_rcmip3_all_py.sh -j 8          # every RCMIP3 experiment (--help)
python3 -m scm4opt --help
```

Options are given as `--name=value` flags; see `scm4opt/scenarios/forward.py` and
`scm4opt/core/config.py` for all of them.

## Names

* Output variables: `<prefix>_<name>`, with the prefix of the producing module:
  `scm_` (coupling between modules), `chm_` (chemistry), `rfc_` / `erf_` (radiative
  forcing / effective radiative forcing), `doe_` (DOECLIM), `lnd_` (land), `ocn_`
  (OSCAR ocean), `hct_` (Hector ocean), `dat_` (inputs).
  `D_` marks an anomaly against the pre-industrial state (e.g. `chm_D_CH4`).
* Parameters: snake_case, `<quantity>_<species/box>_<qualifier>` (e.g. `tau_ch4_oh`,
  `alpha_n2o`, `d_ch4_1850` for an anomaly); values per model step end in `_per_step`.
* `scm4opt/data/registry/registry.csv` lists every output and parameter with its
  module, dimensions, unit, time basis (state / per_step / per_year / none),
  description and position in the model report. The report symbol list and the
  RCMIP3 export's time aggregation are generated from it; `python3 -m
  scm4opt.core.registry` checks the units (grammar in `scm4opt/core/units.py`) and
  every RCMIP3 export conversion against them.

## Package layout

| Subpackage | Contents |
|---|---|
| `core` | run configuration (`config`), constants, index sets |
| `physics` | atmosphere, chemistry, forcing, DOECLIM, land, ocean (OSCAR, Hector) |
| `scenarios` | coupled forward run (`forward`), RCMIP3 experiment tables (`rcmip3_data`) |
| `io` | inputs (CSV), report, RCMIP3 rows and ensemble export (`rcmip_export`) |
| `ensemble`, `cli` | ensemble driver, command line |

## Reference compatibility (`--ref_compat`)

By default (`--ref_compat=1`) the model reproduces the SCM4OPT v4.1 reference results
bit for bit, including a few known quirks. `--ref_compat=0` uses the corrected
behaviour instead:

* ocean carbon (OSCAR): the air-sea flux is computed from the outflows that drive the
  box integration, so ocean and atmosphere carbon are mass-consistent (the reference
  form loses about 2 GtC by 2100);
* Hector ocean with `--scen=tcre/tcre2`: the transport rates are recomputed;
* RCMIP3 export: yearly means over all steps and every row kept;
* the temperature derivatives of the OH and photolysis attribution helpers.

Submitted RCMIP3 results use the default. `tests/test_compat.py` checks the corrected
branches.

The ocean heat diagnostics are corrected in both modes: the mixed-layer
heat uptake is a flux in W/m2, the heat content is the sum of the mixed-layer and
interior heat, and the RCMIP3 export converts both to ZJ (x10) with the uptake as an
annual mean (temperatures and all other outputs are unchanged). `--doe_heat_ref=1`
restores the former heat diagnostics and their export, as in the RCMIP3 v3.0.1
submission. The export also reports the temperatures as annual means and the total
heat uptake (ocean plus land, `Heat Uptake`); `--temp_ref=1` restores the
start-of-year temperatures of the v3.0.1 submission. The emission rows hold the annual
input values (the steps interpolate between them, so yearly means moved part of a pulse
or step change into the year before); `--ems_ref=1` restores those yearly means, as in
the v3.0.1 submission. Concentrations, effective radiative forcing and carbon pools are
annual means as well; `--state_ref=1` restores their start-of-year values of the v3.0.1
submission. The CH4 concentration is reported relative to the reference concentration
of each member's CH4 forcing formula, so it is the CH4 the model runs with (members
with the Myhre et al. (1998) formula reported 2.41 ppb too little before);
`--ch4_conc_ref=1` restores the single offset of the v3.0.1 submission. An RCMIP3 run continues to the end of its last year (inputs a file has no
value for are held at the last year's value; prescribed concentrations continue their
last annual change), so the last year is a full-year mean as well; `--last_year_mean=0` ends the run at the start of the last year, as in the v3.0.1
submission.

## Tests

```bash
pytest tests/
```

The regression tests compare against reference outputs written by the export; the
registry tests check units and the RCMIP3 export conversions. GitHub Actions runs
them on Python 3.10 and 3.13 (`.github/workflows/tests.yml`).

## License and citation

The code is licensed under the GNU General Public License, version 3 or later
(`LICENSE`). It contains parts derived from Hector (GPL-3.0), OSCAR (CeCILL 2.1),
DOECLIM and MAGICC6; see `NOTICE` for the credits and references. To cite SCM4OPT, see
`CITATION.cff`.

Publications using SCM4OPT:

- Su, X., Takahashi, K., Fujimori, S., Hasegawa, T., Tanaka, K., Kato, E., Shiogama, H.,
  Masui, T., & Emori, S. (2017). Emission pathways to achieve 2.0°C and 1.5°C climate
  targets. *Earth's Future*, 5(6), 592–604.
  [doi:10.1002/2016EF000492](https://doi.org/10.1002/2016EF000492)
- Su, X., Tachiiri, K., Tanaka, K., Watanabe, M., & Kawamiya, M. (2022). Identifying
  crucial emission sources under low forcing scenarios by a comprehensive attribution
  analysis. *One Earth*, 5(12), 1354–1366.
  [doi:10.1016/j.oneear.2022.10.009](https://doi.org/10.1016/j.oneear.2022.10.009)
- Su, X., Shiogama, H., Tanaka, K., Tachiiri, K., Hajima, T., Watanabe, M., Kawamiya, M.,
  Takahashi, K., & Yokohata, T. (2024). Reductions in atmospheric levels of non-CO<sub>2</sub>
  greenhouse gases explain about a quarter of the 1998–2012 warming slowdown.
  *Communications Earth & Environment*, 5(1), 594.
  [doi:10.1038/s43247-024-01723-x](https://doi.org/10.1038/s43247-024-01723-x)

`scm4opt/data/MAGICC6/land_c4mip_bern.csv` (the land parameters of the MAGICC6-defaults
mode, used when no `--cm6mdl` calibration is selected) comes from the configuration
files distributed with the MAGICC6 executable and keeps their license, Creative Commons
Attribution-NonCommercial-ShareAlike 3.0 (see `scm4opt/data/MAGICC6/NOTICE.txt`; cite
Meinshausen et al., 2011, doi:10.5194/acp-11-1417-2011). It is not covered by the code
license.
