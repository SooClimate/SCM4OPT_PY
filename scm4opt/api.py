# SPDX-License-Identifier: GPL-3.0-or-later
"""In-memory interface: run SCM4OPT from tables and get annual-mean tables back.

For wrappers such as the openscm-runner adapter (doc/ar7_next_steps.md, section 5).
Nothing is read from or written to run files: inputs come as pandas tables, and each
ensemble member's outputs are returned as a wide table with the RCMIP3 variable names,
index (variable, region, unit) and one column per year. The data folder is always passed
explicitly; nothing here reads SCM4OPT_DATA or another environment variable.

Time conventions (inputs are annual values labelled with their year):
- ERF-driven runs: each year's six model steps take that year's value, so the annual mean
  of the steps equals the input (a step change starts exactly at the start of its year).
- Concentration- and emission-driven runs: as the RCMIP3 inputs (sum_rcmip3.r,
  adjust_to_season), linear between the values at the start of each year; after the last
  year, concentrations continue their last annual change and emissions are held
  (inputs.TimeAxis.extend_tail / hold_tail), so the run reproduces the RCMIP3 runs.
Outputs cover the input's years, as annual means where output_mapping.csv makes them so
(temperatures, heat uptake, forcing, concentrations, carbon pools).

Implemented: ERF-driven runs from equilibrium (run_erf_driven) and the CO2-only
experiments branching off pre-industrial (run_co2_concentration_driven,
run_co2_emission_driven).
"""

import dataclasses
import shlex
from pathlib import Path

import numpy as np
import pandas as pd

from .physics.chemistry import load_chem_params
from .core.config import PACKAGE_DATA_DIR, REPO_DIR, config_from_flags
from .physics.doeclim import load_doeclim_params
from .io.inputs import TimeAxis, load_inputs
from .io.report import build_report, load_output_mapping, mapped_annual, total_heat_uptake
from .scenarios.forward import run, run_erf

STEPS_PER_YEAR = 6
INDEX_LEVELS = ("variable", "region", "unit")
ERF_VARIABLE = "Effective Radiative Forcing"
CO2_CONC_VARIABLE = "Atmospheric Concentrations|CO2"
CO2_FOSSIL_VARIABLE = "Emissions|CO2|Fossil"
PRE_INDUSTRIAL_YEAR = 1850          # the CMIP pre-industrial branch year
CO2_MT_TO_GTC = 0.000272908         # Mt CO2/yr -> GtC/yr, as the RCMIP3 inputs (variable_mapping.csv)

# control experiments whose inputs give everything but CO2 (rcmip3_data; their non-CO2
# inputs are the RCMIP3 pre-industrial values)
CO2_CONC_CONTROL = "piControl"
CO2_EMISSION_CONTROL = "esm-piControl"

# report series of an ERF-driven run (DOECLIM only)
_ERF_REPORT = ("scm_tatm", "scm_sst", "doe_heatflux", "doe_heatflux_tot", "doe_heatcontent",
               "erf_tot")


@dataclasses.dataclass(frozen=True)
class Member:
    """One ensemble member: its ID (the --case number) and its model flags."""
    id: str
    flags: tuple


def default_members_path():
    """The member list ensemble.py uses: mpi/rcmip_unc.sh of the development tree, else
    data/ensemble/rcmip_unc.txt of the package."""
    dev = REPO_DIR / "mpi" / "rcmip_unc.sh"
    return dev if dev.exists() else PACKAGE_DATA_DIR / "ensemble" / "rcmip_unc.txt"


def load_members(path=None):
    """The ensemble members of a member list (one line of --name=value flags each, with
    --case=NNNNNN), in file order."""
    members = []
    for line in Path(path or default_members_path()).read_text().splitlines():
        flags = tuple(shlex.split(line))
        if not flags:
            continue
        case = [f.split("=", 1)[1] for f in flags if f.startswith("--case=")]
        if len(case) != 1:
            raise ValueError(f"member line without exactly one --case=: {line[:60]!r}")
        members.append(Member(case[0], flags))
    return tuple(members)


def member_config(member, dat_dir, **overrides):
    """RunConfig of a member, with the data folder given explicitly."""
    cfg = config_from_flags(list(member.flags))
    return dataclasses.replace(cfg, dat_dir=Path(dat_dir), **overrides)


def output_variables(rpt_vars, cfg=None):
    """RCMIP3 variable names (output_mapping.csv) of the given report series."""
    m = _mapping(cfg)
    return frozenset(str(v).strip() for v, r in zip(m["Variable"], m["rpt_var"]) if r in rpt_vars)


def _mapping(cfg):
    kw = {} if cfg is None else dict(
        ref_compat=cfg.ref_compat, first_year=cfg.first_year, heat_ref=cfg.doe_heat_ref,
        temp_ref=cfg.temp_ref, ems_ref=cfg.ems_ref, state_ref=cfg.state_ref,
        ch4rfc=cfg.ch4rfc, ch4_conc_ref=cfg.ch4_conc_ref)
    return load_output_mapping(**kw)


ERF_OUTPUT_VARIABLES = output_variables(_ERF_REPORT)
"""Outputs of run_erf_driven"""


def annual_table(rep, t, cfg, variables):
    """Wide table of the requested RCMIP3 variables from the report series rep (on time
    axis t): index (variable, region, unit), one column per year. Raises ValueError for
    a variable the run does not provide. Yearly means are over all six steps and every
    requested row is kept, also an all-zero one (rcmip_rows with r_compat=False)."""
    rows, index = [], []
    for _, mp in _mapping(cfg).iterrows():
        var = str(mp["Variable"]).strip()
        if var not in variables or var in (i[0] for i in index):
            continue
        s = mapped_annual(rep, t, mp, r_compat=False)
        if s is None:
            continue
        rows.append(s)
        index.append((var, "World", str(mp["Unit"]).replace("MAGICC ", "")))
    missing = sorted(set(variables) - {i[0] for i in index})
    if missing:
        raise ValueError(f"outputs not available from this run: {missing}")
    df = pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(index, names=INDEX_LEVELS))
    df.columns = df.columns.astype(int)
    return df


def annual_series(table, variable):
    """One timeseries of a wide input table (a Series indexed by year, or a DataFrame with
    a 'variable' index level and integer year columns), as a float Series over consecutive
    years."""
    if isinstance(table, pd.DataFrame):
        sel = table.xs(variable, level="variable") if "variable" in table.index.names else table
        if len(sel) != 1:
            raise ValueError(f"expected one {variable!r} row, found {len(sel)}")
        s = sel.iloc[0]
    else:
        s = table
    s = pd.Series(np.asarray(s, dtype=float), index=[int(y) for y in s.index])
    if list(s.index) != list(range(s.index[0], s.index[-1] + 1)):
        raise ValueError(f"{variable}: years must be consecutive and increasing")
    if not np.all(np.isfinite(s.to_numpy())):
        raise ValueError(f"{variable}: values must be finite")
    return s


def per_step(series):
    """Annual values -> model steps: each year's six steps take its value."""
    return np.repeat(series.to_numpy(dtype=float), STEPS_PER_YEAR)


def run_erf_driven(erf, member, dat_dir, variables=None):
    """One member driven by a total ERF from equilibrium (DOECLIM only; scm4opt.run_erf).

    erf       : annual-mean total ERF in W/m^2 (a Series indexed by year, or a wide table
                with the row 'Effective Radiative Forcing'); any first year
    member    : Member (load_members)
    dat_dir   : data folder (parameter tables)
    variables : RCMIP3 output names (default ERF_OUTPUT_VARIABLES)
    Returns the wide annual table of the outputs over the input's years.
    """
    s = annual_series(erf, ERF_VARIABLE)
    t = TimeAxis(s.index[0], s.index[-1], tail=STEPS_PER_YEAR - 1)
    cfg = member_config(member, dat_dir)
    p = load_doeclim_params(cfg, t.n)
    out = run_erf(cfg, per_step(s), p)
    rep = {k: out[k] for k in _ERF_REPORT if k in out}
    rep["doe_heatflux_tot"] = total_heat_uptake(out, p)
    return annual_table(rep, t, cfg, frozenset(variables or ERF_OUTPUT_VARIABLES))


def to_steps(series, tail, extend=False):
    """Annual values -> model steps as the RCMIP3 inputs: linear between the values at the
    start of each year (sum_rcmip3.r, adjust_to_season), then the tail steps after the last
    year held, or with extend continuing the last annual change (concentrations)."""
    v = series.to_numpy(dtype=float)
    j = np.arange(STEPS_PER_YEAR) / STEPS_PER_YEAR
    steps = np.concatenate([v[i] + (v[i + 1] - v[i]) * j for i in range(len(v) - 1)] + [v[-1:]])
    t = TimeAxis(int(series.index[0]), int(series.index[-1]), tail)
    arr = np.concatenate([steps, np.zeros(tail)])
    years = {str(y) for y in series.index}
    return t.extend_tail(arr, years) if extend else t.hold_tail(arr, years)


def _on_years(inp, last_year):
    """Control inputs on a time axis ending at last_year (with the same tail steps): the
    first steps, and beyond the control's own last year (2400) its last step held. The
    control inputs are constant in time except the land cover, which a run with the
    natural-forcing group "zero" does not use (no land-use forcing)."""
    t = TimeAxis(inp.t.first_year, last_year, inp.t.tail)
    k = np.minimum(np.arange(t.n), inp.t.n - 1)
    conc = None if inp.conc is None else dataclasses.replace(
        inp.conc, D_CO2=inp.conc.D_CO2[k], D_CH4=inp.conc.D_CH4[k], D_N2O=inp.conc.D_N2O[k],
        D_HALO=inp.conc.D_HALO[k])
    return dataclasses.replace(
        inp, cfg=dataclasses.replace(inp.cfg, last_year=last_year), t=t,
        eind=inp.eind[k], elnd=inp.elnd[k], ems=inp.ems[k], rf_solar=inp.rf_solar[k],
        rf_volc=inp.rf_volc[k], rf_con=inp.rf_con[k], rf_dust=inp.rf_dust[k],
        tmargin=inp.tmargin[k], land_cover=inp.land_cover[k], conc=conc)


def _control_inputs(member, dat_dir, control, load_conc, years, co2_log):
    """Inputs of a control experiment (everything held at pre-industrial) on the input's
    years, and the configuration of the run: pre-industrial reference on, no natural or
    land-use forcing, no experiment-specific model branch (rname None)."""
    if years[0] != PRE_INDUSTRIAL_YEAR:
        raise ValueError(f"the run starts in {PRE_INDUSTRIAL_YEAR}, the input in {years[0]}")
    cfg = member_config(member, dat_dir, scen="rcmip3", rname=control, load_conc=load_conc)
    inp = _on_years(load_inputs(cfg), int(years[-1]))
    run_cfg = dataclasses.replace(inp.cfg, rname=None, nat_grp="zero", pi_ref=True,
                                  co2_log=co2_log)
    return dataclasses.replace(inp, cfg=run_cfg)


def _coupled_table(inp, variables):
    out = run(inp.cfg, inp)
    rep = build_report(out, inp, load_doeclim_params(inp.cfg, inp.t.n))
    return annual_table(rep, inp.t, inp.cfg, frozenset(variables))


def coupled_output_variables(dat_dir, member=None):
    """Outputs of the coupled (concentration- or emission-driven) runs: every RCMIP3
    variable of output_mapping.csv the run produces, except the input emissions."""
    member = member or load_members()[0]
    s = pd.Series([280.0, 280.0], index=[PRE_INDUSTRIAL_YEAR, PRE_INDUSTRIAL_YEAR + 1])
    inp = _control_inputs(member, dat_dir, CO2_CONC_CONTROL, "all", list(s.index), None)
    out = run(inp.cfg, inp)
    rep = build_report(out, inp, load_doeclim_params(inp.cfg, inp.t.n))
    names = output_variables(set(rep), inp.cfg)
    return frozenset(v for v in names if not v.startswith("Emissions|"))


def pre_industrial_co2(member, dat_dir):
    """The pre-industrial CO2 concentration [ppm] of the runs branching off pre-industrial:
    that of the piControl inputs (the reference of their forcing)."""
    years = [PRE_INDUSTRIAL_YEAR, PRE_INDUSTRIAL_YEAR + 1]
    inp = _control_inputs(member, dat_dir, CO2_CONC_CONTROL, "all", years, None)
    return float(inp.conc.D_CO2[0] + load_chem_params(inp.cfg).co2_0)


def run_co2_concentration_driven(co2, member, dat_dir, variables, co2_log=None):
    """One member with prescribed CO2 concentrations branching off pre-industrial (e.g.
    1pctCO2, abrupt-4xCO2); everything else held at pre-industrial (the piControl inputs).

    co2       : annual CO2 concentrations [ppm] from 1850 (a Series indexed by year, or a
                wide table with the row 'Atmospheric Concentrations|CO2'); any last year
    member    : Member (load_members); dat_dir : data folder
    variables : RCMIP3 output names (coupled_output_variables)
    co2_log   : CO2 forcing in the logarithmic form (--co2_log); None: the member's default
                (Etminan, logarithmic with --ch4rfc=myhre)
    Returns the wide annual table of the outputs over the input's years. The forcing is
    relative to the pre-industrial state (--pi_ref), whose CO2 is that of piControl.
    """
    s = annual_series(co2, CO2_CONC_VARIABLE)
    inp = _control_inputs(member, dat_dir, CO2_CONC_CONTROL, "all", list(s.index), co2_log)
    co2_0 = load_chem_params(inp.cfg).co2_0
    co2_pi = float(inp.conc.D_CO2[0] + co2_0)          # piControl, the reference of --pi_ref
    d_co2 = to_steps(s - co2_0, inp.t.tail, extend=True)
    inp = dataclasses.replace(inp, cfg=dataclasses.replace(inp.cfg, co2_pi=co2_pi),
                              conc=dataclasses.replace(inp.conc, D_CO2=d_co2))
    return _coupled_table(inp, variables)


def run_co2_emission_driven(co2_fossil, member, dat_dir, variables, co2_log=None):
    """One member with prescribed fossil CO2 emissions branching off pre-industrial (e.g.
    esm-flat10); no land-use CO2 emissions, everything else held at pre-industrial (the
    esm-piControl inputs, CO2 emission-driven).

    co2_fossil : annual fossil CO2 emissions [Mt CO2/yr] from 1850 (a Series indexed by
                 year, or a wide table with the row 'Emissions|CO2|Fossil'); any last year
    member, dat_dir, variables, co2_log : as run_co2_concentration_driven
    Returns the wide annual table of the outputs over the input's years.
    """
    s = annual_series(co2_fossil, CO2_FOSSIL_VARIABLE)
    inp = _control_inputs(member, dat_dir, CO2_EMISSION_CONTROL, "nco2", list(s.index), co2_log)
    co2 = inp.gi("co2")
    eind, elnd = inp.eind.copy(), inp.elnd.copy()
    eind[:, co2] = to_steps(s * CO2_MT_TO_GTC / STEPS_PER_YEAR, inp.t.tail)
    elnd[:, co2] = 0.0
    ems = eind + elnd
    ems_1850 = inp.ems_1850.copy()
    ems_1850[co2] = ems[0, co2]                        # as load_emissions: the first step
    inp = dataclasses.replace(inp, eind=eind, elnd=elnd, ems=ems, ems_1850=ems_1850)
    return _coupled_table(inp, variables)
