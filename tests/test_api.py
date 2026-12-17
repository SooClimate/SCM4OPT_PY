"""In-memory interface (scm4opt.api): ERF-driven runs from equilibrium, tables in and out."""

import numpy as np
import pandas as pd
import pytest

from scm4opt import api
from scm4opt.core.config import DAT_DIR, PACKAGE_DATA_DIR


@pytest.fixture(scope="module")
def member():
    return api.load_members()[0]


def test_members():
    m = api.load_members()
    assert len(m) == 500
    assert [x.id for x in m[:2]] == ["000000", "000001"]


def test_zero_erf_gives_zero(member):
    out = api.run_erf_driven(pd.Series(0.0, index=range(1750, 2101)), member, PACKAGE_DATA_DIR)
    assert set(out.index.get_level_values("variable")) == api.ERF_OUTPUT_VARIABLES
    assert list(out.columns) == list(range(1750, 2101))
    assert np.abs(out.to_numpy()).max() == 0.0


def test_step_erf(member):
    """A step of the ERF: the input comes back as the annual-mean ERF, and the model warms
    from the year of the step (not before) and keeps warming."""
    years = range(1850, 2001)
    erf = pd.DataFrame([np.where(np.arange(len(years)) >= 10, 3.7, 0.0)], columns=list(years),
                       index=pd.MultiIndex.from_tuples(
                           [("Effective Radiative Forcing", "World", "W/m^2")],
                           names=api.INDEX_LEVELS))
    out = api.run_erf_driven(erf, member, PACKAGE_DATA_DIR)
    assert np.allclose(out.loc["Effective Radiative Forcing"].to_numpy(), erf.to_numpy())
    tas = out.loc["Surface Air Temperature Change"].iloc[0]
    assert (tas.loc[:1859] == 0).all()
    assert 0 < tas[1860] < tas[1870] < tas[2000] < 10
    assert (out.loc["Heat Uptake"].iloc[0].loc[1860:] > 0).all()


def test_bad_input(member):
    with pytest.raises(ValueError, match="consecutive"):
        api.run_erf_driven(pd.Series(0.0, index=[1850, 1852]), member, PACKAGE_DATA_DIR)
    with pytest.raises(ValueError, match="not available"):
        api.run_erf_driven(pd.Series(0.0, index=range(1850, 1860)), member, PACKAGE_DATA_DIR,
                           variables={"Atmospheric Concentrations|CO2"})


TAS = "Surface Air Temperature Change"
CO2 = "Atmospheric Concentrations|CO2"


def _run(f, *args, **kw):
    """Runs that need the piControl / esm-piControl inputs of the data folder (DAT_DIR,
    SCM4OPT_DATA; skipped without them)."""
    try:
        return f(*args, **kw)
    except FileNotFoundError as e:
        pytest.skip(f"inputs not available ({e})")


def test_steps():
    """Annual values to model steps as the RCMIP3 inputs: linear between the start-of-year
    values; the tail held, or continuing the last annual change."""
    s = pd.Series([0.0, 6.0, 12.0], index=[1850, 1851, 1852])
    held = api.to_steps(s, 5)
    assert np.allclose(held[:13], np.arange(13.0)) and np.allclose(held[13:], 12.0)
    assert np.allclose(api.to_steps(s, 5, extend=True), np.arange(18.0))


def test_co2_concentration_driven(member):
    """CO2 held at its pre-industrial value: no warming (the forcing is relative to the
    pre-industrial state); a doubling warms; the CO2 output is the input."""
    v = {TAS, CO2}
    pi = _run(api.pre_industrial_co2, member, DAT_DIR)
    assert 280 < pi < 290
    flat = api.run_co2_concentration_driven(pd.Series(pi, index=range(1850, 2001)), member,
                                            DAT_DIR, v)
    assert np.abs(flat.loc[TAS].to_numpy()).max() < 1e-3
    x = pd.Series(np.where(np.arange(151) >= 10, 2 * pi, pi), index=range(1850, 2001))
    out = api.run_co2_concentration_driven(x, member, DAT_DIR, v)
    assert np.allclose(out.loc[CO2].iloc[0, 11:], 2 * pi)
    tas = out.loc[TAS].iloc[0]
    assert 1.0 < tas[2000] < 8.0 and tas[1855] < 0.01


def test_co2_emission_driven(member):
    """Constant fossil CO2 emissions (no land use): CO2 and temperature rise; co2_log
    changes the CO2 forcing of an Etminan member."""
    x = pd.Series(36644.0, index=range(1850, 1951))          # 10 GtC/yr in Mt CO2/yr
    v = {TAS, CO2}
    out = _run(api.run_co2_emission_driven, x, member, DAT_DIR, v)
    co2, tas = out.loc[CO2].iloc[0], out.loc[TAS].iloc[0]
    assert co2[1950] > co2[1900] > co2[1851] and tas[1950] > tas[1900] > 0
    if "--ch4rfc=etminan" in member.flags:
        log = api.run_co2_emission_driven(x, member, DAT_DIR, v, co2_log=True)
        assert not np.allclose(log.loc[TAS].to_numpy(), out.loc[TAS].to_numpy())


def test_coupled_branch_year(member):
    with pytest.raises(ValueError, match="starts in 1850"):
        api.run_co2_emission_driven(pd.Series(0.0, index=range(1900, 1910)), member,
                                    DAT_DIR, {TAS})
