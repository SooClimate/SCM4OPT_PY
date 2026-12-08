"""Experiment options: --co2_compat_from, --co2_pulse, --carbon_dtemp (ClimIRF) and
--co2_rf_pi / --co2_carbon_pi (C4MIP bgc / rad), on the ssp585 inputs; --ramp_* (TIPMIP
esm-up2p0 family) on their pre-industrial inputs."""

import dataclasses

import numpy as np
import pytest

from scm4opt.core.config import config_from_flags
from scm4opt.io.inputs import load_inputs
from scm4opt.scenarios.forward import (annual_mean, apply_co2_emissions, apply_co2_pi,
                                       apply_co2_ramp, gwl_year, run)

SSP = ["--scen=rcmip3", "--rname=ssp585"]


def _run(flags):
    try:
        inp = apply_co2_pi(apply_co2_emissions(load_inputs(config_from_flags(SSP + flags))))
    except FileNotFoundError as e:
        pytest.skip(f"inputs not available ({e})")
    return run(inp.cfg, inp), inp


def test_co2_compat_from():
    """Emission-driven with the compatible emissions reproduces the prescribed CO2."""
    a, _ = _run(["--load_conc=all"])
    b, _ = _run(["--load_conc=nco2", "--co2_compat_from=ssp585"])
    assert np.abs(b["scm_atmoCO2"] - a["scm_atmoCO2"]).max() < 1e-9          # ppm
    with pytest.raises(ValueError):
        _run(["--load_conc=all", "--co2_compat_from=ssp585"])


def test_co2_pulse():
    """The pulse adds its mass around the pulse year and nothing elsewhere."""
    a, ia = _run(["--load_conc=nco2"])
    b, ib = _run(["--load_conc=nco2", "--co2_pulse=100", "--co2_pulse_year=2000"])
    co2, t = ia.gi("co2"), np.asarray(ia.t.tval)
    d = ib.eind[:, co2] - ia.eind[:, co2]
    assert np.isclose(d.sum(), 100.0, rtol=1e-12)                             # GtC
    assert np.all(d[np.abs(t - 2000) >= 1 - 1e-6] == 0)
    assert np.array_equal(b["scm_atmoCO2"][t < 1999], a["scm_atmoCO2"][t < 1999])
    assert (b["scm_atmoCO2"] - a["scm_atmoCO2"])[t >= 2001].min() > 0


def test_carbon_dtemp():
    """The step reaches the carbon cycle only; the SST step is alpha times the step."""
    a, ia = _run(["--load_conc=all"])
    b, _ = _run(["--load_conc=all", "--carbon_dtemp=0.1", "--carbon_dtemp_year=2000"])
    t = np.asarray(ia.t.tval)
    on = t >= 2000 - 1e-6
    i0 = int(np.argmax(on))
    alpha = a["scm_sst"][i0 - 1] / a["scm_tatm"][i0 - 1]
    assert np.allclose((b["scm_tatm"] - a["scm_tatm"])[on], 0.1, atol=1e-12)
    assert np.allclose((b["scm_sst"] - a["scm_sst"])[on], 0.1 * alpha, atol=1e-12)
    assert np.array_equal(b["scm_tatm"][~on], a["scm_tatm"][~on])
    assert np.array_equal(b["erf_tot"], a["erf_tot"])                         # climate unchanged
    assert b["lnd_terrest_pool"][-1] < a["lnd_terrest_pool"][-1]


def test_bgc_rad():
    """bgc: the CO2 forcing stays at the pre-industrial CO2; rad: the climate is that of
    the coupled run while land and ocean see the pre-industrial CO2."""
    pi = ["--load_conc=all", "--co2_pi=284.3"]
    c, _ = _run(["--load_conc=all"])
    bgc, _ = _run(pi + ["--co2_rf_pi=1"])
    rad, _ = _run(pi + ["--co2_carbon_pi=1"])
    assert np.array_equal(bgc["scm_atmoCO2"], c["scm_atmoCO2"])
    assert np.abs(bgc["erf_CO2"]).max() < 0.2 < c["erf_CO2"].max()            # W/m2
    assert np.abs(rad["scm_tatm"] - c["scm_tatm"]).max() < 1e-12
    assert np.abs(rad["erf_CO2"] - c["erf_CO2"]).max() < 1e-12
    for v in ("lnd_terrest_pool", "ocn_total_cpool"):
        assert bgc[v][-1] > c[v][-1] > rad[v][-1]                             # GtC


def test_co2_pi_default_emission_driven():
    """Emission-driven, the pre-industrial CO2 is the model's (no piControl input read)."""
    _, inp = _run(["--load_conc=nco2", "--co2_rf_pi=1"])
    assert inp.cfg.co2_pi is None


RATE = 20.0                             # PgC/yr (--ramp_rate: no esm-flat10 run)


def _ramp(rname, flags):
    try:
        inp = apply_co2_ramp(load_inputs(config_from_flags(
            ["--scen=rcmip3", f"--rname={rname}"] + flags)))
    except FileNotFoundError as e:
        pytest.skip(f"inputs not available ({e})")
    out = run(inp.cfg, inp)
    years, tas = annual_mean(inp.t, out["scm_tatm"])
    yr = np.floor(np.asarray(inp.t.tval) + 1e-6).astype(int)
    return dict(e=inp.eind[:, inp.gi("co2")] * 6, yr=yr, years=years, tas=tas)


def test_ramp_branches():
    """Ramp-up, stop at 2 K, 50 years at 0, ramp-down to pre-industrial: the emissions,
    the branch years against the 31-year means, and the branches equal to their parent
    run before the branch year."""
    up = _ramp("esm-up2p0", [f"--ramp_rate={RATE}"])
    pi = _ramp("esm-up2p0", ["--ramp_rate=0"])
    gwl = _ramp("esm-up2p0gwl2p0", [f"--ramp_rate={RATE}", "--ramp_gwl=2"])
    dn = _ramp("esm-up2p0-gwl2p0-50y-dn2p0",
               [f"--ramp_rate={RATE}", "--ramp_gwl=2", "--ramp_down_after=50"])
    t_pi = pi["tas"][(pi["years"] >= 1850) & (pi["years"] <= 1880)].mean()
    assert np.all(up["e"] == RATE) and np.all(pi["e"] == 0)

    yr, e = dn["yr"], dn["e"]
    y = int(yr[gwl["e"] > 0][-1])
    assert y == gwl_year(up["years"], up["tas"] - t_pi, 2.0, 1850)
    assert np.all(gwl["e"][yr <= y] == RATE) and np.all(gwl["e"][yr > y] == 0)
    z = int(yr[e < 0][-1])
    assert np.all(e[yr <= y] == RATE) and np.all(e[(yr > y) & (yr <= y + 50)] == 0)
    assert np.all(e[(yr > y + 50) & (yr <= z)] == -RATE) and np.all(e[yr > z] == 0)

    def same(a, b, last):
        n = int(np.sum(a["years"] <= last))
        return np.array_equal(a["tas"][:n], b["tas"][:n])
    assert same(up, gwl, y) and same(gwl, dn, y + 50)
    assert not same(gwl, dn, z)
    # Z: with the ramp-down continued to Z + 15 (what the 31-year mean at Z sees), the
    # mean first falls below the pre-industrial reference at Z
    inp = load_inputs(config_from_flags(["--scen=rcmip3", "--rname=esm-up2p0-gwl2p0-50y-dn2p0"]))
    co2 = inp.gi("co2")
    eind = inp.eind.copy()
    eind[:, co2] = np.where((yr > y + 50) & (yr <= z + 15), -RATE, e) / 6
    ems = inp.ems.copy()
    ems[:, co2] = eind[:, co2] + inp.elnd[:, co2]
    inp = dataclasses.replace(inp, eind=eind, ems=ems)
    years, tas = annual_mean(inp.t, run(inp.cfg, inp)["scm_tatm"])
    assert gwl_year(years, tas - t_pi, 0.0, y + 51, above=False) == z
    assert dn["tas"].max() - t_pi > 2 > dn["tas"][-1] - t_pi


def test_ramp_errors():
    with pytest.raises(ValueError):
        _ramp("esm-up2p0gwl2p0", [f"--ramp_rate={RATE}", "--ramp_down_after=50"])
    inp = load_inputs(config_from_flags(["--scen=rcmip3", "--rname=esm-up2p0gwl2p0",
                                         f"--ramp_rate={RATE}"]))
    with pytest.raises(ValueError):     # CO2 prescribed
        apply_co2_ramp(dataclasses.replace(inp, cfg=dataclasses.replace(inp.cfg,
                                                                         load_conc="all")))
