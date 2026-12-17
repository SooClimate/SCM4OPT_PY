"""--ref_compat=0 (corrected behaviour instead of the reference quirks; README "Reference
compatibility") and --doe_heat_ref=1 (the reference ocean heat diagnostics): the switched
branches are consistent; the default is tested by test_regression.py."""

import numpy as np
import pytest

from scm4opt.core.config import config_from_flags
from scm4opt.core.registry import check_rcmip_mapping
from scm4opt.io.inputs import load_inputs
from scm4opt.io.report import load_output_mapping
from scm4opt.physics import chemistry as C
from scm4opt.physics.doeclim import load_doeclim_params
from scm4opt.physics.ocean_oscar import load_ocean_params
from scm4opt.scenarios.forward import run

FLAGS = ["--scen=contrib", "--psrc=IAMC", "--psce=SSP1_19"]


def _run(flags):
    try:
        inp = load_inputs(config_from_flags(flags))
    except FileNotFoundError as e:
        pytest.skip(f"inputs not available ({e})")
    return inp, run(inp.cfg, inp)


@pytest.fixture(scope="module")
def corrected():
    return _run(FLAGS + ["--ref_compat=0"])


def test_ocean_mass_balance(corrected):
    inp, o = corrected
    p = load_ocean_params(inp.cfg)
    dc = np.diff(o["ocn_D_CSURF_all"])
    export = (o["ocn_D_FCIRC"][:-1].sum(1) + o["ocn_D_FCIRC_sub"][1:, :, :-1].sum((1, 2))) * p.ocn_dt_sub
    assert np.abs(o["ocn_atmoSeaFlux"][1:] - dc - export).max() < 1e-10


def test_heat_diagnostics(corrected):
    inp, o = corrected
    p = load_doeclim_params(inp.cfg, inp.t.n)
    assert np.allclose(o["doe_heatcontent"], o["doe_heat_mixed"] + o["doe_heat_interior"], rtol=0, atol=1e-9)
    assert np.allclose(np.diff(o["doe_heatcontent"]), o["doe_heatflux"][1:] * p.dt, rtol=0, atol=1e-9)
    assert np.allclose(o["doe_heatflux_mixed"][1:], p.heatcap_mixed * np.diff(o["doe_temp_sst"]) / p.dt)


def test_derivatives(corrected):
    inp, _ = corrected
    p = C.load_chem_params(inp.cfg)
    x = dict(D_CH4=900.0, D_O3s=5.0, T=1.2, ENOX=20.0, ECO=300.0, EVOC=50.0)
    h = 1e-6
    fd = (C.f_kOH(p, **{**x, "T": 1.2 + h}) - C.f_kOH(p, **{**x, "T": 1.2 - h})) / (2 * h)
    assert np.isclose(C.df_kOH(p, **x, ref_compat=False)["gst"], fd, rtol=1e-6)
    fd = (C.f_hv(p, 300.0, 1500.0, 1.2 + h) - C.f_hv(p, 300.0, 1500.0, 1.2 - h)) / (2 * h)
    assert np.isclose(C.df_hv(p, 300.0, 1500.0, 1.2, ref_compat=False)["gst"], fd, rtol=1e-6)


def test_rcmip_conversions_corrected():
    assert check_rcmip_mapping(load_output_mapping(ref_compat=False), known=()) == []
    assert check_rcmip_mapping(load_output_mapping(), known=()) == []


def test_heat_ref():
    """The default has the corrected heat diagnostics; --doe_heat_ref=1 the reference ones
    (mixed-layer uptake per step, not per year); temperatures are the same."""
    inp, d = _run(FLAGS)
    _, o = _run(FLAGS + ["--doe_heat_ref=1"])
    p = load_doeclim_params(inp.cfg, inp.t.n)
    dts = np.diff(d["doe_temp_sst"])
    assert np.allclose(d["doe_heatflux_mixed"][1:], p.heatcap_mixed * dts / p.dt)
    assert np.allclose(d["doe_heatcontent"], d["doe_heat_mixed"] + d["doe_heat_interior"], rtol=0, atol=1e-9)
    assert np.allclose(o["doe_heatflux_mixed"][1:], p.heatcap_mixed * dts)
    assert np.array_equal(o["doe_tas"], d["doe_tas"])


def test_rcmip_temperatures_and_heat_uptake():
    """RCMIP3 rows: temperatures as annual means (--temp_ref=1: at the start of the year);
    Heat Uptake = ocean + land uptake (dropped with --doe_heat_ref=1)."""
    from scm4opt.io.report import build_report, rcmip_rows
    flags = ["--scen=rcmip3", "--rname=ssp585", "--load_conc=all"]
    inp, out = _run(flags)
    p = load_doeclim_params(inp.cfg, inp.t.n)
    rep = build_report(out, inp, p)
    land = p.heatcap_land * np.diff(out["doe_temp_landair"], prepend=0.0) / p.dt * p.power_to_heat * p.frac_land / (1 - p.frac_land)
    assert np.allclose(rep["doe_heatflux_tot"], out["doe_heatflux"] + land, rtol=1e-14, atol=0)
    r = rcmip_rows(rep, inp).set_index("variable")
    yr = np.floor(inp.t.tval + 1e-6).astype(int)
    for y in (1850, 1900, 2100):
        assert np.isclose(float(r.loc["Surface Air Temperature Change", str(y)]), out["scm_tatm"][yr == y].mean(), rtol=1e-12)
        assert np.isclose(float(r.loc["Heat Uptake", str(y)]), 10 * rep["doe_heatflux_tot"][yr == y].mean(), rtol=1e-12)
    ref_inp, _ = _run(flags + ["--temp_ref=1", "--doe_heat_ref=1"])
    rr = rcmip_rows(rep, ref_inp).set_index("variable")
    whole = np.abs(inp.t.tval - np.round(inp.t.tval)) < 1e-6
    assert np.isclose(float(rr.loc["Surface Air Temperature Change", "1900"]), out["scm_tatm"][whole & (yr == 1900)][0], rtol=1e-12)
    assert "Heat Uptake" not in rr.index


def test_rcmip_states_are_annual_means():
    """RCMIP3 concentrations, effective radiative forcing and carbon pools: annual means
    (--state_ref=1: at the start of the year)."""
    from scm4opt.io.report import build_report, rcmip_rows
    flags = ["--scen=rcmip3", "--rname=1pctCO2", "--load_conc=all"]
    inp, out = _run(flags)
    rep = build_report(out, inp, load_doeclim_params(inp.cfg, inp.t.n))
    m = load_output_mapping().assign(Variable=lambda d: d["Variable"].astype(str).str.strip())
    m = m.drop_duplicates("Variable").set_index("Variable")
    r = rcmip_rows(rep, inp).set_index("variable")
    yr = np.floor(inp.t.tval + 1e-6).astype(int)
    whole = np.abs(inp.t.tval - np.round(inp.t.tval)) < 1e-6
    ref_inp, _ = _run(flags + ["--state_ref=1"])
    rr = rcmip_rows(rep, ref_inp).set_index("variable")
    for v in ("Atmospheric Concentrations|CO2", "Effective Radiative Forcing|Anthropogenic|CO2",
              "Carbon Pool|Land"):
        x, off, scale = rep[m.at[v, "rpt_var"]], m.at[v, "rpt_var0"], m.at[v, "rpt_var_scale"]
        for y in (1900, 2000):
            assert np.isclose(float(r.loc[v, str(y)]), (x[yr == y].mean() + off) * scale, rtol=1e-12)
            assert np.isclose(float(rr.loc[v, str(y)]), (x[whole & (yr == y)][0] + off) * scale, rtol=1e-12)


def test_rcmip_ch4_concentration():
    """Atmospheric Concentrations|CH4 is the CH4 the model runs with: the reference
    concentration of the member's CH4 forcing plus the anomaly (Myhre: 731.41 ppb);
    --ch4_conc_ref=1: the offset of output_mapping.csv (729 ppb) for every member, as in
    the reference submission files."""
    from scm4opt.io.report import build_report, rcmip_rows
    v = "Atmospheric Concentrations|CH4"
    flags = ["--scen=rcmip3", "--rname=1pctCO2", "--load_conc=all", "--ch4rfc=myhre"]
    inp, out = _run(flags)
    rep = build_report(out, inp, load_doeclim_params(inp.cfg, inp.t.n))
    ch4_0 = C.load_chem_params(inp.cfg).ch4_0
    assert np.isclose(ch4_0, 731.4059957)
    yr = np.floor(inp.t.tval + 1e-6).astype(int)
    r = rcmip_rows(rep, inp).set_index("variable")
    assert np.isclose(float(r.loc[v, "1900"]), rep["chm_D_CH4"][yr == 1900].mean() + ch4_0,
                      rtol=1e-12)
    ref_inp, _ = _run(flags + ["--ch4_conc_ref=1"])
    rr = rcmip_rows(rep, ref_inp).set_index("variable")
    assert np.isclose(float(r.loc[v, "1900"]) - float(rr.loc[v, "1900"]), ch4_0 - 729.0,
                      rtol=1e-9)


def test_rcmip_emissions_are_annual_inputs():
    """RCMIP3 Emissions rows: the annual input, the value at the whole-year step (a pulse
    stays in its year and keeps its size); --ems_ref=1: yearly means over the steps."""
    from scm4opt.io.report import build_report, rcmip_rows
    inp, out = _run(["--scen=rcmip3", "--rname=esm-pi-CO2pulse"])
    rep = build_report(out, inp, load_doeclim_params(inp.cfg, inp.t.n))
    co2 = rcmip_rows(rep, inp).set_index("variable").loc["Emissions|CO2"]
    co2 = co2[[c for c in co2.index if c.isdigit()]].astype(float)
    pulse = co2[co2.abs() > 1]
    assert list(pulse.index) == ["1860"]
    whole = np.abs(inp.t.tval - 1860) < 1e-6
    scale = load_output_mapping().set_index("rpt_var").loc["dat_sce_ems_co2", "rpt_var_scale"]
    assert np.isclose(float(pulse["1860"]), rep["dat_sce_ems_co2"][whole][0] * 6 * scale, rtol=1e-12)
    ref_inp, _ = _run(["--scen=rcmip3", "--rname=esm-pi-CO2pulse", "--ems_ref=1"])
    ref = rcmip_rows(rep, ref_inp).set_index("variable").loc["Emissions|CO2"]
    assert abs(float(ref["1859"])) > 1


def test_rcmip_last_year_is_a_full_year():
    """--scen=rcmip3 runs the 5 steps after last_year.0, so the last year's annual means
    cover the whole year; inputs without values there are held at last_year (prescribed
    concentrations continue their last annual change), and the earlier steps are those of
    --last_year_mean=0 (to round-off)."""
    from scm4opt.io.report import build_report, rcmip_rows
    flags = ["--scen=rcmip3", "--rname=1pctCO2", "--load_conc=all"]
    inp, out = _run(flags)
    ref_inp, ref = _run(flags + ["--last_year_mean=0"])
    n = ref_inp.t.n
    assert inp.t.n == n + 5 and inp.t.labels[n - 1:] == ("2100", "2100.167", "2100.333", "2100.5",
                                                          "2100.667", "2100.833")
    for k in ("scm_tatm", "scm_atmoCO2", "ocn_total_cpool", "lnd_terrest_pool"):
        assert np.allclose(out[k][:n], ref[k], rtol=1e-11, atol=0)
    rep = build_report(out, inp, load_doeclim_params(inp.cfg, inp.t.n))
    pool = rcmip_rows(rep, inp).set_index("variable").loc["Carbon Pool|Ocean"]
    flux = np.diff(pool[["2098", "2099", "2100"]].astype(float).to_numpy())
    assert abs(flux[1] / flux[0] - 1) < 0.05            # no drop in the last year
    try:
        e = load_inputs(config_from_flags(["--scen=rcmip3", "--rname=esm-allGHG-hist"]))
    except FileNotFoundError as err:
        pytest.skip(f"inputs not available ({err})")
    i = e.t.index("2023")                               # the input file ends at 2023
    assert np.array_equal(e.ems[i + 1:], np.repeat(e.ems[i:i + 1], 5, axis=0))
    h = load_inputs(config_from_flags(["--scen=rcmip3", "--rname=historical", "--load_conc=all"]))
    i = h.t.index("2022")                               # the concentrations end at 2022
    for c in (h.conc.D_CO2, h.conc.D_CH4, h.conc.D_N2O):
        assert np.allclose(c[i + 1:], c[i] + (c[i] - c[i - 6]) * np.arange(1, 6) / 6,
                           rtol=1e-14, atol=0)


def test_default_differs_only_where_documented(corrected):
    _, ref = _run(FLAGS)
    _, cor = corrected
    assert not np.array_equal(ref["ocn_atmoSeaFlux"], cor["ocn_atmoSeaFlux"])
    assert abs(ref["scm_atmoCO2"][-1] - cor["scm_atmoCO2"][-1]) < 2.0   # ppm
