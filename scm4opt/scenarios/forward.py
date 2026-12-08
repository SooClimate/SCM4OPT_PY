# SPDX-License-Identifier: GPL-3.0-or-later
"""SCM4OPT coupled forward model.

The modules are solved as a sequential time loop: every equation of step n depends
only on earlier equations of the same step or on earlier steps. Within step n:

  1. atmosphere   A(n) from the fluxes of n-1           -> CO2(n), D_CO2(n)
  2. chemistry    stocks (sinks of n-1), O3, EESC, aerosols (tatm of n-1)
  3. forcing      RF / ERF(n)                           -> scm_ftot(n)
  4. DOECLIM      TL, TS, tas(n)
  5. chemistry    OH / photolysis with tas(n)           -> sinks(n), emeth(n)
  6. land         pools(n) from n-1, rates(n) with CO2(n) and deltem(n) -> LndFlux(n)
  7. ocean        sub-steps with D_sst(n)               -> SeaFlux(n)
Fluxes, sinks and emeth of step n enter the stocks at n+1.

Usage (from the directory that contains scm4opt/):
    python3 -m scm4opt [--flag=value ...] [--rout3=<dir>]
with --flag=value options: the fields of config.RunConfig and its option classes
(e.g. --psce=SSP1_19 --cm6mdl=MIROC6; full list in docs/options.md of the repository).
--rout3 writes the model report (report.py) as <dir>/<rname>_<case>_<ctag>.csv
--cout5=<dir> writes the contribution report as
<dir>/<rgn>/COMB_<psrc>_<psce>_<ems>_<csec>_<case>_<ctag>.csv (report.write_cout5_csv)
and the RCMIP3 submission rows as SCM4OPTv40_rcmip_phase3_<scenario>_<case>.csv

Scenario drivers:
  --scen=contrib      emission-driven contribution runs (default); optionally --fix_conc
  --scen=contrib_rfc  prescribed forcing components -> ERF -> DOECLIM (run_rfc)
  --scen=rcmip3       RCMIP3 experiments, --rname=<exp> sets the time range (rcmip3_data.py);
                      optional --load_conc=all|nco2:
                        all   CO2, CH4, N2O and the AGAGE-list halogens prescribed
                        nco2  as all, but CO2 stays emission-driven
                      --load_AGAGE / --load_NOAA overwrite them with observations

Examples:
  # contrib
  python3 -m scm4opt --scen=contrib --psrc=IAMC --psce=SSP1_19
  python3 -m scm4opt --scen=contrib --psce=SSP1_19 --cm6mdl=MIROC6 --rout3=out/
  # --fix_conc=1 needs data/contrib/<hsrc>_<psrc>/conc/<psce>_WORLD.csv
  python3 -m scm4opt --scen=contrib --psce=SSP1_19 --fix_conc=1
  # contribution of 0.1 % of the 2020 BC emissions (industrial + land use), Carbon Monitor CO2
  python3 -m scm4opt --scen=contrib --use_cm=1 --minus_ems=1 --rdc_ems=bc \\
      --rdc_mix=1 --tyear=2020 --ems=bc --ctag=minus_ems --cout5=out/

  # contrib_rfc (forcing data in <fol>/rfc_<X>/..._all.csv, one ensemble member)
  python3 -m scm4opt --scen=contrib_rfc --fol=<folder> --case=000000
  python3 -m scm4opt --scen=contrib_rfc --fol=<folder> --case=000007 \\
      --minus_rfc=rfc_HALO_cfc12 --tyear=2000 --fraction=0.5

  # rcmip3
  python3 -m scm4opt --scen=rcmip3 --rname=esm-ssp585 --rout3=out/
  python3 -m scm4opt --scen=rcmip3 --rname=ssp585 --load_conc=all --rout3=out/
  python3 -m scm4opt --scen=rcmip3 --rname=historical --load_conc=nco2 \\
      --load_AGAGE=1 --load_NOAA=1

Ocean carbon cycle (--ocean_model):
  osc     OSCAR-type mixed-layer ocean (default)
  hector  ocean_hector.py (Hector v1.0 four-box ocean), with
          --cm6mdl calibration from data/CMIP6/ocean_gcm_est.csv and optional --same_alk=1
  python3 -m scm4opt --scen=rcmip3 --rname=ssp585 --ocean_model=hector --rout3=out/

Reference compatibility: --ref_compat=1 (default) reproduces the SCM4OPT v4.1 reference
results including their known quirks; --ref_compat=0 uses the corrected behaviour
(ocean carbon mass balance, Hector tcre rates, ocean heat diagnostics, RCMIP3 heat
export and yearly means; README: Reference compatibility).

Not supported: --use_ncycle (the N-cycle module is not implemented), --scen=ssp1..5.
"""

import sys
from dataclasses import fields, replace as dc_replace

import numpy as np

from ..physics.atmosphere import (AtmosphereDrivers, atmosphere_step, compatible_emissions,
                         load_atmosphere_params)
from ..physics.chemistry import (GWP_SUMS, ChemDrivers, ChemFinishDrivers, ChemStep, chemistry_finish,
                        chemistry_step, gwp_sums, load_chem_params)
from ..core.config import RunConfig
from ..core.constants import PPM2GTC
from ..physics.doeclim import (DoeclimDrivers, DoeclimStep, delsst, doeclim_step, glue, load_doeclim_params,
                      scm_ftot)
from ..physics.forcing import (ForcingDrivers, ForcingStep, forcing_from_data, forcing_step,
                      load_forcing_params, pi_reference)
from ..io.inputs import load_inputs
from ..physics.land import LandRates, Start1850, deltem, land_step, load_land_params
from ..physics.ocean_models import OceanDrivers, get_ocean_model
from ..core.errors import ModelBoundsError
from ..core.version import __version__

_UNSUPPORTED_SCEN = ("inv_rcmip", "ssp1", "ssp2", "ssp3", "ssp4", "ssp5")


def load_params(cfg, nsteps):
    """All module parameters for one configuration."""
    return dict(
        atmosphere=load_atmosphere_params(cfg),
        chem=load_chem_params(cfg),
        forcing=load_forcing_params(cfg),
        doeclim=load_doeclim_params(cfg, nsteps),
        land=load_land_params(cfg),
        ocean=get_ocean_model(cfg.ocean.ocean_model).load_params(cfg),
    )


def co2_pulse_shape(t, year):
    """Weights per step of a 1 GtC pulse in `year`: an annual value interpolated linearly
    to the steps (a triangle over the 11 steps around year.0, as the esm-pi-CO2pulse input),
    divided by the 6 steps per year, so that the weights sum to 1."""
    k = np.rint((np.asarray(t.tval, dtype=float) - year) * 6)
    return np.where(np.abs(k) < 6, (1 - np.abs(k) / 6) / 6, 0.0)


def apply_co2_emissions(inp):
    """--co2_compat_from and --co2_pulse: the CO2 fossil emissions of an emission-driven
    run. With --co2_compat_from=<rname> the same member is first run concentration-driven
    for <rname> (--load_conc=all) and its compatible emissions (scm_eind_co2_compat) replace
    the input; the atmospheric pool then starts at that run's first-step CO2, so the
    emission-driven run reproduces its concentrations. With --co2_branch_cum=<PgC> they are
    used until their cumulative sum (with land use) reaches that amount, the step reaching it
    cut to the exact amount, and 0 after (the run of <rname> may be shorter, e.g. 1pctCO2 to
    2100 for esm-1pct-brch-*PgC to 2500). --co2_pulse adds the pulse.
    Returns the inputs unchanged when neither option is set."""
    import dataclasses
    cfg = inp.cfg
    if not cfg.co2_compat_from and not cfg.co2_pulse:
        return inp
    co2 = inp.gi("co2")
    eind = inp.eind.copy()
    if cfg.co2_compat_from:
        if cfg.load_conc == "all" or cfg.fix_conc:
            raise ValueError("--co2_compat_from needs emission-driven CO2 (--load_conc=nco2)")
        ref_cfg = dataclasses.replace(cfg, rname=cfg.co2_compat_from, load_conc="all",
                                      co2_compat_from=None, co2_pulse=None, rout3=None,
                                      cout5=None, co2_conc_initial=None)
        ref_inp = load_inputs(ref_cfg)
        if ref_inp.t.n != inp.t.n and not (cfg.co2_branch_cum and ref_inp.t.n < inp.t.n):
            raise ValueError(f"--co2_compat_from={cfg.co2_compat_from}: {ref_inp.t.n} steps, "
                             f"{cfg.rname} has {inp.t.n}")
        ref = run(ref_inp.cfg, ref_inp)
        if cfg.co2_branch_cum:
            tot = ref["scm_ems_co2_compat"]         # GtC per step, with land use
            cum = np.cumsum(tot)
            k = int(np.argmax(cum >= cfg.co2_branch_cum))
            if cum[k] < cfg.co2_branch_cum:
                raise ValueError(f"--co2_branch_cum={cfg.co2_branch_cum}: {cfg.co2_compat_from} "
                                 f"reaches {cum[-1]:.1f} PgC only")
            e = np.zeros(inp.t.n)
            e[:k] = tot[:k]
            e[k] = cfg.co2_branch_cum - (cum[k - 1] if k else 0.0)
            eind[:, co2] = e - inp.elnd[:, co2]
        else:
            eind[:, co2] = ref["scm_eind_co2_compat"]
        cfg = dataclasses.replace(cfg, co2_conc_initial=float(ref["scm_atmoCO2"][0]))
    if cfg.co2_pulse:
        eind[:, co2] += cfg.co2_pulse * co2_pulse_shape(inp.t, cfg.co2_pulse_year)
    ems = inp.ems.copy()
    ems[:, co2] = eind[:, co2] + inp.elnd[:, co2]
    return dataclasses.replace(inp, cfg=cfg, eind=eind, ems=ems)


RAMP_TCRE_FROM = "esm-flat10"           # 10 PgC/yr: 1000 PgC at year 100
RAMP_START = 1850
RAMP_UP_CUT = 50                        # years per K of the first ramp-up search pass
RAMP_CHUNK = 50                         # years added per further search pass


def annual_mean(t, x):
    """Years and annual means of a step series (steps y.0 .. y.833 make year y)."""
    yr = np.floor(np.asarray(t.tval, dtype=float) + 1e-6).astype(int)
    years = np.unique(yr)
    return years, np.bincount(yr - years[0], weights=x) / np.bincount(yr - years[0])


def gwl_year(years, tas, level, first, above=True):
    """First year >= first whose 31-year centred mean of tas is >= level (above) or
    < level; None if there is none (a full window is needed)."""
    m31 = np.convolve(tas, np.ones(31) / 31, mode="valid")   # centred on years[15:-15]
    yc = years[15:len(years) - 15]
    hit = (m31 >= level) if above else (m31 < level)
    hit &= yc >= first
    return int(yc[hit][0]) if hit.any() else None


def apply_co2_ramp(inp):
    """--ramp_warming / --ramp_rate (TIPMIP esm-up2p0 family): the CO2 fossil emissions of
    a ramp-up at a constant rate from 1850, optionally stopped at a warming level
    (--ramp_gwl) and followed by a ramp-down (--ramp_down_after, --ramp_down_gwl).
    The model is causal, so the branch years are found by full reruns of the same member:
    the run without CO2 emissions (pre-industrial reference: the mean of 1850-1880), the
    ramp-up (year Y of --ramp_gwl), the ramp-down from Y + 1 + ramp_down_after (year Z of
    --ramp_down_gwl). Emissions are 0 after Y, and after Z. Each search pass runs the
    ramp only up to a cut c (0 after it), extended in steps of RAMP_CHUNK years until the
    year is found at or before c - 15: the 31-year mean there is that of the open-ended
    ramp, which would leave the model's bounds in the hottest members (ramp-up beyond
    10 K) and in all members (ramp-down far below pre-industrial CO2). The first cut of the
    ramp-up is the nominal year of --ramp_gwl at 2 K per century.
    Returns the inputs unchanged when neither option is set."""
    import dataclasses
    cfg = inp.cfg
    if cfg.ramp_warming is None and cfg.ramp_rate is None:
        return inp
    if cfg.load_conc == "all" or cfg.fix_conc:
        raise ValueError("--ramp_warming needs emission-driven CO2")
    if cfg.ramp_down_after is not None and cfg.ramp_gwl is None:
        raise ValueError("--ramp_down_after needs --ramp_gwl")
    plain = dict(ramp_warming=None, ramp_rate=None, ramp_gwl=None, ramp_down_after=None,
                 co2_compat_from=None, co2_pulse=None, rout3=None, cout5=None)
    rate = cfg.ramp_rate
    if rate is None:                    # TCRE of the member's esm-flat10
        ref_inp = load_inputs(dataclasses.replace(cfg, rname=RAMP_TCRE_FROM, **plain))
        years, tas = annual_mean(ref_inp.t, run(ref_inp.cfg, ref_inp)["scm_tatm"])
        tcre = tas[(years >= 1940) & (years <= 1960)].mean() - tas[years == 1850][0]
        rate = 10.0 * cfg.ramp_warming / tcre
        cfg = dataclasses.replace(cfg, ramp_rate=float(rate))

    co2 = inp.gi("co2")
    yr = np.floor(np.asarray(inp.t.tval, dtype=float) + 1e-6).astype(int)

    def with_ems(e):                    # e: PgC/yr per step
        eind = inp.eind.copy()
        eind[:, co2] = e / 6
        ems = inp.ems.copy()
        ems[:, co2] = eind[:, co2] + inp.elnd[:, co2]
        return dataclasses.replace(inp, cfg=cfg, eind=eind, ems=ems)

    def tas_of(e):
        i = with_ems(e)
        return annual_mean(i.t, run(i.cfg, i)["scm_tatm"])

    def search(e, first, value, level, above, cut):
        """First year >= first of the 31-year mean crossing level with e = value from
        first to the cut; returns it and e with the value up to that year."""
        e = e.copy()
        while True:
            if cut - 15 > yr[-1]:
                raise ValueError(f"--ramp_gwl={cfg.ramp_gwl} / --ramp_down_gwl="
                                 f"{cfg.ramp_down_gwl}: not reached by {yr[-1] - 15}")
            e[yr >= first] = np.where(yr[yr >= first] <= cut, value, 0.0)
            years, tas = tas_of(e)
            y = gwl_year(years, tas - t_pi, level, first, above)
            if y is not None and y <= cut - 15:
                e[yr >= first] = np.where(yr[yr >= first] <= y, value, 0.0)
                return y, e
            cut += RAMP_CHUNK

    e = np.where(yr >= RAMP_START, rate, 0.0)
    if cfg.ramp_gwl is not None:
        years, pi = tas_of(np.zeros(len(yr)))
        t_pi = pi[(years >= RAMP_START) & (years <= RAMP_START + 30)].mean()
        y, e = search(e, RAMP_START, rate, cfg.ramp_gwl, True, RAMP_START - 1 + int(RAMP_UP_CUT * cfg.ramp_gwl))
        if cfg.ramp_down_after is not None:
            d = y + 1 + cfg.ramp_down_after
            _, e = search(e, d, -rate, cfg.ramp_down_gwl, False, d + RAMP_CHUNK - 1)
    return with_ems(e)


def ramp_years(inp):
    """Summary of a --ramp_warming pathway: rate, last ramp-up year, ramp-down years."""
    e = inp.eind[:, inp.gi("co2")] * 6
    yr = np.floor(np.asarray(inp.t.tval, dtype=float) + 1e-6).astype(int)
    up, dn = yr[e > 0], yr[e < 0]
    s = f"rate {inp.cfg.ramp_rate:.4f} PgC/yr, up {up[0]}-{up[-1]}"
    return s + (f", down {dn[0]}-{dn[-1]}" if len(dn) else "")


def apply_co2_pi(inp):
    """--co2_rf_pi / --co2_carbon_pi without --co2_pi: with CO2 prescribed, co2_pi is the CO2
    of the piControl input (the concentration the experiments start from); emission-driven,
    run() uses co2_0. Returns the inputs unchanged otherwise."""
    import dataclasses
    cfg = inp.cfg
    co2_prescribed = cfg.load_conc == "all" or cfg.fix_conc
    if not (cfg.co2_rf_pi or cfg.co2_carbon_pi) or cfg.co2_pi is not None or not co2_prescribed:
        return inp
    return dataclasses.replace(inp, cfg=dataclasses.replace(cfg, co2_pi=pi_control_co2(cfg)))


def pi_control_co2(cfg):
    """The CO2 of the piControl input [ppm] (first step), with the options of cfg."""
    import dataclasses
    ref_cfg = dataclasses.replace(cfg, rname="piControl", co2_rf_pi=False, co2_carbon_pi=False,
                                  rout3=None, cout5=None)
    ref_inp = load_inputs(ref_cfg)
    return float(ref_inp.conc.D_CO2[0] + load_params(ref_cfg, ref_inp.t.n)["chem"].co2_0)


def run(cfg=None, inp=None):
    """Run the coupled model. Returns {variable name: array over t}.

    Per-gas, per-box and per-region variables have extra trailing dimensions
    (e.g. chm_D_HALO is (N, 48), ocn_D_CSURF_sub is (N, 8, nsub)).
    """
    inp = inp or load_inputs(cfg or RunConfig())
    cfg = inp.cfg                       # resolved (rcmip3 overrides, time horizon)
    if cfg.use_ncycle:
        raise NotImplementedError("--use_ncycle: the N-cycle module is not implemented yet")
    if cfg.scen in _UNSUPPORTED_SCEN:
        raise NotImplementedError(f"--scen={cfg.scen} is not supported by the coupled run")
    if cfg.scen == "contrib_rfc":
        return run_rfc(cfg, inp)
    if cfg.fix_conc and (cfg.scen != "contrib" or cfg.load_conc):
        raise ValueError("--fix_conc is defined for --scen=contrib without --load_conc")
    N = inp.t.n
    pc_ = inp.conc                      # prescribed concentrations, or None
    P = load_params(cfg, N)
    pa, pc, pf, pl, po = P["atmosphere"], P["chem"], P["forcing"], P["land"], P["ocean"]
    doe = None                          # DoeclimState
    gi, halo_idx, ico2, ibc = inp.gi, inp.halo_idx, inp.gi("co2"), inp.gi("bc")
    om = get_ocean_model(cfg.ocean.ocean_model)       # ocean plug-in (ocean_models.py)

    rec = {k: [] for k in ("chem", "forcing", "doeclim", "land", "ocean")}
    scm = {k: np.zeros(N) for k in ("atmo_pool", "atmoCO2", "D_CO2", "tatm", "sst", "deltem",
                                    "delsst", "cca", "ftot")}
    chem = land = ocean = None
    d_co2_pi = 0.0 if cfg.co2_pi is None else cfg.co2_pi - pc.co2_0   # --co2_rf_pi, --co2_carbon_pi
    s1850 = Start1850(pl, inp.t.index("1850") if cfg.first_year == 1750 else None)
    # --carbon_dtemp: step of the temperatures read by the carbon cycle (0 without it)
    dtc = (np.where(np.asarray(inp.t.tval) >= cfg.carbon_dtemp_year - 1e-6, cfg.carbon_dtemp, 0.0)
           if cfg.carbon_dtemp else np.zeros(N))
    dts = np.zeros(N)                   # step of scm_D_sst: alpha * dtc, alpha = sst / tatm of
    for n in range(N):                  # the step before the first one (set in the loop)
        # 1. atmosphere (scm_ATMOEQ, scm_ATMOCO2EQ, scm_D_CO2_EQ)
        if cfg.load_conc == "all":      # CO2 prescribed
            co2 = pc_.D_CO2[n] + pc.co2_0
            A = co2 * PPM2GTC
        else:
            A = atmosphere_step(pa, None if n == 0 else scm["atmo_pool"][n - 1],
                                None if n == 0 else AtmosphereDrivers(
                                    inp.eind[n, ico2], chem.emeth, ocean.atmoSeaFlux,
                                    land.atmoLndFlux))
            # --fix_conc: CO2 prescribed, the pool stays emission-driven (diagnostic only)
            co2 = inp.fix_co2[n] + pc.co2_0 if cfg.fix_conc else A / PPM2GTC
        if co2 < 1 or (not cfg.load_conc and not 1 <= A <= 1e5):
            raise ModelBoundsError("scm_atmo_pool / scm_atmoCO2", A if co2 >= 1 else co2,
                                  "pool [1, 1e5] GtC, CO2 >= 1 ppm")
        d_co2 = co2 - pc.co2_0
        scm["atmo_pool"][n], scm["atmoCO2"][n], scm["D_CO2"][n] = A, co2, d_co2
        scm["cca"][n] = 0.0 if n == 0 else scm["cca"][n - 1] + inp.ems[n - 1, ico2]

        # 2. chemistry, temperature-independent part
        tatm_prev = scm["tatm"][n - 1] if n else 0.0
        presc = None if pc_ is None else (pc_.D_CH4[n], pc_.D_N2O[n], pc_.D_HALO[n],
                                          pc_.halo_mask)
        chem = chemistry_step(pc, chem, ChemDrivers(inp.ems[n], inp.ems_1850, gi, halo_idx,
                                                    tatm_prev, presc))

        # 3. forcing (--co2_rf_pi: the CO2 forcing sees the pre-industrial CO2)
        d_co2_rf = d_co2_pi if cfg.co2_rf_pi else d_co2
        fd = ForcingDrivers(d_co2_rf, chem, inp.ems[n, ibc], inp.land_cover[n], inp.rf_con[n],
                            inp.rf_volc[n], inp.rf_solar[n], inp.rf_dust[n], pc.d_ebb_bc)
        if cfg.pi_ref and n == 0:       # --pi_ref: forcing relative to the pre-industrial state:
            # the first step, but with CO2 prescribed the CO2 of piControl (abrupt-*: the first
            # step is already perturbed); emission-driven, the first step is the initial pool
            if cfg.load_conc == "all" or cfg.fix_conc:
                co2_pi = cfg.co2_pi if cfg.co2_pi is not None else pi_control_co2(cfg)
                fd0 = dc_replace(fd, d_co2=co2_pi - pc.co2_0)
            else:
                fd0 = fd
            pi_ref = pi_reference(pf, pc, forcing_step(pf, fd0), chem)
        if cfg.pi_ref:
            fd = dc_replace(fd, pi_ref=pi_ref)
        f = forcing_step(pf, fd)
        scm["ftot"][n] = scm_ftot(f, cfg.co2_only)

        # 4. DOECLIM
        doe = doeclim_step(P["doeclim"], doe, DoeclimDrivers(scm["ftot"][n]))
        d = doe.out
        g = glue(P["doeclim"], d)
        scm["tatm"][n], scm["sst"][n] = g["scm_tatm"], g["scm_sst"]
        scm["delsst"][n] = delsst(scm["sst"][n - 1] if n else 0.0,
                                  scm["sst"][n - 2] if n > 1 else 0.0, n)

        # 5. chemistry sinks and CH4 oxidation (scm_D_tatm = doe_tas)
        chem = chemistry_finish(pc, chem, ChemFinishDrivers(inp.ems[n], gi, g["scm_D_tatm"]))

        if dtc[n] and not dts[n - 1]:   # first step: SST pattern of the member's warming
            dts[n:] = dtc[n:] * scm["sst"][n - 1] / scm["tatm"][n - 1]

        # --co2_carbon_pi: land and ocean see the pre-industrial CO2
        co2_c, d_co2_c = ((pc.co2_0 + d_co2_pi, d_co2_pi) if cfg.co2_carbon_pi
                          else (co2, d_co2))

        # 6. land (scm_DELTEMEQ: from scm_tatm at n-1 and n-2)
        scm["deltem"][n] = deltem(scm["tatm"][n - 1] if n else 0.0,
                                  scm["tatm"][n - 2] if n > 1 else 0.0, n) + dtc[n]
        land = land_step(pl, land, s1850.drivers(n, co2_c, scm["deltem"][n], inp.elnd[n, ico2]))

        # 7. ocean (the selected plug-in uses the drivers it needs)
        ocean = om.step(po, ocean, OceanDrivers(co2=co2_c, d_co2=d_co2_c, tatm=g["scm_tatm"] + dtc[n],
                                                d_sst=g["scm_D_sst"] + dts[n]))

        for k, v in (("chem", chem), ("forcing", f), ("doeclim", d), ("land", land),
                     ("ocean", ocean)):
            rec[k].append(v)

    out = _collect(rec, scm, pc, om)
    if cfg.carbon_dtemp:                # report the climate the carbon cycle was given
        out["scm_tatm"] = out["scm_tatm"] + dtc
        out["scm_sst"] = out["scm_sst"] + dts
    if cfg.load_conc == "all" or cfg.fix_conc:     # CO2 prescribed: compatible emissions
        out["scm_eind_co2_compat"] = compatible_emissions(
            out["scm_atmoCO2"] * PPM2GTC, out["scm_emeth"], out["scm_atmoSeaFlux"],
            out["scm_atmoLndFlux"])
        out["scm_ems_co2_compat"] = out["scm_eind_co2_compat"] + inp.elnd[:, ico2]
    return out


def run_rfc(cfg, inp):
    """--scen=contrib_rfc: prescribed forcing components -> ERF -> DOECLIM only;
    no carbon cycle or chemistry."""
    N = inp.t.n
    pf = load_forcing_params(cfg)
    pd_ = load_doeclim_params(cfg, N)
    doe = None
    d_ = inp.rfc_data
    fsteps, dsteps = [], []
    scm = {k: np.zeros(N) for k in ("ftot", "tatm", "sst")}
    for n in range(N):
        f = forcing_from_data(pf, {k: v[n] for k, v in d_.comp.items()}, d_.halo[n], d_.con[n])
        scm["ftot"][n] = f.erf_tot              # scm_ftot_EQ, contrib_rfc branch
        doe = doeclim_step(pd_, doe, DoeclimDrivers(scm["ftot"][n]))
        d = doe.out
        g = glue(pd_, d)
        scm["tatm"][n], scm["sst"][n] = g["scm_tatm"], g["scm_sst"]
        fsteps.append(f)
        dsteps.append(d)
    out = _stack(fsteps, ForcingStep, "") | _stack(dsteps, DoeclimStep, "doe_")
    for k in ("rfc_CO2_Cbar", "rfc_CH4_Mbar", "rfc_N2O_Nbar", "rfc_LCC_rgn", "rfc_LCC_lnd"):
        out.pop(k, None)                        # not defined in the contrib_rfc branch
    out |= {f"scm_{k}": v for k, v in scm.items()}
    return out


def run_erf(cfg, ftot, doe_params=None):
    """DOECLIM alone, driven by a prescribed total ERF (W/m2, one value per step) from
    equilibrium (zero anomalies at the first step); no carbon cycle, chemistry or other
    forcing, and no efficacy applied to the ERF. Used by api.run_erf_driven.
    doe_params : DoeclimParams for len(ftot) steps (default: loaded from cfg)
    Returns the DOECLIM outputs (doe_*) and scm_ftot, scm_tatm, scm_sst, erf_tot."""
    ftot = np.asarray(ftot, dtype=float)
    N = len(ftot)
    pd_ = doe_params or load_doeclim_params(cfg, N)
    doe = None
    dsteps = []
    scm = {k: np.zeros(N) for k in ("tatm", "sst")}
    for n in range(N):
        doe = doeclim_step(pd_, doe, DoeclimDrivers(ftot[n]))
        d = doe.out
        g = glue(pd_, d)
        scm["tatm"][n], scm["sst"][n] = g["scm_tatm"], g["scm_sst"]
        dsteps.append(d)
    out = _stack(dsteps, DoeclimStep, "doe_")
    out |= {f"scm_{k}": v for k, v in scm.items()}
    out["scm_ftot"] = ftot
    out["erf_tot"] = ftot
    return out


def _stack(steps, cls, prefix):
    return {prefix + f.name: np.array([getattr(s, f.name) for s in steps]) for f in fields(cls)}


def _collect(rec, scm, pc, om):
    """Arrays named as the model variables."""
    out = {}
    out |= _stack(rec["chem"], ChemStep, "chm_")
    sums = [gwp_sums(pc, s.D_HALO) for s in rec["chem"]]
    out |= {f"chm_{k}": np.array([d[k] for d in sums]) for k in GWP_SUMS}
    out |= _stack(rec["forcing"], ForcingStep, "")
    out |= _stack(rec["doeclim"], DoeclimStep, "doe_")
    out |= _stack(rec["land"], LandRates, "lnd_")
    out |= om.collect(rec["ocean"])
    # glue variables of the coupled model
    out |= {f"scm_{k}": v for k, v in scm.items()}
    out["scm_D_tatm"] = out["doe_tas"]
    out["scm_D_sst"] = out["doe_temp_sst"]
    out["scm_emeth"] = out["chm_emeth"]
    oc = om.prefix                                  # ocn (OSCAR) or hct (Hector)
    out["scm_atmoSeaFlux"] = out[f"{oc}_atmoSeaFlux"]
    out["scm_atmoLndFlux"] = out["lnd_atmoLndFlux"]
    out["lnd_landSink"] = out["lnd_atmoLndFlux"]
    out["scm_terrest_pool"] = out["lnd_terrest_pool"]
    out["scm_ocn_surface_cpool"] = out[f"{oc}_surface_cpool"]
    out["scm_ocn_total_cpool"] = out[f"{oc}_total_cpool"]
    for k in ("D_CH4", "D_N2O", "D_CH4_lag", "D_HALO", "D_O3t", "D_O3s", "D_EESC", "D_SO4",
              "D_POA", "D_BC", "D_NO3", "D_SOA", "D_DUST", "D_SALT", "D_AERh"):
        out[f"scm_{k}"] = out[f"chm_{k}"]
    return out


def write_report(out, inp):
    """--rout3: the model report as CSV (+ the RCMIP3 template CSV)."""
    from ..io.report import build_report, write_rcmip_csv, write_report_csv
    cfg = inp.cfg
    rep = build_report(out, inp, load_doeclim_params(cfg, inp.t.n))
    paths = [write_report_csv(rep, inp, cfg.rout3)] if cfg.report_csv else []
    if cfg.rcmip_csv:
        paths.append(write_rcmip_csv(rep, inp, cfg.rout3))
    return paths




def main(argv):
    from ..core.config import config_from_flags
    from ..core.version import version_line
    if argv[:1] in (["--version"], ["-V"]):
        print(version_line())
        return
    inp = load_inputs(config_from_flags(argv))
    cfg = inp.cfg
    inp = apply_co2_pi(apply_co2_ramp(apply_co2_emissions(inp)))
    cfg = inp.cfg
    if cfg.ramp_rate is not None:
        print(f"  ramp: {ramp_years(inp)}")
    out = run(cfg, inp)
    t = inp.t
    if cfg.rout3:
        if cfg.scen == "contrib_rfc":
            raise ValueError("--rout3 needs the full model; contrib_rfc has no carbon cycle")
        for path in write_report(out, inp):
            print(f"  wrote {path}")
    if cfg.cout5:
        if cfg.scen == "contrib_rfc":
            raise ValueError("--cout5 needs the full model; contrib_rfc has no carbon cycle")
        from ..io.report import build_report, write_cout5_csv
        rep = build_report(out, inp, load_doeclim_params(cfg, t.n))
        print(f"  wrote {write_cout5_csv(out, rep, inp)}")
    label = f"rname={cfg.rname} load_conc={cfg.load_conc}" if cfg.scen == "rcmip3" else f"psce={cfg.psce}"
    print(f"SCM4OPT Python {__version__}: scen={cfg.scen} {label} cm6mdl={cfg.cm6mdl} "
          f"steps={t.n} ({t.labels[0]}-{t.labels[-1]})")
    for y in dict.fromkeys((t.labels[0], "1850", "1900", "2000", "2020", "2050", "2100", "2300", "2500",
                            t.labels[-1])):
        if y in t.labels:
            i = t.index(y)
            co2 = (f"CO2 {out['scm_atmoCO2'][i]:8.3f} ppm  " if "scm_atmoCO2" in out else "")
            print(f"  {y}: {co2}tatm {out['scm_tatm'][i]:7.4f} K"
                  f"  ftot {out['scm_ftot'][i]:7.4f} W/m2")


if __name__ == "__main__":
    main(sys.argv[1:])
