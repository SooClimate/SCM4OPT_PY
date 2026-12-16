# SPDX-License-Identifier: GPL-3.0-or-later
"""Run configuration: the model's --name=value options.

Defaults are the standard configuration for --scen=contrib.
"""

import dataclasses
import os
import sys
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

# Data locations
#   PACKAGE_DATA_DIR  <package>/data/: in the exported repository the one data folder
#                     (parameter tables shipped with the package + scenario inputs);
#                     absent in the development tree
#   DAT_DIR           where inputs are read: the SCM4OPT_DATA environment variable, else
#                     dat/ next to the package if it exists (development tree),
#                     else PACKAGE_DATA_DIR (exported repository)
PACKAGE_ROOT = Path(str(files(__package__.split(".")[0])))
PACKAGE_DATA_DIR = PACKAGE_ROOT / "data"
REPO_DIR = PACKAGE_ROOT.parent
DAT_DIR = Path(os.environ.get("SCM4OPT_DATA")
               or (REPO_DIR / "dat" if (REPO_DIR / "dat").is_dir() else PACKAGE_DATA_DIR))
TRUNK_DIR = REPO_DIR                      # former name, kept for old scripts


def n_steps(cfg):
    """Number of model steps (1/6 yr) of a configuration, first_year..last_year inclusive
    plus the tail steps (after the scenario's own horizon is applied, see resolve)."""
    cfg = resolve(cfg)
    return (cfg.last_year - cfg.first_year) * 6 + 1 + tail_steps(cfg)


def tail_steps(cfg):
    """Steps run after last_year.0 (last_year.167 .. last_year.833): 5 with --scen=rcmip3 and
    --last_year_mean (default), so that the last year's annual means and sums cover the whole
    year; else 0. They change no earlier step."""
    return 5 if cfg.scen == "rcmip3" and cfg.last_year_mean else 0


def data_path(dat_dir, *parts):
    """dat_dir/<parts> if it exists, else the copy shipped in PACKAGE_DATA_DIR, else
    dat_dir/<parts> (so a missing file is reported under the user's data directory)."""
    p = Path(dat_dir).joinpath(*parts)
    if p.exists():
        return p
    q = PACKAGE_DATA_DIR.joinpath(*parts)
    return q if q.exists() else p


@dataclass(frozen=True)
class ChemOptions:
    """Chemistry model choices (the --<process>_mdl options).

    Field names are the option names (e.g. --OHSNKfct_mdl=lin); defaults are the
    standard configuration.
    """
    OHSNK_mdl: str = "CMAM"                 # CH4 OH lifetime (tau_CH4_OH0)
    OHSNKfct_mdl: str = "log"               # OH dependence on NOx/CO/VOC: log | lin
    OHSNKtrans_mdl: str = "Oslo-CTM3"       # OH sensitivities
    HVSNK_mdl: str = "G2d"                  # N2O photolysis lifetime
    HVSNKtrans_mdl: str = "G2d"             # photolysis sensitivities
    HVSNKcirc_mdl: str = "CAM-35"           # age-of-air sensitivity
    O3Temis_mdl: str = "mean-OxComp"        # tropospheric O3 vs emissions
    O3Tclim_mdl: str = "CESM-CAM-superfast" # tropospheric O3 vs climate
    O3Strans_mdl: str = "LMDZrepro"         # stratospheric O3
    O3Snitrous_mdl: str = "Daniel2010-lin"  # stratospheric O3 vs N2O
    O3Sfracrel_mdl: str = "Engel2017"       # fractional release for EESC
    POAconv_mdl: str = "default"            # OC -> POM conversion
    POAload_mdl: str = "CSIRO-Mk360"
    SO4load_mdl: str = "MIROC-CHEM"
    BCload_mdl: str = "MIROC-CHEM"
    NO3load_mdl: str = "Hauglustaine2014"
    SOAload_mdl: str = "GFDL-AM3"
    DUSTload_mdl: str = "CSIRO-Mk360"
    SALTload_mdl: str = "GFDL-AM3"
    solub_mdl: str = "Lamarque2011"         # aerosol solubility (cloud forcing)


@dataclass(frozen=True)
class OceanOptions:
    """Ocean model choices (OSCAR ocean; option names).

    Defaults are the standard configuration: BD-model surface box model, CO2SysPower
    carbonate chemistry, MPI-ESM-LR mixed-layer response and pco2 weights 0/0/1.
    v_osn_model, mod_OSNKchem, mod_OSNKtrans and the three pco2_w_* weights can all be
    set from the command line.
    """
    v_osn_model: str = "BD-model"       # surface box model: HILDA | BD-model | 2D-model | 3D-model
    mod_OSNKchem: str = "CO2SysPower"   # carbonate chemistry: CO2SysPower | CO2SysPade | (else) Poly
    mod_OSNKtrans: str = "MPI-ESM-LR"   # mixed-layer response when --cm6mdl is unset
    pco2_form: str | None = None        # --pco2_form=Poly|Pade|Power, overrides mod_OSNKchem
    pco2_w_poly: float | None = 0.0     # weights override both (None = not set); normalised
    pco2_w_pade: float | None = 0.0
    pco2_w_power: float | None = 1.0
    ocn_nsub: int = 4                   # Euler sub-steps per model step
    ocean_model: str = "osc"            # --ocean_model=osc (OSCAR ocean, default) |
                                        #   hector (Hector v1.0 ocean, ocean_hector.py)
    same_alk: bool = False              # --same_alk (hector): one alkalinity for all boxes
    hector_tcre_rates: bool = False     # hector, --scen=tcre|tcre2: recompute the k-rates
                                        #   from the tcre transports (default: keep them)


@dataclass(frozen=True)
class ForcingOptions:
    """Forcing model choices (the --<process>_mdl options; standard defaults)."""
    O3Tradeff_mdl: str = "IPCC-AR5"        # tropospheric O3 radiative efficiency
    O3Sradeff_mdl: str = "IPCC-AR4"        # stratospheric O3 radiative efficiency
    POAradeff_mdl: str = "mean-AeroCom2"
    SO4radeff_mdl: str = "mean-AeroCom2"
    BCradeff_mdl: str = "mean-AeroCom2"
    BCadjust_mdl: str = "CSIRO"            # BC semi-direct adjustment
    NO3radeff_mdl: str = "mean-AeroCom2"
    SOAradeff_mdl: str = "mean-AeroCom2"
    CLOUDerf_mdl: str = "mean-ACCMIP"      # aerosol-cloud interaction
    CLOUDpreind_mdl: str = "median"        # preindustrial hydrophilic aerosol: low | median | high
    ALBBCrf_mdl: str = "mean-ACCMIP"       # BC on snow
    ALBBCwarm_mdl: str = "median"          # BC-on-snow efficacy: low | median | high
    ALBLCwarm_mdl: str = "Jones2013"       # land-cover albedo efficacy
    PRECradfact_mdl: str = "Kvalevag2013"  # atmospheric absorption fractions (rfc_atm)
    ALBLCflux_mdl: str = "CERES"           # land-cover albedo: flux | albedo | cover datasets
    ALBLCalb_mdl: str = "GlobAlbedo"
    ALBLCcover_mdl: str = "ESA-CCI"


@dataclass(frozen=True)
class RunConfig:
    scen: str = "contrib"      # scenario driver: contrib | rcmip3 | contrib_rfc | tcre | tcre2
    psce: str = "SSP1_19"      # scenario name in the input file names
    psrc: str = "IAMC"         # scenario source
    hsrc: str = "COMB"         # historical source of the emission totals
    land: str | None = "LUC_BLUE"  # land-use CO2 source; None = keep co2l from the totals
    lcov: str = "LUH"          # land-cover source for the albedo forcing
    rgn: str = "WORLD"
    csec: str = "EMISS_IND"    # emission sector tag (used in the contrib_rfc file names)
    ems: str = "CO2"           # --ems: emission species tag of the contribution reports; unused otherwise

    cm6mdl: str | None = "NorESM2-MM"  # None = no --cm6mdl: MAGICC6 defaults
    rname: str | None = None   # RCMIP scenario name (--rname); switches a few model branches
    use_ncycle: bool = False   # --use_ncycle: N-cycle limitation of land NPP
    ch4rfc: str = "etminan"
    nat_grp: str | None = None # natural-forcing group; None = from rname
    # marginal-analysis period tmargin: at most one of these
    tproj: bool = False        # --tproj: 2023-2100
    thist: bool = False        # --thist: 1850-2022
    tyear: int | None = None   # --tyear=Y: the six steps of year Y
    byear: int | None = None   # --byear=Y: t.val < Y+1
    dyear: int | None = None   # --dyear=Y: Y+1 <= t.val < Y+11
    rdc_rfc: str | None = None # --rdc_rfc=rfc_volc|rfc_solar|rfc_DUST: zero it over tmargin
    rdc_lcc: str | None = None # --rdc_lcc=WORLD|<region>: hold 1850 land cover over tmargin
    zero_nature: bool = False  # --zero_nature: no volcanic, solar or dust forcing
    clim_sensi: float | None = None  # --clim_sensi: overrides DOECLIM's doe_t2co (ECS)
    doe_est: str = "doe_gcm_est"  # --doe_est=<name>: DOECLIM table dat/CMIP6/<name>.csv (e.g. a kappa-grid table)
    lnd_est: str = "land_gcm_est"  # --lnd_est=<name>: land table dat/CMIP6/<name>.csv (e.g. land_gcm_est_c4mip)
    ocn_est: str = "ocean_gcm_osc_est"  # --ocn_est=<name>: ocean table dat/CMIP6/<name>.csv (e.g. ocean_gcm_osc_est_gcb)
    doe_eff: float | None = None  # --doe_eff: efficacy of ocean heat uptake in DOECLIM (overrides the table)
    doe_rlam: float | None = None  # --doe_rlam: DOECLIM land/sea-surface sensitivity ratio (overrides the table)
    use_ssp534: bool = False   # --use_ssp534: no effect on DOECLIM since doe_gcm_est.csv
    co2_only: bool = False     # --co2_only: DOECLIM driven by rfc_CO2 instead of erf_tot
    load_conc: str | None = None  # --load_conc=all|nco2: prescribed concentrations;
                                  # "all" includes CO2, "nco2" keeps CO2 emission-driven
    load_AGAGE: bool = False   # --load_AGAGE: overwrite prescribed halogens with AGAGE data
    load_NOAA: bool = False    # --load_NOAA: overwrite prescribed CO2/CH4/N2O/SF6 with NOAA data
    fix_conc: bool = False     # --fix_conc (contrib): CO2 concentration prescribed from
                               # dat/contrib/<hsrc>_<psrc>/conc/<psce>_WORLD.csv
    co2_conc_initial: float | None = None  # --co2_conc_initial=<ppm> (former --co2_conc_1850):
                               # CO2 of the atmospheric pool at the first step (default 284, or
                               # 278.00745 with --first_year=1750); e.g. the prescribed first-year
                               # value, to rerun compatible emissions (scm_eind_co2_compat) exactly
    co2_compat_from: str | None = None  # --co2_compat_from=<rname> (--scen=rcmip3, CO2 emission-
                               # driven): the CO2 fossil emissions are replaced by the compatible
                               # emissions of the same member's concentration-driven run of
                               # <rname> (e.g. esm-hist-ext from hist-ext)
    co2_pulse: float | None = None  # --co2_pulse=<GtC>: CO2 pulse added to the fossil emissions in
                               # --co2_pulse_year, spread over the steps as an interpolated annual
                               # value (as the esm-pi-CO2pulse input); negative for a removal
    co2_pulse_year: int = 2027 # --co2_pulse_year: year of --co2_pulse
    co2_branch_cum: float | None = None  # --co2_branch_cum=<PgC> (with --co2_compat_from): the
                               # compatible emissions are used until their cumulative sum reaches
                               # this amount (the step reaching it is cut to the exact amount),
                               # then 0 (esm-1pct-brch-*PgC from 1pctCO2); the run of
                               # --co2_compat_from may then be shorter than this one
    co2_log: bool | None = None  # --co2_log=1|0: CO2 forcing in the logarithmic form
                               # 5.35*log(1 + D_CO2/CO2_init) with --ch4rfc=etminan (1), or
                               # Etminan (0). Default: by --rname (LOG_CO2_RNAMES); Myhre is
                               # always logarithmic
    pi_ref: bool | None = None # --pi_ref=1|0: idealised pre-industrial reference: the CO2, CH4,
                               # N2O, stratospheric H2O and the CH4/N2O parts of the O3 forcing
                               # relative to their first-step values, and the land regrowth
                               # relative to its pre-industrial value (so the land starts in steady
                               # state). Default: on for the RCMIP3 experiments without a
                               # historical period (rcmip3_data.RCMIP3_NO_1750), off otherwise
    ems_base0: bool = False    # --ems_base0=1: emission baseline of the aerosols and halogens 0
                               # (the pre-industrial value of the idealised inputs) instead of the
                               # first-step emissions, for inputs whose first step is not
                               # pre-industrial (esm-allGHG-flat10nc-zec and the flat0*-zec runs)
    carbon_dtemp: float | None = None  # --carbon_dtemp=<K>: step change of the temperatures the
                               # carbon cycle reads (land scm_deltem, Hector ocean scm_tatm) from
                               # --carbon_dtemp_year on; OSCAR ocean scm_D_sst gets alpha times the
                               # step, alpha = sst / tatm of the member in the year before (delta
                               # SST = alpha * delta GSAT); DOECLIM is unchanged, the reported
                               # scm_tatm / scm_sst include the step (hist-ext-climstep-carbon: 0.1)
    carbon_dtemp_year: int = 2027  # --carbon_dtemp_year: first year of --carbon_dtemp
    co2_rf_pi: bool = False    # --co2_rf_pi=1 (C4MIP bgc): the CO2 forcing sees the
                               # pre-industrial CO2 (co2_pi), the carbon cycle the actual CO2
    co2_carbon_pi: bool = False  # --co2_carbon_pi=1 (C4MIP rad): land and ocean see the
                               # pre-industrial CO2 (co2_pi), the forcing the actual CO2
    co2_pi: float | None = None  # --co2_pi=<ppm>: pre-industrial CO2 of --co2_rf_pi /
                               # --co2_carbon_pi; default: the piControl input CO2 with CO2
                               # prescribed (--load_conc=all), else co2_0 (esm-piControl)
    ramp_warming: float | None = None  # --ramp_warming=<K per century> (TIPMIP esm-up2p0 family,
                               # CO2 emission-driven): constant CO2 fossil emissions from 1850 of
                               # 10 * ramp_warming / TCRE PgC/yr (2: 20/TCRE), TCRE in K/EgC from the
                               # member's esm-flat10 (warming of years 1940-1960 over 1850)
    ramp_rate: float | None = None  # --ramp_rate=<PgC/yr>: the rate of --ramp_warming, given
    ramp_gwl: float | None = None  # --ramp_gwl=<K>: emissions 0 from the year after the 31-year
                               # centred mean of GSAT, relative to the member's pre-industrial
                               # mean (1850-1880 of the run without CO2 emissions), reaches ramp_gwl
    ramp_down_after: int | None = None  # --ramp_down_after=<years>: after that many years at 0,
                               # emissions of minus the rate until the 31-year mean falls below
                               # --ramp_down_gwl, 0 from the year after
    ramp_down_gwl: float = 0.0 # --ramp_down_gwl=<K>: end of the ramp-down (0: pre-industrial)
    lnd_fb_1850: str | None = None  # --first_year=1750: fert (default) starts the CO2 fertilisation
                               # in 1850, relative to the simulated 1850 CO2; both also starts the
                               # land temperature feedbacks in 1850; none applies them from 1750
    norgrwth_pre1850: str | None = None  # --first_year=1750: non-regrowing fraction of the land-use
                               # emissions before 1850 (default 1: no regrowth legacy of the
                               # 1750-1849 land use, as in the 1850 start); none = the model's
                               # fraction for all years
    fol: str | None = None     # --fol: forcing-data folder for --scen=contrib_rfc
    case: str | None = None    # --case: ensemble member of the contrib_rfc forcing data
    minus_rfc: str | None = None  # --minus_rfc=rfc_X: scale component X by (1-fraction) over tmargin
    fraction: float | None = None # --fraction: cnb_fraction (default 0.001)
    minus_ems: bool = False    # --minus_ems (contrib): reduce the --rdc_ems emissions over tmargin
    rdc_ems: str | None = None # --rdc_ems=<column>: co2i, co2l, co2n (taken from co2i), ch4, bc,
                               # ..., or a halogen; a column absent from the inputs stays 0
    rdc_mix: bool = False      # --rdc_mix: reduce <rdc_ems>i by fraction * (<rdc_ems>i + <rdc_ems>l)
    use_cm: bool = False       # --use_cm (contrib): Carbon Monitor CO2 (co2i) 2019-2025, the other
                               # emissions after 2022.833 held at their 2018-2022.833 mean to 2025
    reduce_after_cm: bool = False  # --reduce_after_cm: --minus_ems reduces the emissions after
                               # --use_cm (reference: before, so the Carbon Monitor values replace
                               # the reduced co2i of 2019-2025 and the reduction enters the means);
                               # also set by --ref_compat=0
    rout3: str | None = None   # --rout3=<dir>: output folder of the report (report.py)
    cout5: str | None = None   # --cout5=<dir>: contribution report (report.py, write_cout5_csv)
    ctag: str = "all"          # --ctag: tag in the report file name <rname>_<case>_<ctag>
    climate_model: str | None = None  # --climate_model: climate_model of the RCMIP3 rows
                                      # (default version.RCMIP_CLIMATE_MODEL)
    ref_compat: bool = True    # --ref_compat=0: corrected behaviour instead of the deliberate
                               # quirks kept for the SCM4OPT v4.1 reference results (README: Reference compatibility)
    doe_heat_ref: bool = False  # --doe_heat_ref=1 (with --ref_compat=1): ocean heat diagnostics
                               # and their RCMIP3 export as in the SCM4OPT v4.1 reference results;
                               # default: the corrected ones (README: Reference compatibility)
    temp_ref: bool = False     # --temp_ref=1: RCMIP3 Surface Air/Ocean Temperature Change at the
                               # start of each year, as in the SCM4OPT v4.1 reference results;
                               # default: annual means
    ems_ref: bool = False      # --ems_ref=1: RCMIP3 Emissions rows as yearly means over the steps,
                               # as in the SCM4OPT v4.1 reference results; default: the annual
                               # input values (report.INPUT_EMISSIONS)
    state_ref: bool = False    # --state_ref=1: RCMIP3 concentrations, effective radiative forcing
                               # and carbon pools at the start of each year, as in the SCM4OPT v4.1
                               # reference results; default: annual means (report.ANNUAL_MEAN_STATES)
    ch4_conc_ref: bool = False  # --ch4_conc_ref=1: RCMIP3 Atmospheric Concentrations|CH4 with the
                               # offset of output_mapping.csv (729 ppb, the Etminan reference) for
                               # every member, as in the SCM4OPT v4.1 reference results; default: the
                               # reference concentration of the member's CH4 forcing (--ch4rfc), so
                               # the reported CH4 is the one the model runs with
    last_year_mean: bool = True  # --scen=rcmip3: run the 5 steps after last_year.0 too (inputs
                               # a file has no value for are held at last_year, prescribed
                               # concentrations continue their last annual change), so that the last
                               # year's annual means cover the whole year; --last_year_mean=0:
                               # end at last_year.0 (the last year is then that single step)
    rcmip_csv: bool = True    # with --rout3, also write the RCMIP3 template CSV
    rcmip_compat_ems: bool = False  # --rcmip_compat_ems=1: where CO2 is prescribed, the RCMIP3
                               # rows Emissions|CO2 and Emissions|CO2|Fossil and Industry hold
                               # the compatible emissions (scm_ems_co2_compat, scm_eind_co2_compat)
                               # instead of the scenario's input emissions
    report_csv: bool = True    # with --rout3, write the per-step report CSV (~27 MB per run)
    first_year: int = 1850     # --first_year=1750 (--scen=rcmip3): extended run from 1750 with the
                               # "_1750" inputs (anomalies from 1750) and 1750 reference values
    last_year: int = 2100      # end of the --scen=contrib horizon
    chem: ChemOptions = field(default_factory=ChemOptions)
    ocean: OceanOptions = field(default_factory=OceanOptions)
    forcing: ForcingOptions = field(default_factory=ForcingOptions)
    dat_dir: Path = DAT_DIR


def nat_grp_of(cfg):
    """Natural-forcing group: explicit cfg.nat_grp, else from --rname."""
    if cfg.nat_grp is not None:
        return cfg.nat_grp
    from ..scenarios.rcmip3_data import NAT_GRP_BY_RNAME
    return NAT_GRP_BY_RNAME.get(cfg.rname, "default") if cfg.rname else "default"


# --scen=rcmip3 forces these options, whatever was passed
RCMIP3_FORCED = dict(psce="SSP2_45", lcov="LUH", hsrc="CEDS", psrc="IAMC", land="LUC_GCP")


def resolve(cfg):
    """The effective configuration: the rcmip3 overrides and time horizons."""
    import dataclasses
    check_first_year(cfg)
    y1750 = cfg.first_year == 1750      # defaults of the 1750-only land options
    cfg = dataclasses.replace(
        cfg, lnd_fb_1850=cfg.lnd_fb_1850 or ("fert" if y1750 else "none"),
        norgrwth_pre1850=cfg.norgrwth_pre1850 or ("1" if y1750 else "none"))
    if cfg.scen != "rcmip3":
        return cfg
    if not cfg.rname:
        raise ValueError("--scen=rcmip3 needs --rname")
    from ..scenarios.rcmip3_data import DEFAULT_LAST_YEAR, LAST_YEAR_BY_RNAME, RCMIP3_NO_1750
    return dataclasses.replace(cfg, **RCMIP3_FORCED,
                               last_year=LAST_YEAR_BY_RNAME.get(cfg.rname, DEFAULT_LAST_YEAR),
                               pi_ref=(cfg.rname in RCMIP3_NO_1750 if cfg.pi_ref is None
                                       else cfg.pi_ref))


def check_first_year(cfg):
    """--first_year: 1850, or 1750 with --scen=rcmip3; the 1750-only options need 1750."""
    if cfg.first_year not in (1850, 1750):
        raise ValueError(f"--first_year={cfg.first_year}: use 1850 or 1750")
    if cfg.first_year == 1750 and cfg.scen != "rcmip3":
        raise ValueError("--first_year=1750 is only available with --scen=rcmip3")
    from ..scenarios.rcmip3_data import RCMIP3_NO_1750
    if cfg.first_year == 1750 and cfg.rname in RCMIP3_NO_1750:
        raise ValueError(f"--first_year=1750: {cfg.rname} has no historical period; it is "
                         "run from 1850 only")
    if cfg.first_year != 1750:
        for name in ("lnd_fb_1850", "norgrwth_pre1850"):
            if getattr(cfg, name) not in (None, "none"):
                raise ValueError(f"--{name} is only available with --first_year=1750")
    if cfg.lnd_fb_1850 not in (None, "none", "fert", "both"):
        raise ValueError(f"--lnd_fb_1850={cfg.lnd_fb_1850!r}: use fert, both or none")


def rcmip_sfx(cfg):
    """Suffix of the RCMIP3 input files: "" (1850 start) or "_1750" (--first_year=1750)."""
    return "_1750" if cfg.first_year == 1750 else ""


def heat_ref(cfg):
    """Ocean heat diagnostics and their export as in the reference results: --doe_heat_ref=1,
    unless --ref_compat=0."""
    return cfg.ref_compat and cfg.doe_heat_ref


def config_from_flags(flags):
    """RunConfig from --name=value flags (RunConfig or ChemOptions fields)."""
    run, chem, ocean, forcing = {}, {}, {}, {}
    forcing_names = {f.name for f in dataclasses.fields(ForcingOptions)}
    run_names = {f.name for f in dataclasses.fields(RunConfig)}
    chem_names = {f.name for f in dataclasses.fields(ChemOptions)}
    ocean_names = {f.name for f in dataclasses.fields(OceanOptions)}
    for flag in flags:
        if not flag.startswith("--") or "=" not in flag:
            sys.exit(f"bad flag {flag!r}; use --name=value")
        name, value = flag[2:].split("=", 1)
        if name == "co2_conc_1850":     # former name
            name = "co2_conc_initial"
        if name in chem_names:
            chem[name] = value
        elif name in forcing_names:
            forcing[name] = value
        elif name in ocean_names:
            if name == "ocn_nsub":
                value = int(value)
            elif name in ("same_alk", "hector_tcre_rates"):
                value = value not in ("0", "")
            elif name.startswith("pco2_w_"):
                value = None if value.lower() == "none" else float(value)
            ocean[name] = value
        elif name in run_names:
            if name in ("first_year", "last_year", "tyear", "byear", "dyear", "co2_pulse_year",
                        "carbon_dtemp_year", "ramp_down_after"):
                value = int(value)
            elif name in ("clim_sensi", "fraction", "co2_conc_initial", "doe_eff", "doe_rlam",
                          "co2_pulse", "carbon_dtemp", "co2_pi", "ramp_warming", "ramp_rate", "co2_branch_cum",
                          "ramp_gwl", "ramp_down_gwl"):
                value = float(value)
            elif name == "dat_dir":
                from pathlib import Path
                value = Path(value)
            elif name in ("use_ncycle", "tproj", "thist", "zero_nature", "use_ssp534", "co2_only",
                          "co2_rf_pi", "co2_carbon_pi",
                          "load_AGAGE", "load_NOAA", "fix_conc", "rcmip_csv", "report_csv",
                          "rcmip_compat_ems", "ems_base0", "pi_ref", "co2_log",
                          "minus_ems", "rdc_mix", "use_cm", "reduce_after_cm",
                          "ref_compat", "doe_heat_ref", "temp_ref", "ems_ref", "state_ref",
                          "ch4_conc_ref",
                          "last_year_mean",
                          ):
                value = value not in ("0", "")
            elif name == "cm6mdl" and value.lower() == "none":
                value = None
            run[name] = value
        else:
            sys.exit(f"unknown flag --{name}")
    return RunConfig(**run, chem=ChemOptions(**chem), ocean=OceanOptions(**ocean),
                     forcing=ForcingOptions(**forcing))
