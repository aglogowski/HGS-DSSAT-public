#!/usr/bin/env python3
"""
stand_alone_diagnostic.py
─────────────────────────────────────────────────────────────────────────────
Compares standalone HGS and DSSAT model outputs over the same wheat season
simulation (Swift Current 1975, SWSW7501).

Tasks performed
───────────────
  Task 1  –  Volumetric Water Content (VWC) profile over time
  Task 2  –  ET dynamics: Total ET, Transpiration, Evaporation (3-panel)
  Task 3  –  Water balance summary table (DSSAT vs HGS)

Dependencies: numpy, pandas, matplotlib
Run from any directory; all paths are absolute and configured below.

Output files saved alongside this script:
  task1_vwc_comparison.png
  task2_et_dynamics.png
  task3_water_balance.csv
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

def _find_repo_root(marker='HGS-DSSAT'):
    """
    Locate the repository root (the 'HGS-DSSAT' directory) so all paths are
    portable across machines.

    Strategy
    --------
    1. Walk upward from this script's location until a directory named
       ``marker`` is found — works regardless of where inside the repo the
       script lives (e.g. analysis/scripts/ or codebase/…).
    2. Fall back to walking up from the current working directory.
    3. As a last resort, return the current working directory.

    Returns
    -------
    pathlib.Path  Absolute path to the repository root.
    """
    candidates = []
    try:
        candidates.append(Path(__file__).resolve())
    except NameError:
        pass                       # __file__ undefined (e.g. interactive shell)
    candidates.append(Path.cwd().resolve())

    for start in candidates:
        for parent in [start, *start.parents]:
            if parent.name == marker:
                return parent
    return Path.cwd().resolve()


REPO_ROOT = _find_repo_root()

# Model output directories (relative to the repo root → portable for any clone)
HGS_DIR   = REPO_ROOT / 'model' / 'HGS'   / 'stand_alone' / 'lys' / 'hgs' # hgs hgs_testing_free_drainage
DSSAT_DIR = REPO_ROOT / 'model' / 'DSSAT' / 'Vanilla'     / 'wheat'

# Directory where this diagnostic writes its plots/tables (created if absent)
OUTPUT_DIR = REPO_ROOT / 'analysis' / 'Stand_alone_diagnostic'

# HGS lysimeter footprint area: x ∈ [0,2] m, y ∈ [0,2] m  →  4 m²
# (from lys_e.grok: "3 !nx  0 1 2" and "3 !ny  0 1 2")
HGS_AREA_M2 = 4.0

# Profile depth of interest: 0 – 1.5 m below surface.
# In sat_prof1 each ZONE block has 13 rows; absolute Z increases upward.
# Surface elevation Zsurf = 3.0 m.  Depth below surface = Zsurf – Z.
# Rows 4-13 (1-based)  →  0-based indices 3..12  →  Z ∈ [1.5, 3.0] m
PROF_ROW_SLICE = slice(3, 13)    # selects rows 4-13 from each 13-row zone block

# DSSAT layer thicknesses for SW1D-SW9D (0-5, 5-15, 15-30, … 120-150 cm)
DSSAT_DZ_CM = np.array([5, 10, 15, 15, 15, 15, 15, 30, 30], dtype=float)  # sum=150 cm

# Mapping of the 9 DSSAT layers to pairs of bounding HGS node indices
# (0-based within the 13-node vwc_array column order).
# HGS node depths below surface: idx12=0 cm, 11=5 cm, 10=15 cm, 9=30 cm,
#   8=45 cm, 7=60 cm, 6=75 cm, 5=90 cm, 4=120 cm, 3=150 cm.
# Each DSSAT layer is bracketed by the two HGS nodes at its top/bottom depths.
LAYER_MAP = [
    # (DSSAT_col,  HGS_idx_top, HGS_idx_bot, depth_label)
    ('SW1D',  12, 11, '0–5 cm\n(Sheets 13–12)'),
    ('SW2D',  11, 10, '5–15 cm\n(Sheets 12–11)'),
    ('SW3D',  10,  9, '15–30 cm\n(Sheets 11–10)'),
    ('SW4D',   9,  8, '30–45 cm\n(Sheets 10–9)'),
    ('SW5D',   8,  7, '45–60 cm\n(Sheets 9–8)'),
    ('SW6D',   7,  6, '60–75 cm\n(Sheets 8–7)'),
    ('SW7D',   6,  5, '75–90 cm\n(Sheets 7–6)'),
    ('SW8D',   5,  4, '90–120 cm\n(Sheets 6–5)'),
    ('SW9D',   4,  3, '120–150 cm\n(Sheets 5–4)'),
]


# ──────────────────────────────────────────────────────────────────────────────
# PARSERS
# ──────────────────────────────────────────────────────────────────────────────

def parse_hgs_sat_prof1(filepath):
    """
    Parse the HGS Tecplot observation-well profile file.

    File structure:
      • Multi-line Tecplot header (TITLE, VARIABLES, VARAUXDATA …)
      • Repeating blocks, one per output timestep:
            ZONE T="sat_prof1", SOLUTIONTIME=<t>, I=13
            <row 1 of 13 data columns>
            …
            <row 13>

    Column indices (0-based, per the VARIABLES declaration):
      0=H  1=P  2=S  3=VWC  4=Ho  5=Po  6=T_PM  7=E_PM
      8=X  9=Y  10=Z  11=Zsurf  12=Node

    Parameters
    ----------
    filepath : Path

    Returns
    -------
    times     : np.ndarray (n_times,)   SOLUTIONTIME values [days]
    vwc_array : np.ndarray (n_times,13) VWC at each of the 13 nodes
    z_array   : np.ndarray (n_times,13) Z-coordinate (m) of each node
    """
    times, vwc_all, z_all = [], [], []
    current_time = None
    zone_rows = []                       # accumulate 13 data rows per ZONE block

    with open(filepath, 'r') as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue

            # Skip all Tecplot header / metadata lines
            if (line.startswith(('TITLE', 'VARIABLES', 'DATASET', 'VARAUXDATA', '#'))):
                continue

            # ── New ZONE block ────────────────────────────────────────────────
            if line.upper().startswith('ZONE'):
                # Commit previous complete zone (13 rows)
                if current_time is not None and len(zone_rows) == 13:
                    arr = np.array(zone_rows, dtype=float)  # shape (13, 13)
                    times.append(current_time)
                    vwc_all.append(arr[:, 3])   # VWC column
                    z_all.append(arr[:, 10])    # Z column

                m = re.search(r'SOLUTIONTIME\s*=\s*([\d.E+\-]+)', line, re.IGNORECASE)
                current_time = float(m.group(1)) if m else None
                zone_rows = []
                continue

            # ── Data row ──────────────────────────────────────────────────────
            if current_time is not None:
                parts = line.split()
                if len(parts) >= 12:
                    try:
                        zone_rows.append([float(p) for p in parts[:13]])
                    except ValueError:
                        pass

    # Flush the final zone
    if current_time is not None and len(zone_rows) == 13:
        arr = np.array(zone_rows, dtype=float)
        times.append(current_time)
        vwc_all.append(arr[:, 3])
        z_all.append(arr[:, 10])

    return np.array(times), np.array(vwc_all), np.array(z_all)


def parse_hgs_water_balance(filepath):
    """
    Parse the HGS transient water-balance Tecplot file.

    All flux columns are instantaneous rates [m³ d⁻¹].
    Negative values indicate outflows (water leaving the domain).

    Column order (matches VARIABLES declaration):
      Time(0)  Head_1(1)  Rain_2(2)  ET_3_AET(3)  ET_3_PET(4)
      NET1(5)  PM(6)  Overland(7)  ET_Interception(8)  NET2(9)
      ERROR(10)  Error_rel(11)  Error_pct(12)  Olf2PM(13)  PM2Olf(14)
      Canopy_evap(15)  Surf_evap(16)  PM_evap(17)  PM_trans(18)  Tot_ET(19)

    Returns
    -------
    pd.DataFrame  (rows sorted by time ascending)
    """
    col_names = None
    records = []
    in_data = False

    with open(filepath, 'r') as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue

            if line.startswith('VARIABLES'):
                col_names = re.findall(r'"([^"]+)"', line)

            elif line.lower().startswith('zone t='):
                in_data = True

            elif in_data and not line.startswith(('VARAUXDATA', 'DATASET', '#')):
                parts = line.split()
                if len(parts) >= 20:
                    try:
                        records.append([float(p) for p in parts[:20]])
                    except ValueError:
                        pass

    df = pd.DataFrame(records, columns=col_names)
    df = df.rename(columns={'Time': 'time_d'})
    return df.sort_values('time_d').reset_index(drop=True)


def parse_dssat_soilwat(filepath):
    """
    Parse DSSAT SoilWat.OUT.

    Key columns:
      YEAR, DOY   – calendar date components
      DAS         – Days After Simulation start (DAS=0 on planting day)
      SWTD        – total soil-water depth in profile (mm)
      SW1D..SW9D  – layer VWC (m³ m⁻³) for 9 depth increments (0-150 cm)

    Returns
    -------
    pd.DataFrame  (column 'date' added as pd.Timestamp)
    """
    header, records = None, []
    with open(filepath, 'r') as fh:
        for raw in fh:
            line = raw.strip()
            if line.startswith('@YEAR'):
                header = line.lstrip('@').split()
            elif header and line and line[0].isdigit():
                parts = line.split()
                if len(parts) >= len(header):
                    records.append(dict(zip(header, parts[:len(header)])))

    df = pd.DataFrame(records)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(df[col])
    df['date'] = pd.to_datetime(
        df['YEAR'].astype(str) + df['DOY'].astype(str).str.zfill(3),
        format='%Y%j'
    )
    df['DAS'] = df['DAS'].astype(int)
    return df


def parse_dssat_et(filepath):
    """
    Parse DSSAT ET.OUT (Soil-Plant-Atmosphere module output).

    Cumulative columns used (mm):
      EOAC  – cumulative potential ET
      ETAC  – cumulative actual ET
      EPAC  – cumulative transpiration
      ESAC  – cumulative soil evaporation

    Daily values (suffix 'D') are derived by differencing consecutive
    cumulative totals, with negative values clipped to zero.

    Returns
    -------
    pd.DataFrame  with columns 'DAS', 'date', 'ETAD', 'EPAD', 'ESAD', 'EOAD'
    """
    header, records = None, []
    with open(filepath, 'r') as fh:
        for raw in fh:
            line = raw.strip()
            if line.startswith('@YEAR'):
                header = line.lstrip('@').split()
            elif header and line and line[0].isdigit():
                parts = line.split()
                if len(parts) >= len(header):
                    records.append(dict(zip(header, parts[:len(header)])))

    df = pd.DataFrame(records)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(df[col])
    df['date'] = pd.to_datetime(
        df['YEAR'].astype(str) + df['DOY'].astype(str).str.zfill(3),
        format='%Y%j'
    )
    df['DAS'] = df['DAS'].astype(int)
    df = df.sort_values('DAS').reset_index(drop=True)

    # Cumulative → daily by first-difference; first-day value = its cumulative total
    for cum_col, day_col in [('ETAC', 'ETAD'), ('EPAC', 'EPAD'),
                              ('ESAC', 'ESAD'), ('EOAC', 'EOAD')]:
        if cum_col in df.columns:
            daily = df[cum_col].diff()
            daily.iloc[0] = df[cum_col].iloc[0]
            df[day_col] = daily.clip(lower=0)   # guard against floating-point negatives

    return df


def parse_dssat_soilwatbal(filepath):
    """
    Parse DSSAT SoilWatBal.OUT for the six water-balance summary values (mm).

    Returns
    -------
    dict with keys:
      initial_storage_mm, final_storage_mm, total_et_mm,
      total_evaporation_mm, total_transpiration_mm, total_pet_mm
    """
    result = {}

    # Map line-content patterns to output dict keys.
    # Order matters: check specific sub-strings before generic ones.
    search_map = [
        ('Soil H20 (start)',                 'initial_storage_mm'),
        ('Soil H20 (final)',                 'final_storage_mm'),
        ('Soil Evaporation',                 'total_evaporation_mm'),
        ('Total evapotranspiration',         'total_et_mm'),
        ('Total potential evapotranspiration','total_pet_mm'),
        # 'Transpiration' line must come after the two 'Total …' lines
        # so we only capture it when the others are already filled.
    ]

    with open(filepath, 'r') as fh:
        for raw in fh:
            line = raw.strip()
            for phrase, key in search_map:
                if phrase in line and key not in result:
                    try:
                        result[key] = float(line.split()[-1])
                    except (ValueError, IndexError):
                        pass
            # 'Transpiration' line: avoid matching 'Total evapotranspiration'
            if ('Transpiration' in line and
                    'Total' not in line and
                    'Potential' not in line and
                    'total_transpiration_mm' not in result):
                try:
                    result['total_transpiration_mm'] = float(line.split()[-1])
                except (ValueError, IndexError):
                    pass

    return result


# ──────────────────────────────────────────────────────────────────────────────
# PROCESSORS
# ──────────────────────────────────────────────────────────────────────────────

def _integrate_rate_to_daily(t, rate_abs, area_m2):
    """
    Convert a sub-daily instantaneous-rate series [m³ d⁻¹] to daily totals [mm].

    Strategy
    --------
    1. Build cumulative volume (m³) via right-endpoint rectangle integration
       over the full variable-timestep series (HGS water-balance rates are
       step-constant over the timestep just completed, so Σ R_i·Δt_i is exact;
       dt_0 = t_0).
    2. Interpolate the cumulative curve at every integer day breakpoint.
    3. Daily total = diff of consecutive cumulative values → convert to mm.

    Parameters
    ----------
    t        : 1-D array of monotonically increasing time values [days]
    rate_abs : 1-D array of non-negative rates [m³ d⁻¹]  (caller takes abs)
    area_m2  : lysimeter footprint area [m²]

    Returns
    -------
    pd.Series  indexed by DAS (1 … day_max), values in mm d⁻¹
    """
    # Cumulative volume: Σ R_i · Δt_i  (rectangle, dt_0 = t_0)
    cum_vol = np.cumsum(rate_abs * np.diff(t, prepend=0.0))

    day_max   = int(np.floor(t.max()))
    day_vals  = np.arange(0, day_max + 1, dtype=float)
    cum_daily = np.interp(day_vals, t, cum_vol)   # cumulative at integer days

    daily_m3 = np.diff(cum_daily)                  # m³ per day, length = day_max
    daily_mm = daily_m3 / area_m2 * 1000           # convert to mm

    return pd.Series(daily_mm, index=np.arange(1, day_max + 1), name='value')


def hgs_vwc_profile_daily(times, vwc_array, z_array):
    """
    Compute a daily time series of mean VWC and water storage for the
    HGS profile layers 4-13 (representing 0–1.5 m depth below surface).

    Integration method: np.trapz over the Z coordinates of the selected rows.
    The sub-daily timesteps are then interpolated to integer DAS values.

    Parameters
    ----------
    times     : (n_times,) SOLUTIONTIME array [days]
    vwc_array : (n_times, 13) VWC array
    z_array   : (n_times, 13) Z-coordinate array

    Returns
    -------
    pd.DataFrame  indexed by DAS (0 … max_day), columns:
      mean_vwc          [m³ m⁻³]
      water_storage_mm  [mm]
    """
    mean_vwc_ts = np.empty(len(times))
    storage_ts  = np.empty(len(times))

    for i in range(len(times)):
        z   = z_array[i,   PROF_ROW_SLICE]   # shape (10,) — rows 4-13
        vwc = vwc_array[i, PROF_ROW_SLICE]   # shape (10,)

        # Trapezoidal integration: ∫VWC dZ  from Z=1.5 to Z=3.0 m
        water_m    = np.trapezoid(vwc, z)     # m of water per m² in the 1.5-m column
        depth_span = z[-1] - z[0]             # should be 1.5 m

        mean_vwc_ts[i] = water_m / depth_span if depth_span > 0 else np.nan
        storage_ts[i]  = water_m * 1000        # m → mm

    # Interpolate to integer days (DAS 0 … floor(max_time))
    das_float  = np.arange(0, int(np.floor(times.max())) + 1, dtype=float)
    mean_daily = np.interp(das_float, times, mean_vwc_ts)
    stor_daily = np.interp(das_float, times, storage_ts)

    return pd.DataFrame({
        'mean_vwc':         mean_daily,
        'water_storage_mm': stor_daily,
    }, index=das_float.astype(int))


def dssat_mean_vwc_daily(df_sw):
    """
    Compute depth-weighted mean VWC and total water storage from DSSAT
    SoilWat.OUT layer columns SW1D-SW9D (0–150 cm profile).

    Returns
    -------
    pd.DataFrame  indexed by DAS, columns mean_vwc and water_storage_mm.
    """
    sw_cols = [f'SW{i}D' for i in range(1, 10)]
    dz_m    = DSSAT_DZ_CM / 100.0          # cm → m

    sw = df_sw[sw_cols].values             # shape (n_days, 9)

    # Replace DSSAT missing-value flag (-99) with NaN
    sw = np.where(sw < -10, np.nan, sw)

    mean_vwc = np.nansum(sw * dz_m, axis=1) / dz_m.sum()
    water_mm = np.nansum(sw * dz_m, axis=1) * 1000

    return pd.DataFrame({
        'mean_vwc':         mean_vwc,
        'water_storage_mm': water_mm,
    }, index=df_sw['DAS'].values)


def hgs_all_nodes_daily(times, vwc_array):
    """
    Interpolate the VWC time series for every individual HGS node to integer
    daily DAS values.

    Parameters
    ----------
    times     : (n_times,) SOLUTIONTIME array [days]
    vwc_array : (n_times, 13) VWC array — one column per node

    Returns
    -------
    pd.DataFrame  index=DAS (0 … max_day), columns 0..12 (node indices)
    """
    das_range = np.arange(0, int(np.floor(times.max())) + 1, dtype=float)
    node_daily = {
        node_idx: np.interp(das_range, times, vwc_array[:, node_idx])
        for node_idx in range(13)
    }
    return pd.DataFrame(node_daily, index=das_range.astype(int))


def hgs_et_components_daily(df_wb, area_m2):
    """
    Derive daily ET component totals [mm d⁻¹] from the sub-daily HGS
    water-balance rate series.

    ET components
    -------------
    • Total ET       : |Tot_ET|
    • Transpiration  : |PM_evap|   (HGS convention: PM_evap = root-zone water uptake
    •                               = plant transpiration in this model setup)
    • Evaporation    : |Canopy_evap| + |Surf_evap| + |PM_trans|
    •                  (HGS convention: PM_trans = soil evaporation term here)
    • Potential ET   : |ET_3_PET|

    Returns
    -------
    pd.DataFrame  indexed by DAS (1 … day_max), columns:
      tot_et_mm, transpiration_mm, evaporation_mm, pet_mm
    """
    t = df_wb['time_d'].values

    def daily(col_or_series):
        if isinstance(col_or_series, str):
            rate = df_wb[col_or_series].abs().values
        else:
            rate = col_or_series.abs().values
        return _integrate_rate_to_daily(t, rate, area_m2)

    # NOTE: In this HGS setup PM_evap carries the plant-transpiration flux and
    # PM_trans carries the soil-evaporation flux — confirmed by matching DSSAT
    # cumulative values to within ~2 mm.
    evap_rate = (df_wb['Canopy_evap'].abs()
                 + df_wb['Surf_evap'].abs()
                 + df_wb['PM_evap'].abs())

    d = {
        'tot_et_mm':        daily('Tot_ET'),
        'transpiration_mm': daily('PM_trans'),
        'evaporation_mm':   daily(evap_rate),
        'pet_mm':           daily('ET_3_PET'),
    }

    idx = d['tot_et_mm'].index
    return pd.DataFrame({k: v.reindex(idx) for k, v in d.items()})


def hgs_water_balance_totals(df_wb, times, vwc_array, z_array, area_m2):
    """
    Compute the six water-balance summary values [mm] for HGS.

    Initial / Final Storage
      Trapezoidal integration of VWC over the 0-1.5 m profile (rows 4-13)
      at the first and last available timestep of the sat_prof1 record.

    ET components
      Full-simulation cumulative rectangle-rule integral (Σ rate·Δt) of the
      instantaneous rate columns in the water-balance file, converted m³ → mm.

    Parameters
    ----------
    df_wb    : HGS water-balance DataFrame
    times    : SOLUTIONTIME array from sat_prof1 parser
    vwc_array, z_array : VWC and Z arrays from sat_prof1 parser
    area_m2  : lysimeter footprint area [m²]

    Returns
    -------
    dict  with the six keys expected by task3_water_balance_table().
    """
    # ── Storage: integrate VWC over depth at first and last timestep ─────────
    def storage_mm(idx):
        z   = z_array[idx,   PROF_ROW_SLICE]
        vwc = vwc_array[idx, PROF_ROW_SLICE]
        return np.trapezoid(vwc, z) * 1000   # m → mm

    initial_storage_mm = storage_mm(0)
    final_storage_mm   = storage_mm(-1)

    # ── Cumulative ET: ∫ rate dt over full simulation, m³ → mm ───────────────
    t = df_wb['time_d'].values

    def cum_mm(col_or_series):
        if isinstance(col_or_series, str):
            rate = df_wb[col_or_series].abs().values
        else:
            rate = col_or_series.abs().values
        vol_m3 = float(np.sum(rate * np.diff(t, prepend=0.0)))   # rectangle rule
        return vol_m3 / area_m2 * 1000

    # Same swap as in hgs_et_components_daily(): PM_evap = transpiration,
    # PM_trans contributes to evaporation in this HGS model setup.
    evap_rate = (df_wb['Canopy_evap'].abs()
                 + df_wb['Surf_evap'].abs()
                 + df_wb['PM_evap'].abs())

    return {
        'initial_storage_mm':    initial_storage_mm,
        'final_storage_mm':      final_storage_mm,
        'total_et_mm':           cum_mm('Tot_ET'),
        'total_evaporation_mm':  cum_mm(evap_rate),
        'total_transpiration_mm':cum_mm('PM_trans'),
        'total_pet_mm':          cum_mm('ET_3_PET'),
    }


# ──────────────────────────────────────────────────────────────────────────────
# TASK 1 – VWC Comparison Plot
# ──────────────────────────────────────────────────────────────────────────────

def task1_plot_vwc(hgs_vwc_df, dssat_vwc_df, out_path='task1_vwc_comparison.png'):
    """
    Line plot of depth-averaged VWC (0–1.5 m) over time for HGS and DSSAT.

    Primary y-axis  : mean VWC [m³ m⁻³]
    Secondary y-axis: total water storage in the 0-1.5 m profile [mm]
                      (dotted lines, same colours, shown for reference)
    X-axis          : Days After Simulation Start (DAS), shared between models
    """
    common_das = hgs_vwc_df.index.intersection(dssat_vwc_df.index)

    fig, ax1 = plt.subplots(figsize=(10, 5))

    # ── Primary: mean VWC ────────────────────────────────────────────────────
    ax1.plot(common_das,
             hgs_vwc_df.loc[common_das, 'mean_vwc'],
             color='steelblue', linewidth=2.0,
             label='HGS  – mean VWC (0–1.5 m)')
    ax1.plot(common_das,
             dssat_vwc_df.loc[common_das, 'mean_vwc'],
             color='tomato', linewidth=2.0, linestyle='--',
             label='DSSAT – mean VWC (0–1.5 m)')

    ax1.set_xlabel('Simulation time (Days)', fontsize=12)
    ax1.set_ylabel('Mean VWC  [-]', fontsize=12)
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, linestyle=':', alpha=0.5)
    ax1.set_title(
        'Volumetric Water Content Over Time\n'
        '(Coupled depth, 0–1.5 m profile)',
        fontsize=13)

    # ── Secondary: total water storage (mm) ──────────────────────────────────
    ax2 = ax1.twinx()
    ax2.plot(common_das,
             hgs_vwc_df.loc[common_das, 'water_storage_mm'],
             color='steelblue', linewidth=1.0, linestyle=':', alpha=0.4)
    ax2.plot(common_das,
             dssat_vwc_df.loc[common_das, 'water_storage_mm'],
             color='tomato', linewidth=1.0, linestyle=':', alpha=0.4)
    ax2.set_ylabel('Water Storage  [mm]  (dotted, secondary axis)',
                   fontsize=9, color='grey')
    ax2.tick_params(axis='y', labelcolor='grey', labelsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'  [Saved] {out_path}')
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# TASK 2 – ET Dynamics Multi-panel Plot
# ──────────────────────────────────────────────────────────────────────────────

def task2_plot_et(hgs_et_df, dssat_et_df, out_path='task2_et_dynamics.png'):
    """
    Three-panel figure comparing daily ET components for HGS and DSSAT.

      Panel A – Total ET           (HGS: |Tot_ET|,    DSSAT: ETAD)
      Panel B – Transpiration      (HGS: |PM_trans|,  DSSAT: EPAD)
      Panel C – Soil Evaporation   (HGS: Σ evap,      DSSAT: ESAD)

    Units: mm d⁻¹  (daily totals)
    X-axis: DAS shared between both models
    """
    dssat_idx = dssat_et_df.set_index('DAS')
    common_das = hgs_et_df.index.intersection(dssat_idx.index)

    panel_cfg = [
        # (subplot title, HGS column, DSSAT column, HGS colour, DSSAT colour, y-label)
        ('A', 'tot_et_mm',        'ETAD', 'steelblue',  'tomato',     'Total ET [mm]'),
        ('B', 'transpiration_mm', 'EPAD', 'teal',       'darkorange', 'Transpiration [mm]'),
        ('C', 'evaporation_mm',   'ESAD', 'royalblue',  'firebrick',  'Evaporation [mm]'),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(11, 11), sharex=True, sharey=True)
    

    # Unified y-axis range across all panels so magnitudes are comparable
    all_vals = np.concatenate([
        np.concatenate([hgs_et_df.loc[common_das, hgs_col].values,
                        dssat_idx.loc[common_das, dssat_col].values])
        for _, hgs_col, dssat_col, _, _, _ in panel_cfg
    ])
    all_vals = all_vals[np.isfinite(all_vals)]
    y_lo = min(0.0, float(np.nanmin(all_vals)))
    y_hi = float(np.nanmax(all_vals))
    pad  = 0.05 * (y_hi - y_lo) if y_hi > y_lo else 1.0
    y_lim = (y_lo - pad, y_hi + pad)

    for ax, (title, hgs_col, dssat_col, hgs_c, dssat_c, ylabel) in zip(axes, panel_cfg):
        hgs_vals   = hgs_et_df.loc[common_das,   hgs_col]
        dssat_vals = dssat_idx.loc[common_das, dssat_col]

        ax.plot(common_das, hgs_vals,
                color=hgs_c,   linewidth=1.8, label='HGS')
        ax.plot(common_das, dssat_vals,
                color=dssat_c, linewidth=1.8, linestyle='--', label='DSSAT')

        ax.set_ylim(y_lim)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, loc='left', pad=4)
        ax.legend(fontsize=9, loc='upper left')
        ax.grid(True, linestyle=':', alpha=0.5)
        ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())

    axes[-1].set_xlabel('Simulation time (Days)', fontsize=12)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'  [Saved] {out_path}')
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# TASK 3 – Water Balance Summary Table
# ──────────────────────────────────────────────────────────────────────────────

def task3_water_balance_table(hgs_bal, dssat_bal, out_path='task3_water_balance.csv'):
    """
    Print and save a comparison table of the six water-balance components.

    All values in mm.  Difference column = HGS − DSSAT.
    Output: console Markdown table + CSV file.

    Parameters
    ----------
    hgs_bal   : dict from hgs_water_balance_totals()
    dssat_bal : dict from parse_dssat_soilwatbal()
    out_path  : path for the CSV file

    Returns
    -------
    pd.DataFrame  (the comparison table)
    """
    labels = [
        'Initial Water Storage',
        'Final Water Storage',
        'Total ET',
        'Total Evaporation',
        'Total Transpiration',
        'Total Potential ET',
    ]
    keys = [
        'initial_storage_mm',
        'final_storage_mm',
        'total_et_mm',
        'total_evaporation_mm',
        'total_transpiration_mm',
        'total_pet_mm',
    ]

    rows = []
    for label, key in zip(labels, keys):
        dssat_val = dssat_bal.get(key, float('nan'))
        hgs_val   = hgs_bal.get(key, float('nan'))
        diff      = hgs_val - dssat_val
        rows.append({
            'Variable':           label,
            'DSSAT (mm)':         round(dssat_val, 2),
            'HGS (mm)':           round(hgs_val,   2),
            'Diff: HGS − DSSAT':  round(diff,       2),
        })

    df_table = pd.DataFrame(rows).set_index('Variable')

    # ── Console output ────────────────────────────────────────────────────────
    width = 68
    print('\n' + '=' * width)
    print('Water Balance Summary: DSSAT vs HGS  (units: mm)')
    print('=' * width)
    print(df_table.to_string())
    print('=' * width + '\n')

    # ── Save as CSV ───────────────────────────────────────────────────────────
    df_table.to_csv(out_path)
    print(f'  [Saved] {out_path}')

    return df_table


# ──────────────────────────────────────────────────────────────────────────────
# TASK 4 – Per-Layer VWC Comparison (3×3 panel)
# ──────────────────────────────────────────────────────────────────────────────

def task4_plot_vwc_layers(hgs_nodes_df, df_dssat_sw,
                          out_path='task4_vwc_layers.png'):
    """
    3×3 panel comparing VWC at each of the 9 DSSAT soil layers with the
    depth-equivalent HGS node pair (average of the two bounding nodes).

    DSSAT column  →  HGS nodes averaged  (depth interval)
    ─────────────────────────────────────────────────────
    SW1D          →  nodes 12 & 11        (0–5 cm)
    SW2D          →  nodes 11 & 10        (5–15 cm)
    SW3D          →  nodes 10 & 9         (15–30 cm)
    SW4D          →  nodes 9  & 8         (30–45 cm)
    SW5D          →  nodes 8  & 7         (45–60 cm)
    SW6D          →  nodes 7  & 6         (60–75 cm)
    SW7D          →  nodes 6  & 5         (75–90 cm)
    SW8D          →  nodes 5  & 4         (90–120 cm)
    SW9D          →  nodes 4  & 3         (120–150 cm)
    """
    dssat_idx  = df_dssat_sw.set_index('DAS')
    common_das = hgs_nodes_df.index.intersection(dssat_idx.index)

    fig, axes = plt.subplots(3, 3, figsize=(14, 11), sharex=True, sharey=True)
    #fig.suptitle(
    #    'Per-Layer VWC Comparison: DSSAT vs HGS\n'
    #    '(HGS = mean VWC of two bounding nodes per depth interval)',
    #    fontsize=13)

    # Unified y-axis range across all 9 layers so VWC values are comparable
    layer_vals = []
    for dssat_col, idx_a, idx_b, _ in LAYER_MAP:
        layer_vals.append(dssat_idx.loc[common_das, dssat_col].replace(-99, np.nan).values)
        layer_vals.append(((hgs_nodes_df.loc[common_das, idx_a]
                            + hgs_nodes_df.loc[common_das, idx_b]) / 2.0).values)
    all_vwc = np.concatenate(layer_vals)
    all_vwc = all_vwc[np.isfinite(all_vwc)]
    v_lo = float(np.nanmin(all_vwc))
    v_hi = float(np.nanmax(all_vwc))
    pad  = 0.05 * (v_hi - v_lo) if v_hi > v_lo else 0.01
    v_lim = (v_lo - pad, v_hi + pad)

    for ax, (dssat_col, idx_a, idx_b, depth_lbl) in zip(axes.flat, LAYER_MAP):
        dssat_vwc = dssat_idx.loc[common_das, dssat_col].replace(-99, np.nan)
        hgs_vwc   = (hgs_nodes_df.loc[common_das, idx_a]
                     + hgs_nodes_df.loc[common_das, idx_b]) / 2.0

        ax.plot(common_das, hgs_vwc,
                color='steelblue', linewidth=1.6, label='HGS')
        ax.plot(common_das, dssat_vwc,
                color='tomato',    linewidth=1.6, linestyle='--', label='DSSAT')

        ax.set_ylim(v_lim)
        ax.set_title(depth_lbl, fontsize=9)
        ax.set_ylabel('VWC [-]', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, linestyle=':', alpha=0.5)
        ax.legend(fontsize=7, loc='best')

    for ax in axes[-1]:
        ax.set_xlabel('Simulation time (Days)', fontsize=9)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'  [Saved] {out_path}')
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# TASK 5 – Cumulative ET Components
# ──────────────────────────────────────────────────────────────────────────────

def task5_plot_cumulative_et(hgs_et_df, dssat_et_df,
                             out_path='task5_cumulative_et.png'):
    """
    3-panel figure of cumulative Total ET, Transpiration, and Evaporation
    for HGS and DSSAT over the full simulation.

    HGS   : cumulative sum of daily values in hgs_et_df (mm).
    DSSAT : ETAC / EPAC / ESAC columns (already cumulative from run start, mm).
    Final cumulative values are annotated at the right edge of each panel.
    """
    dssat_idx  = dssat_et_df.set_index('DAS')
    common_das = hgs_et_df.index.intersection(dssat_idx.index)

    # HGS: cumulative sum of daily totals
    hgs_cum = {
        'tot_et_mm':        hgs_et_df.loc[common_das, 'tot_et_mm'].cumsum(),
        'transpiration_mm': hgs_et_df.loc[common_das, 'transpiration_mm'].cumsum(),
        'evaporation_mm':   hgs_et_df.loc[common_das, 'evaporation_mm'].cumsum(),
    }

    # DSSAT: cumulative columns already represent totals from simulation start
    dssat_cum = {
        'ETAC': dssat_idx.loc[common_das, 'ETAC'],
        'EPAC': dssat_idx.loc[common_das, 'EPAC'],
        'ESAC': dssat_idx.loc[common_das, 'ESAC'],
    }

    panel_cfg = [
        (' ', 'tot_et_mm',        'ETAC', 'steelblue', 'tomato',     'Cumulative ET [mm]'),
        (' ', 'transpiration_mm', 'EPAC', 'teal',      'darkorange', 'Cumulative Transpiration [mm]'),
        (' ', 'evaporation_mm',   'ESAC', 'royalblue', 'firebrick',  'Cumulative Evaporation [mm]'),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    #fig.suptitle(
    #    'Cumulative ET Components: HGS vs DSSAT',
    #    fontsize=14)

    for ax, (title, hgs_key, dssat_key, hgs_c, dssat_c, ylabel) in zip(axes, panel_cfg):
        ax.plot(common_das, hgs_cum[hgs_key],
                color=hgs_c,   linewidth=2.0, label='HGS')
        ax.plot(common_das, dssat_cum[dssat_key],
                color=dssat_c, linewidth=2.0, linestyle='--', label='DSSAT')

        # Annotate final cumulative values at right edge
        hgs_final   = hgs_cum[hgs_key].iloc[-1]
        dssat_final = dssat_cum[dssat_key].iloc[-1]
        ax.annotate(f'HGS: {hgs_final:.1f} mm',
                    xy=(common_das[-1], hgs_final),
                    xytext=(-62, 6), textcoords='offset points',
                    fontsize=8, color=hgs_c)
        ax.annotate(f'DSSAT: {dssat_final:.1f} mm',
                    xy=(common_das[-1], dssat_final),
                    xytext=(-68, -14), textcoords='offset points',
                    fontsize=8, color=dssat_c)

        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, loc='left')
        ax.legend(fontsize=9)
        ax.grid(True, linestyle=':', alpha=0.5)

    axes[-1].set_xlabel('Simulation time (Days)', fontsize=12)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'  [Saved] {out_path}')
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main():
    sep = '─' * 56
    print(f'\n{"═"*56}')
    print('  HGS vs DSSAT  |  Stand-alone Diagnostic Script')
    print(f'{"═"*56}\n')
    print(f'  Repo root  : {REPO_ROOT}')
    print(f'  Output dir : {OUTPUT_DIR}\n')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Step 1/5: Parse HGS files ─────────────────────────────────────────────
    print(f'{sep}')
    print('  [1/5] Parsing HGS sat_prof1 (observation-well VWC) …')
    print(f'{sep}')
    hgs_times, hgs_vwc_arr, hgs_z_arr = parse_hgs_sat_prof1(
        HGS_DIR / 'lys_e_5_lo.observation_well_flow.sat_prof1.dat')
    print(f'       {len(hgs_times):,} ZONE timesteps parsed.')
    print(f'       Time range: {hgs_times.min():.3f} – {hgs_times.max():.3f} d\n')

    print(f'{sep}')
    print('  [2/5] Parsing HGS water_balance …')
    print(f'{sep}')
    df_hgs_wb = parse_hgs_water_balance(
        HGS_DIR / 'lys_e_5_lo.water_balance.dat')
    print(f'       {len(df_hgs_wb):,} rows parsed.\n')

    # ── Step 2/5: Parse DSSAT files ───────────────────────────────────────────
    print(f'{sep}')
    print('  [3/5] Parsing DSSAT SoilWat.OUT, ET.OUT, SoilWatBal.OUT …')
    print(f'{sep}')
    df_dssat_sw  = parse_dssat_soilwat(DSSAT_DIR / 'SoilWat.OUT')
    df_dssat_et  = parse_dssat_et(DSSAT_DIR / 'ET.OUT')
    dssat_bal    = parse_dssat_soilwatbal(DSSAT_DIR / 'SoilWatBal.OUT')
    print(f'       SoilWat : {len(df_dssat_sw):,} days  '
          f'(DAS {df_dssat_sw.DAS.min()}–{df_dssat_sw.DAS.max()})')
    print(f'       ET.OUT  : {len(df_dssat_et):,} days  '
          f'(DAS {df_dssat_et.DAS.min()}–{df_dssat_et.DAS.max()})\n')

    # ── Step 3/5: Compute derived daily series ────────────────────────────────
    print(f'{sep}')
    print('  [4/5] Computing daily profiles and ET components …')
    print(f'{sep}')
    hgs_vwc_df   = hgs_vwc_profile_daily(hgs_times, hgs_vwc_arr, hgs_z_arr)
    hgs_nodes_df = hgs_all_nodes_daily(hgs_times, hgs_vwc_arr)
    dssat_vwc_df = dssat_mean_vwc_daily(df_dssat_sw)
    hgs_et_df    = hgs_et_components_daily(df_hgs_wb, HGS_AREA_M2)
    hgs_bal      = hgs_water_balance_totals(
                       df_hgs_wb, hgs_times, hgs_vwc_arr, hgs_z_arr, HGS_AREA_M2)
    print('       Done.\n')

    # ── Step 4/5: Generate outputs ────────────────────────────────────────────
    print(f'{sep}')
    print('  [5/5] Generating plots and table …')
    print(f'{sep}')
    task1_plot_vwc(hgs_vwc_df, dssat_vwc_df, OUTPUT_DIR / 'task1_vwc_comparison.png')
    task2_plot_et(hgs_et_df, df_dssat_et, OUTPUT_DIR / 'task2_et_dynamics.png')
    table = task3_water_balance_table(hgs_bal, dssat_bal,
                                      OUTPUT_DIR / 'task3_water_balance.csv')
    task4_plot_vwc_layers(hgs_nodes_df, df_dssat_sw,
                          OUTPUT_DIR / 'task4_vwc_layers.png')
    task5_plot_cumulative_et(hgs_et_df, df_dssat_et,
                             OUTPUT_DIR / 'task5_cumulative_et.png')

    print(f'\n{"═"*56}')
    print('  All outputs saved.  Diagnostic complete.')
    print(f'{"═"*56}\n')

    return table


if __name__ == '__main__':
    main()
