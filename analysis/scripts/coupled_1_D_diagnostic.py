#!/usr/bin/env python3
"""
coupled_1_D_diagnostic.py
─────────────────────────────────────────────────────────────────────────────
Diagnostic for the 1-D HGS-DSSAT coupled simulation.
(Swift Current 1975, SWSW7501, coupled_v5good_run_1d)

In the coupled run ET is computed daily by DSSAT and passed back to HGS as
{day}nflux.txt files; HGS therefore has no internal ET sub-components.

Outputs
───────
  task4_VWC_layer.png       –  Per-layer VWC comparison (3×3 panel)
  coupled_water_balance.csv –  Water balance summary table

Table layout
────────────
  Variable              │ DSSAT (mm) │ HGS (mm) │ Diff
  ──────────────────────┼────────────┼──────────┼──────
  Initial Water Storage │  full       │  full    │  yes
  Final Water Storage   │  full       │  full    │  yes
  Total ET              │  full       │  full    │  yes
  Total Evaporation     │  full       │    —     │   —
  Total Transpiration   │  full       │    —     │   —
  Total Potential ET    │  full       │    —     │   —

  HGS Initial/Final Storage : VWC trapz integral (0–1.5 m), first/last
                               timestep of observation_well_flow.1.dat files.
  HGS Total ET              : per-day rectangle-rule integral (Σ nodal·dt)
                               of 'nodal' column [m³ d⁻¹] from water_balance.dat,
                               converted to mm using lysimeter footprint area.

Dependencies: numpy, pandas, matplotlib
Run from any directory; all paths are absolute.
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

def _find_repo_root(marker='HGS-DSSAT'):
    """
    Locate the repository root (the 'HGS-DSSAT' directory) so all paths are
    portable across machines.  Walks upward from this script's location
    (falls back to the current working directory) until ``marker`` is found.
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
#manually changes new and v5 22.09.2026
# Coupled run directories (relative to the repo root → portable for any clone)
COUPLED_DIR = REPO_ROOT / 'model' / 'Coupled_1D_1_area_20261123'
HGS_DIR     = COUPLED_DIR / 'hgs'
DSSAT_DIR   = COUPLED_DIR / 'dssat' / '1'

# Stand-alone (uncoupled) Vanilla DSSAT run used as a reference in the
# per-layer VWC comparison figure
VANILLA_DSSAT_DIR = REPO_ROOT / 'model' / 'DSSAT' / 'Vanilla' / 'wheat'

# Previous coupled run (constant-head bottom BC + old K) used as a reference
# in the water-stress / per-layer VWC run-comparison figures.
# Its own diagnostic outputs live in analysis\Coupled_1_D_1_area.
V5_DSSAT_DIR = REPO_ROOT / 'model' / 'copuled_1_D_test_free' / 'dssat' / '1'
RUN_LBL_V5 = 'test_free (free drainage, new K)'
RUN_LBL_NEW  = 'coupled_v5 (constant head, old K)'

# Directory where this diagnostic writes its plots/tables (created if absent)
OUTPUT_DIR  = REPO_ROOT / 'analysis' / 'Coupled_1D_1_area_20261123'

# HGS model prefix — daily output files are {MODEL_NAME}_day{d}o.*
MODEL_NAME  = 'lys_e'

# HGS lysimeter footprint area: x ∈ [0,2] m, y ∈ [0,2] m  →  4 m²
HGS_AREA_M2 = 4.0

# Profile depth of interest: 0–1.5 m below surface.
# Each ZONE block has 13 rows; Z increases upward; surface Zsurf = 3.0 m.
# Rows 4–13 (0-based indices 3..12) → Z ∈ [1.5, 3.0] → depth 0–1.5 m.
PROF_ROW_SLICE = slice(3, 13)

# DSSAT layer thicknesses for SW1D–SW9D (cm)
DSSAT_DZ_CM = np.array([5, 10, 15, 15, 15, 15, 15, 30, 30], dtype=float)

# Mapping of 9 DSSAT layers to HGS node-index pairs (0-based within 13-node array).
# Node depths below surface: idx12=0 cm, 11=5 cm, 10=15 cm, 9=30 cm,
#   8=45 cm, 7=60 cm, 6=75 cm, 5=90 cm, 4=120 cm, 3=150 cm.
LAYER_MAP = [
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

# Range of day-indices to load  (day 0 = initialisation, day 1..N = season)
# Increase if more day files exist.
N_DAYS = 102   # loads {MODEL_NAME}_day0 … day101 (skips missing)


# ──────────────────────────────────────────────────────────────────────────────
# PARSERS
# ──────────────────────────────────────────────────────────────────────────────

def parse_coupled_hgs_obs_well(hgs_dir, n_days):
    """
    Concatenate per-day observation_well_flow.1.dat files.

    Each file covers one simulation day; SOLUTIONTIME ∈ [0, 1] within the file.
    Absolute time = day_index + SOLUTIONTIME.

    VARIABLES: H(0) P(1) S(2) VWC(3) Ho(4) Po(5) X(6) Y(7) Z(8) Zsurf(9) Node(10)

    Returns
    -------
    times     : np.ndarray  (n_total_zones,)   absolute time [days]
    vwc_array : np.ndarray  (n_total_zones, 13)
    z_array   : np.ndarray  (n_total_zones, 13)
    """
    times, vwc_all, z_all = [], [], []

    for day in range(n_days):
        fname = hgs_dir / f'{MODEL_NAME}_day{day}o.observation_well_flow.1.dat'
        if not fname.exists():
            continue

        current_sol_time = None
        zone_rows = []
        vwc_idx, z_idx = 3, 8   # defaults; overridden from the VARIABLES header

        with open(fname, 'r') as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith('VARIABLES'):
                    # ET-enabled runs insert extra columns (T_PM, E_PM), so
                    # resolve indices from the header instead of hardcoding.
                    names = re.findall(r'"([^"]+)"', line)
                    if 'VWC' in names:
                        vwc_idx = names.index('VWC')
                    if 'Z' in names:
                        z_idx = names.index('Z')
                    continue
                if line.startswith(('TITLE', 'DATASET', 'VARAUXDATA', '#')):
                    continue

                if line.upper().startswith('ZONE'):
                    # Commit the previous complete zone (13 Sheets)
                    if current_sol_time is not None and len(zone_rows) == 13:
                        arr = np.array(zone_rows, dtype=float)
                        times.append(day + current_sol_time)
                        vwc_all.append(arr[:, 0])   # VWC column
                        z_all.append(arr[:, 1])     # Z column
                    m = re.search(r'SOLUTIONTIME\s*=\s*([\d.E+\-]+)',
                                  line, re.IGNORECASE)
                    current_sol_time = float(m.group(1)) if m else None
                    zone_rows = []
                    continue

                if current_sol_time is not None:
                    parts = line.split()
                    if len(parts) > max(vwc_idx, z_idx):
                        try:
                            zone_rows.append([float(parts[vwc_idx]),
                                              float(parts[z_idx])])
                        except ValueError:
                            pass

        # Flush the last zone in the file
        if current_sol_time is not None and len(zone_rows) == 13:
            arr = np.array(zone_rows, dtype=float)
            times.append(day + current_sol_time)
            vwc_all.append(arr[:, 0])
            z_all.append(arr[:, 1])

    return np.array(times), np.array(vwc_all), np.array(z_all)


def parse_coupled_hgs_water_balance(hgs_dir, n_days):
    """
    Concatenate per-day water_balance.dat files and extract the 'nodal'
    column, which carries the DSSAT-driven ET applied to HGS Sheets [m³ d⁻¹].

    The 'nodal' column is present from day 1 onward at column index 2:
      VARIABLES = "Time", "Head_1", "nodal", "Rain_3", ...

    Day 0 (initialisation) has no nodal ET and is skipped gracefully.
    Absolute time = day_index + Time (Time ∈ [0, 1] within each file).

    Returns
    -------
    pd.DataFrame  columns: day, rel_time, abs_time, nodal_et  [m³ d⁻¹]
    """
    records = []

    for day in range(n_days):
        fname = hgs_dir / f'{MODEL_NAME}_day{day}o.water_balance.dat'
        if not fname.exists():
            continue

        # Detect whether this file has a 'nodal' column
        nodal_col_idx = None
        in_data = False

        with open(fname, 'r') as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith('VARIABLES'):
                    cols = re.findall(r'"([^"]+)"', line)
                    if 'nodal' in cols:
                        nodal_col_idx = cols.index('nodal')
                    continue
                if line.lower().startswith('zone'):
                    in_data = True
                    continue
                if in_data and nodal_col_idx is not None and not line.startswith(
                        ('#', 'DATASET', 'VARAUXDATA', 'Title', 'VARIABLES')):
                    parts = line.split()
                    if len(parts) > nodal_col_idx:
                        try:
                            records.append({
                                'day':      day,
                                'rel_time': float(parts[0]),
                                'abs_time': day + float(parts[0]),
                                'nodal_et': float(parts[nodal_col_idx]),
                            })
                        except ValueError:
                            pass

    df = pd.DataFrame(records).sort_values('abs_time').reset_index(drop=True)
    return df


def parse_dssat_soilwat(filepath):
    """
    Parse DSSAT SoilWat.OUT.

    Key columns: DAS, SW1D–SW9D (layer VWC, m³ m⁻³).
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
        format='%Y%j')
    df['DAS'] = df['DAS'].astype(int)
    return df


def parse_dssat_soilwatbal(filepath):
    """
    Parse DSSAT SoilWatBal.OUT for seasonal water-balance summary values (mm).

    Returns
    -------
    dict with keys: initial_storage_mm, final_storage_mm, total_et_mm,
                    total_evaporation_mm, total_transpiration_mm, total_pet_mm
    """
    result = {}
    search_map = [
        ('Soil H20 (start)',                  'initial_storage_mm'),
        ('Soil H20 (final)',                  'final_storage_mm'),
        ('Soil Evaporation',                  'total_evaporation_mm'),
        ('Total evapotranspiration',          'total_et_mm'),
        ('Total potential evapotranspiration','total_pet_mm'),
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
            if ('Transpiration' in line
                    and 'Total' not in line
                    and 'Potential' not in line
                    and 'total_transpiration_mm' not in result):
                try:
                    result['total_transpiration_mm'] = float(line.split()[-1])
                except (ValueError, IndexError):
                    pass
    return result


def parse_dssat_et_last_etaa(filepath):
    """
    Return the final simulated day's ETAA [mm] (actual evapotranspiration) from
    DSSAT ET.OUT.

    ET.OUT wraps its column header over several physical lines beginning with
    '@YEAR'.  The full ordered header is reconstructed by concatenating the '@'
    line with its (non-numeric) continuation lines so the 'ETAA' column can be
    located by name; its value is then read from the last data row (each daily
    record is a single physical line whose first token is the 4-digit YEAR).

    HGS applies the DSSAT-computed ET as a nodal sink one day in arrears, so
    this last-day ETAA is the closing sink that HGS has not yet recorded — it
    is used to correct both the HGS final storage and the HGS total ET.
    """
    with open(filepath, 'r') as fh:
        lines = fh.readlines()

    header_tokens, capturing = [], False
    for raw in lines:
        s = raw.strip()
        if s.startswith('@'):
            capturing = True
            header_tokens.extend(s.lstrip('@').split())
            continue
        if capturing:
            if not s:
                continue
            if s.split()[0][0].isdigit():
                break                       # reached the data block
            header_tokens.extend(s.split())

    if 'ETAA' not in header_tokens:
        raise ValueError(f"'ETAA' column not found in {filepath}")
    etaa_idx = header_tokens.index('ETAA')

    last_val = float('nan')
    for raw in lines:
        parts = raw.split()
        if len(parts) <= etaa_idx or not parts[0].isdigit():
            continue
        try:
            last_val = float(parts[etaa_idx])
        except ValueError:
            pass
    return last_val


# ──────────────────────────────────────────────────────────────────────────────
# PROCESSORS
# ──────────────────────────────────────────────────────────────────────────────

def hgs_all_Sheets_daily(times, vwc_array):
    """
    Interpolate all 13 HGS Sheets to integer DAS values.

    Returns
    -------
    pd.DataFrame  index=DAS (0 … max_day), columns 0..12 (node indices)
    """
    das_range = np.arange(0, int(np.floor(times.max())) + 1, dtype=float)
    node_daily = {
        idx: np.interp(das_range, times, vwc_array[:, idx])
        for idx in range(13)
    }
    return pd.DataFrame(node_daily, index=das_range.astype(int))


def hgs_storage_mm(vwc_array, z_array, timestep_idx):
    """
    Trapezoidal VWC integration over the 0–1.5 m profile at a given timestep.
    Returns water storage in mm.
    """
    z   = z_array[timestep_idx,   PROF_ROW_SLICE]
    vwc = vwc_array[timestep_idx, PROF_ROW_SLICE]
    return float(np.trapezoid(vwc, z) * 1000)   # m → mm


def hgs_total_et_mm(df_wb, area_m2, final_day_et_mm=0.0):
    """
    Cumulative Total ET [mm]: rectangle-rule integral of the 'nodal' column
    [m³ d⁻¹] from water_balance.dat over the full simulation.
    'nodal' carries the DSSAT-driven ET applied as nodal BCs to HGS.

    Integration scheme
    ------------------
    HGS water_balance.dat reports the rate that acted over the timestep just
    COMPLETED, and the ET sink is a step function (1-hour burst at 24× the
    daily rate starting at t=0 of each day).  The exact integral is therefore
    the right-endpoint rectangle rule per day file:
        vol = Σ nodal_i · dt_i,   dt_0 = Time_0,  dt_i = Time_i − Time_{i−1}
    A trapezoidal integral over the concatenated series linearly interpolates
    across the on/off discontinuities of the burst window and overestimates
    the sink by ~3.1 mm/season (verified vs {day}nflux.txt totals, which the
    rectangle rule reproduces with residual ≈ 0 — see diagnose_flux_loop_1_D).

    HGS applies the DSSAT ET as a nodal sink one day in arrears, so the last
    simulated day's sink is not present in water_balance.dat.  ``final_day_et_mm``
    (the final-day DSSAT ETAA) is added as that closing nodal-sink term so the
    HGS total ET reflects the full coupled ET actually exchanged.
    """
    vol_m3 = 0.0
    for _, grp in df_wb.groupby('day'):
        t     = grp['rel_time'].values
        nodal = grp['nodal_et'].abs().values
        dt    = np.empty_like(t)
        dt[0]  = t[0]
        dt[1:] = np.diff(t)
        vol_m3 += float(np.sum(nodal * dt))
    return vol_m3 / area_m2 * 1000 + final_day_et_mm


def dssat_mean_vwc_daily(df_sw):
    """Depth-weighted mean VWC from DSSAT SoilWat.OUT (0–1.5 m profile)."""
    sw_cols  = [f'SW{i}D' for i in range(1, 10)]
    dz_m     = DSSAT_DZ_CM / 100.0
    sw       = df_sw[sw_cols].values.astype(float)
    sw       = np.where(sw < -10, np.nan, sw)
    mean_vwc = np.nansum(sw * dz_m, axis=1) / dz_m.sum()
    water_mm = np.nansum(sw * dz_m, axis=1) * 1000
    return pd.DataFrame(
        {'mean_vwc': mean_vwc, 'water_storage_mm': water_mm},
        index=df_sw['DAS'].values)


# ──────────────────────────────────────────────────────────────────────────────
# TASK 1 – Per-Layer VWC Comparison  (output: task4_VWC_layer.png)
# ──────────────────────────────────────────────────────────────────────────────

def task4_plot_vwc_layers(hgs_Sheets_df, df_dssat_sw,
                          out_path='task4_VWC_layer.png'):
    """
    3×3 panel comparing VWC at each of the 9 DSSAT soil layers against the
    depth-equivalent HGS node pair (mean of the two bounding Sheets).

    DSSAT layer  →  HGS Sheets averaged  (depth interval)
    ──────────────────────────────────────────────────────
    SW1D         →  Sheets 12 & 11        (0–5 cm)
    SW2D         →  Sheets 11 & 10        (5–15 cm)
    SW3D         →  Sheets 10 & 9         (15–30 cm)
    SW4D         →  Sheets 9  & 8         (30–45 cm)
    SW5D         →  Sheets 8  & 7         (45–60 cm)
    SW6D         →  Sheets 7  & 6         (60–75 cm)
    SW7D         →  Sheets 6  & 5         (75–90 cm)
    SW8D         →  Sheets 5  & 4         (90–120 cm)
    SW9D         →  Sheets 4  & 3         (120–150 cm)
    """
    dssat_idx  = df_dssat_sw.set_index('DAS')
    common_das = hgs_Sheets_df.index.intersection(dssat_idx.index)

    fig, axes = plt.subplots(3, 3, figsize=(14, 11), sharex=True)
    #fig.suptitle(
    #    'Per-Layer VWC Comparison: DSSAT vs HGS  [1-D Coupled]\n'
    #    '(HGS = mean VWC of two bounding Sheets per depth interval)',
    #    fontsize=13)

    for ax, (dssat_col, idx_a, idx_b, depth_lbl) in zip(axes.flat, LAYER_MAP):
        dssat_vwc = dssat_idx.loc[common_das, dssat_col].replace(-99, np.nan)
        hgs_vwc   = (hgs_Sheets_df.loc[common_das, idx_a]
                     + hgs_Sheets_df.loc[common_das, idx_b]) / 2.0

        ax.plot(common_das, hgs_vwc,
                color='steelblue', linewidth=1.6, label='HGS')
        ax.plot(common_das, dssat_vwc,
                color='tomato',    linewidth=1.6, linestyle='--', label='DSSAT')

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


def task4_plot_vwc_comparison(hgs_Sheets_df, df_dssat_sw, df_vanilla_sw,
                              out_path='task4_VWC_comparison.png'):
    """
    Same 3×3 per-layer VWC panel as task4_plot_vwc_layers, with the
    stand-alone (uncoupled) Vanilla DSSAT run added as a third series.
    """
    dssat_idx   = df_dssat_sw.set_index('DAS')
    vanilla_idx = df_vanilla_sw.set_index('DAS')
    common_das  = hgs_Sheets_df.index.intersection(dssat_idx.index)
    vanilla_das = common_das.intersection(vanilla_idx.index)

    fig, axes = plt.subplots(3, 3, figsize=(14, 11), sharex=True)

    for ax, (dssat_col, idx_a, idx_b, depth_lbl) in zip(axes.flat, LAYER_MAP):
        dssat_vwc   = dssat_idx.loc[common_das, dssat_col].replace(-99, np.nan)
        vanilla_vwc = vanilla_idx.loc[vanilla_das, dssat_col].replace(-99, np.nan)
        hgs_vwc     = (hgs_Sheets_df.loc[common_das, idx_a]
                       + hgs_Sheets_df.loc[common_das, idx_b]) / 2.0

        ax.plot(common_das, hgs_vwc,
                color='steelblue', linewidth=1.6, label='HGS')
        ax.plot(common_das, dssat_vwc,
                color='tomato',    linewidth=1.6, linestyle='--', label='DSSAT')
        ax.plot(vanilla_das, vanilla_vwc,
                color='seagreen',  linewidth=1.6, linestyle=':',
                label='DSSAT stand-alone')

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
# TASK 3 – Run Comparison: test_free vs coupled_v5  (stress factors + VWC)
# ──────────────────────────────────────────────────────────────────────────────

def task5_stress_comparison(df_new_pg, df_v5_pg,
                            out_path='task5_stress_comparison.png'):
    """
    Compare the CERES-Wheat water-stress factors between the two coupled runs.

    PlantGro.OUT columns (stress indices: 0 = no stress, 1 = full stress):
      WFPD = water stress factor, photosynthesis (1 - SWFAC)
      WFGD = water stress factor, growth/expansion (1 - TURFAC)
    Pinpoints WHEN the free-drainage/new-K run relieves the water stress that
    limited yield in the constant-head/old-K coupled_v5 run.
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    for ax, col, title in zip(axes,
                              ['WFPD', 'WFGD'],
                              ['Water stress – photosynthesis (WFPD)',
                               'Water stress – growth (WFGD)']):
        for df, lbl, color in ((df_new_pg, RUN_LBL_NEW, 'steelblue'),
                               (df_v5_pg,  RUN_LBL_V5,  'tomato')):
            s = pd.to_numeric(df[col], errors='coerce').replace(-99, np.nan)
            ax.plot(df['DAS'], s, linewidth=1.6, color=color, label=lbl)
        ax.set_ylabel(f'{title}\n[0 = none, 1 = full stress]', fontsize=9)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle=':', alpha=0.5)
        ax.legend(fontsize=8, loc='upper left')

    axes[-1].set_xlabel('DAS (days after start)', fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'  [Saved] {out_path}')
    plt.close(fig)


def task5_vwc_run_comparison(df_new_sw, df_v5_sw,
                             out_path='task5_VWC_run_comparison.png'):
    """
    3×3 per-layer DSSAT VWC (SW1D–SW9D) comparison between the two coupled
    runs, to show where in the profile the water regimes diverge.
    """
    new_idx = df_new_sw.set_index('DAS')
    v5_idx  = df_v5_sw.set_index('DAS')

    fig, axes = plt.subplots(3, 3, figsize=(14, 11), sharex=True)

    for ax, (dssat_col, _idx_a, _idx_b, depth_lbl) in zip(axes.flat, LAYER_MAP):
        for idx, lbl, color, ls in ((new_idx, RUN_LBL_NEW, 'steelblue', '-'),
                                    (v5_idx,  RUN_LBL_V5,  'tomato',    '--')):
            s = pd.to_numeric(idx[dssat_col], errors='coerce').replace(-99, np.nan)
            ax.plot(idx.index, s, linewidth=1.6, color=color,
                    linestyle=ls, label=lbl)
        ax.set_title(depth_lbl, fontsize=9)
        ax.set_ylabel('VWC [-]', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, linestyle=':', alpha=0.5)
        ax.legend(fontsize=6, loc='best')

    for ax in axes[-1]:
        ax.set_xlabel('Simulation time (Days)', fontsize=9)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'  [Saved] {out_path}')
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# TASK 2 – Water Balance Comparison Table
# ──────────────────────────────────────────────────────────────────────────────

def task_water_balance_table(hgs_init_mm, hgs_final_mm, hgs_et_mm,
                              dssat_bal, final_day_et_mm=0.0,
                              out_path='coupled_water_balance.csv'):
    """
    Print and save the water-balance comparison table.

    DSSAT: all 6 components from SoilWatBal.OUT.
    HGS  : Initial Storage, Final Storage, and Total ET only.
           ET sub-components (Evaporation, Transpiration, PET) are not tracked
           by HGS in the coupled setup — they are calculated inside DSSAT and
           applied to HGS as nodal flux files ({day}nflux.txt).

    The HGS final storage is corrected by subtracting ``final_day_et_mm`` (the
    last-day DSSAT ETAA): HGS applies DSSAT ET as a nodal sink one day in
    arrears, so its final storage snapshot still holds the last day's ET water.
    Removing it aligns the HGS final balance with DSSAT.

    Parameters
    ----------
    hgs_init_mm  : HGS initial water storage (mm), VWC trapz of 0–1.5 m profile
    hgs_final_mm : HGS final water storage (mm), before final-day ET correction
    hgs_et_mm    : HGS total ET (mm), nodal-sink integral incl. final-day sink
    dssat_bal    : dict from parse_dssat_soilwatbal()
    final_day_et_mm : last-day DSSAT ETAA (mm) subtracted from HGS final storage
    out_path     : output CSV path

    Returns
    -------
    pd.DataFrame
    """
    labels    = [
        'Initial Water Storage',
        'Final Water Storage',
        'Total ET',
        'Total Evaporation',
        'Total Transpiration',
        'Total Potential ET',
    ]
    dssat_keys = [
        'initial_storage_mm',
        'final_storage_mm',
        'total_et_mm',
        'total_evaporation_mm',
        'total_transpiration_mm',
        'total_pet_mm',
    ]
    # Correct HGS final storage for the one-day nodal-sink lag (subtract the
    # last DSSAT ETAA that HGS has not yet removed from the profile).
    hgs_final_corr = hgs_final_mm - final_day_et_mm
    hgs_known = {
        'Initial Water Storage': hgs_init_mm,
        'Final Water Storage':   hgs_final_corr,
        'Total ET':              hgs_et_mm,
    }

    rows = []
    for label, dkey in zip(labels, dssat_keys):
        dssat_val = dssat_bal.get(dkey, float('nan'))
        hgs_val   = hgs_known.get(label)          # None for components N/A

        if hgs_val is not None and not np.isnan(hgs_val):
            diff = round(hgs_val - dssat_val, 2)
            rows.append({
                'Variable':           label,
                'DSSAT (mm)':         round(dssat_val, 2),
                'HGS (mm)':           round(hgs_val,   2),
                'Diff: HGS − DSSAT':  diff,
            })
        else:
            rows.append({
                'Variable':           label,
                'DSSAT (mm)':         round(dssat_val, 2),
                'HGS (mm)':           '—',
                'Diff: HGS − DSSAT':  '—',
            })

    df_table = pd.DataFrame(rows).set_index('Variable')

    # ── Console output ─────────────────────────────────────────────────────────
    width = 74
    print('\n' + '=' * width)
    print('  Water Balance Summary: DSSAT vs HGS  [1-D Coupled]  (units: mm)')
    print('  Note: HGS ET sub-components not tracked — DSSAT provides total ET via nflux')
    print('=' * width)
    print(df_table.to_string())
    print('=' * width + '\n')

    # ── CSV ────────────────────────────────────────────────────────────────────
    df_table.to_csv(out_path)
    print(f'  [Saved] {out_path}')
    return df_table


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main():
    sep = '─' * 62
    print(f'\n{"═" * 62}')
    print('  HGS-DSSAT 1-D Coupled Diagnostic Script')
    print(f'{"═" * 62}\n')
    print(f'  Repo root  : {REPO_ROOT}')
    print(f'  Output dir : {OUTPUT_DIR}\n')

    # ── [1/3] Parse HGS observation-well VWC (all days) ──────────────────────
    print(sep)
    print(f'  [1/3] Parsing HGS observation_well_flow files  (days 0–{N_DAYS-1}) …')
    print(sep)
    hgs_times, hgs_vwc_arr, hgs_z_arr = parse_coupled_hgs_obs_well(
        HGS_DIR, N_DAYS)
    print(f'       {len(hgs_times):,} ZONE timesteps parsed.')
    print(f'       Time range: {hgs_times.min():.3f} – {hgs_times.max():.3f} d\n')

    # ── [2/3] Parse HGS water_balance 'nodal' ET column (all days) ──────────
    print(sep)
    print('  [2/3] Parsing HGS water_balance (nodal ET) files …')
    print(sep)
    df_wb = parse_coupled_hgs_water_balance(HGS_DIR, N_DAYS)
    print(f'       {len(df_wb):,} rows parsed.')
    print(f'       Time range: {df_wb.abs_time.min():.3f} – '
          f'{df_wb.abs_time.max():.3f} d\n')

    # ── [3/3] Parse DSSAT files ───────────────────────────────────────────────
    print(sep)
    print('  [3/3] Parsing DSSAT SoilWat.OUT and SoilWatBal.OUT …')
    print(sep)
    df_dssat_sw = parse_dssat_soilwat(DSSAT_DIR / 'SoilWat.OUT')
    dssat_bal   = parse_dssat_soilwatbal(DSSAT_DIR / 'SoilWatBal.OUT')
    etaa_last_mm = parse_dssat_et_last_etaa(DSSAT_DIR / 'ET.OUT')
    print(f'       SoilWat : {len(df_dssat_sw):,} days  '
          f'(DAS {int(df_dssat_sw.DAS.min())}–{int(df_dssat_sw.DAS.max())})\n')

    # ── Compute derived quantities ────────────────────────────────────────────
    hgs_Sheets_df = hgs_all_Sheets_daily(hgs_times, hgs_vwc_arr)
    hgs_init_mm  = hgs_storage_mm(hgs_vwc_arr, hgs_z_arr, 0)
    hgs_final_mm = hgs_storage_mm(hgs_vwc_arr, hgs_z_arr, -1)
    hgs_et_mm    = hgs_total_et_mm(df_wb, HGS_AREA_M2,
                                   final_day_et_mm=etaa_last_mm)

    print(f'  HGS Initial Water Storage : {hgs_init_mm:.1f} mm  '
          f'(first obs-well timestep, 0–1.5 m trapz)')
    print(f'  HGS Final   Water Storage : {hgs_final_mm:.1f} mm  '
          f'(last  obs-well timestep, 0–1.5 m trapz)')
    print(f'  DSSAT final-day ETAA      : {etaa_last_mm:.3f} mm  '
          f'(closing nodal sink; HGS final corrected to {hgs_final_mm - etaa_last_mm:.1f} mm)')
    print(f'  HGS Total ET (nodal sink) : {hgs_et_mm:.1f} mm  '
          f'(incl. final-day ETAA)\n')


    # ── Generate outputs ──────────────────────────────────────────────────────
    out_dir = OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    print(sep)
    print('  Generating task4_VWC_layer.png …')
    print(sep)
    task4_plot_vwc_layers(
        hgs_Sheets_df, df_dssat_sw,
        out_path=str(out_dir / 'task4_VWC_layer.png'))

    print(sep)
    print('  Generating task4_VWC_comparison.png …')
    print(sep)
    df_vanilla_sw = parse_dssat_soilwat(VANILLA_DSSAT_DIR / 'SoilWat.OUT')
    task4_plot_vwc_comparison(
        hgs_Sheets_df, df_dssat_sw, df_vanilla_sw,
        out_path=str(out_dir / 'task4_VWC_comparison.png'))

    print(sep)
    print('  Generating run comparison vs coupled_v5 (stress + VWC) …')
    print(sep)
    if (V5_DSSAT_DIR / 'PlantGro.OUT').exists():
        df_new_pg = parse_dssat_soilwat(DSSAT_DIR / 'PlantGro.OUT')
        df_v5_pg  = parse_dssat_soilwat(V5_DSSAT_DIR / 'PlantGro.OUT')
        task5_stress_comparison(
            df_new_pg, df_v5_pg,
            out_path=str(out_dir / 'task5_stress_comparison.png'))
        df_v5_sw = parse_dssat_soilwat(V5_DSSAT_DIR / 'SoilWat.OUT')
        task5_vwc_run_comparison(
            df_dssat_sw, df_v5_sw,
            out_path=str(out_dir / 'task5_VWC_run_comparison.png'))
    else:
        print(f'  [Skipped] {V5_DSSAT_DIR} outputs not found.')

    print(sep)
    print('  Generating water balance table …')
    print(sep)
    task_water_balance_table(
        hgs_init_mm, hgs_final_mm, hgs_et_mm,
        dssat_bal, final_day_et_mm=etaa_last_mm,
        out_path=str(out_dir / 'coupled_water_balance.csv'))

    print(f'\n{"═" * 62}')
    print('  All outputs saved.  Diagnostic complete.')
    print(f'{"═" * 62}\n')


if __name__ == '__main__':
    main()
