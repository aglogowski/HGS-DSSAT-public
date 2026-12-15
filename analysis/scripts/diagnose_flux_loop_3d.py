"""
diagnose_flux_loop_3d.py
========================
3-D spatial extension of diagnose_flux_loop.py for the coupled_FSM_v2 model.

Handles N independent nodal control volumes, each coupled to its own DSSAT
simulation.  Spatial geometry, layer counts, and sheet numbers are loaded
dynamically from mapping_pkl.p and the HGS grok file — no hardcoded constants.

Key architecture notes:
───────────────────────
  Source of VWC   : Nodal FMB  ``VWC{k}`` columns  (N_SHEETS-sheet file)
  Surface flux    : ``QV-{OLF_SHEET}``  (OLF dual-node sheet; top PM sheet + 1)
  DRN file        : ``DRN_nodal_{day}.inp`` in ``dssat/{node}/data/``
  DSSAT data      : Per-node folder ``dssat/{node}/data/``
  Node areas      : loaded from mapping_pkl.p hncvdm dict (CVFE areas [m²])

Sheet/layer mapping (N_SHEETS-sheet nodal FMB; derived from mapping)
──────────────────────────────────────────────────────────────────────
  Sheet OLF_SHEET = OLF surface node (only QV+/QV- columns; no VWC/Volume)
  Sheet TOP_SHEET = PM top node  → top boundary of DSSAT layer 1
  For DSSAT layer L (1–N_LAYERS):
    top-node sheet  = OLF_SHEET - L  (VWC{OLF_SHEET-L})
    bot-node sheet  = TOP_SHEET - L  (VWC{TOP_SHEET-L})
    element volume  = Volume{TOP_SHEET-L}  (half-element nodal CV)

VWC-cascade for DRN_HGS(L+1)
──────────────────────────────
  dq_L  = (ΔVWC_{OLF_SHEET-L} + ΔVWC_{TOP_SHEET-L}) / 2 × h_L × 100  [cm]
  DRN_HGS(L+1) = DRN_HGS(L) − dq_L + ET_correction_cm(L)

Area-weighted aggregate (master audit)
───────────────────────────────────────
  For any per-node scalar X_i:
    X_weighted = Σ_i (X_i × A_i) / A_total     [area fraction weighted]

nflux per-node attribution
───────────────────────────
  File ordering: sorted PM sheets [MIN_SHEET..TOP_SHEET], for each sheet sorted
  nodes [1..N_COLS].  For DSSAT layer L, ET applied at sheet (OLF_SHEET-L):
    sheet 0-index in sorted list = OLF_SHEET - L - MIN_SHEET
    val index for node n (0-based col_idx) = sheet_idx × N_COLS + col_idx

Outputs
───────
  diagnostics_3d/flux_loop_audit_3d.csv          per-(day, layer, node)
  diagnostics_3d/flux_loop_audit_3d_area_avg.csv area-weighted summary per-(day, layer)
  diagnostics_3d/fig_nflux_vs_wb_nodal.png        zone-total + per-node contributions
  diagnostics_3d/fig_residuals.png                VWC residuals per layer, all nodes
  diagnostics_3d/fig_VWC_comparison.png           DSSAT SW realisations + HGS bracket
  diagnostics_3d/fig_diff_columns.png             day-by-day VWC diff per node × top-3 layers
"""

import os
import re
import glob
import pickle
import warnings
from datetime import datetime as _dt

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# =============================================================================
# CONFIGURATION
# =============================================================================

# HGS output-file prefix. Use 'FSM_e' for the coupled_FSM model.
# NOTE: for the Coupled_1_D_9_area_restart variant set MODEL_NAME = 'lys_e_for_FSM'.
MODEL_NAME = 'FSM_e' #lys_e_for_FSM FSM_e lys_e_triangular_FSM

START_DAY = 1
END_DAY   = None   # None = auto-detect from DRN_nodal_*.inp in node 1

# Resolve paths relative to the repository so the script is portable across
# machines. This file lives at
#   <repo>/codebase/pyHGSDSSAT/High_prio_diagnostic/diagnose_flux_loop_3d.py
# so the repo root is four directories up.
REPO_ROOT   = os.path.dirname(os.path.dirname(os.path.dirname(
                  os.path.dirname(os.path.abspath(__file__)))))

# Input coupled-model directory under <repo>/model.
#   'coupled_FSM'   -> MODEL_NAME = 'FSM_e'         (default)
#   'coupled_FSM_1_D' is also possible (same MODEL_NAME).
MODEL_DIR_NAME = 'Coupled_FSM_20261123'   # or 'coupled_FSM_1_D'

# Output diagnostics directory under <repo>/analysis.
#   'Coupled_FSM'                  -> MODEL_NAME = 'FSM_e'         (default)
#   'Coupled_1_D_9_area_restart'   -> MODEL_NAME = 'lys_e_for_FSM' (set above)
OUT_DIR_NAME   = 'Coupled_FSM_20261123'   # or 'Coupled_1_D_9_area_restart'

BASE_DIR    = os.path.join(REPO_ROOT,'HGS-DSSAT' ,'model', MODEL_DIR_NAME)
HGS_DIR     = os.path.join(BASE_DIR, 'hgs')
DSSAT_DIR   = os.path.join(BASE_DIR, 'dssat')   # root; per-node is DSSAT_DIR/{node}/data
OUT_DIR     = os.path.join(REPO_ROOT, 'HGS-DSSAT', 'analysis', OUT_DIR_NAME)

# Per-(node, layer) step-by-step flux-transformation audit plots are written
# into layer-specific folders OUT_DIR/flux_audit_{L}/  (one dedicated figure per
# layer, never sharing a figure across layers).  See plot_flux_chain_per_node.

# ── Spatial geometry ──────────────────────────────────────────────────────────
# Dynamic configuration from mapping_pkl.p + grok
with open(os.path.join(BASE_DIR, 'mapping', 'mapping_pkl.p'), 'rb') as _f:
    _mapping = pickle.load(_f)

_hncvdm = _mapping['hncvdm']   # {node_id_str: [dssat_id_str, cvfe_area_m2]}
_dlhl   = _mapping['dlhl']     # {dssat_layer: hgs_element_sheet}
_hnsdb  = _mapping['hnsdb']    # {pm_sheet: dssat_layer_index}

# Node geometry
NODES         = sorted([int(k) for k in _hncvdm.keys()])
# 0-based position of each node within the ASCENDING NUMERIC node ordering.
# This is the order the nflux generator writes nodes (sorted by key=int) and the
# order HGS applies the flux-nodal BC, so it is the correct column index into the
# nflux value list.  Using NODE_POS instead of (n-1) is robust to non-contiguous
# node ids (e.g. a subset of the mesh).
NODE_POS      = {n: i for i, n in enumerate(NODES)}
NODE_AREAS    = {int(k): float(v[1]) for k, v in _hncvdm.items()}
TOTAL_AREA_M2 = sum(NODE_AREAS.values())
NODE_FRAC     = {n: NODE_AREAS[n] / TOTAL_AREA_M2 for n in NODES}

# Sheet / layer configuration (derived from mapping)
DS_LAYERS = sorted(_dlhl.keys())                    # [1, 2, ..., N_layers]
TOP_SHEET = int(max(_hnsdb.keys()))                 # highest PM sheet
OLF_SHEET = TOP_SHEET + 1                          # OLF surface sheet
MIN_SHEET = int(min(_hnsdb.keys()))                 # lowest PM sheet
N_LAYERS  = len(DS_LAYERS)                          # 9
N_SHEETS  = OLF_SHEET                               # total sheets incl. OLF node


def _load_th_from_grok(_hgs_dir, _model_name, _ds_layers):
    """Read layer thicknesses [m] from grok 'proportional sublayering' block."""
    for _gp in [os.path.join(_hgs_dir, _model_name + '_day0.grok'),
                os.path.join(_hgs_dir, _model_name + '.grok')]:
        if not os.path.isfile(_gp):
            continue
        with open(_gp) as _fh:
            _glines = _fh.readlines()
        _ps = [i for i, ln in enumerate(_glines)
               if 'proportional sublayering' in ln.lower()]
        if not _ps:
            continue
        _vals = []
        for _ln in _glines[_ps[-1] + 1:]:
            _s = _ln.strip()
            if not _s or _s.startswith('!') or _s.startswith('#'):
                continue
            if _s.lower().startswith('end'):
                break
            try:
                _vals.append(float(_s))
            except ValueError:
                break
        _thk = _vals[1:]   # first value is sublayer count
        if len(_thk) >= len(_ds_layers):
            return {L: _thk[L - 1] for L in _ds_layers}
    raise RuntimeError(
        f'Could not read layer thicknesses from grok in {_hgs_dir!r}. '
        f'Tried: {_model_name}_day0.grok, {_model_name}.grok')


TH_M  = _load_th_from_grok(HGS_DIR, MODEL_NAME, DS_LAYERS)
TH_CM = {L: v * 100.0 for L, v in TH_M.items()}

# ET application window duration [fractional days] — must match grok time-file-table
# 0.0416664 = 1-hour burst; 1.0 = full-day uniform spread.
_ET_END_D = 0.0416664


# =============================================================================
# PATH HELPERS
# =============================================================================

def _nfmb_path(day: int, node: int) -> str:
    """Path to nodal_fluid_mass_balance.{node}.dat for HGS day *day*."""
    return os.path.join(
        HGS_DIR,
        f'{MODEL_NAME}_day{day}o.nodal_fluid_mass_balance.{node}.dat')


def _drn_nodal_path(day: int, node: int) -> str:
    """Path to DRN_nodal_{day}.inp in DSSAT node *node* data folder."""
    return os.path.join(DSSAT_DIR, str(node), 'data', f'DRN_nodal_{day}.inp')


def _dssat_data_dir(node: int) -> str:
    return os.path.join(DSSAT_DIR, str(node), 'data')


def _nflux_path(day: int) -> str:
    """Archive nflux file written by the coupling script."""
    return os.path.join(HGS_DIR, f'{day}nflux.txt')


def _wb_path(day: int) -> str:
    return os.path.join(HGS_DIR, f'{MODEL_NAME}_day{day}o.water_balance.dat')


# =============================================================================
# SHEET / LAYER MAPPING  ( nodal FMB)
# =============================================================================

def top_vwc_col(L: int) -> str:
    """VWC column for the TOP boundary node of DSSAT layer L.
    L=1 → VWC{OLF_SHEET-1:02d}, L=N → VWC{OLF_SHEET-N:02d}."""
    return f'VWC{OLF_SHEET - L:02d}'


def bot_vwc_col(L: int) -> str:
    """VWC column for the BOTTOM boundary node of DSSAT layer L.
    L=1 → VWC{TOP_SHEET-1:02d}, L=N → VWC{TOP_SHEET-N:02d}."""
    return f'VWC{TOP_SHEET - L:02d}'


def _layer_label(L: int) -> str:
    top_cm = round(sum(TH_M[l] * 100 for l in DS_LAYERS[:L - 1]), 0)
    bot_cm = round(top_cm + TH_M[L] * 100, 0)
    return f'L{L}  ({int(top_cm)}–{int(bot_cm)} cm)'


def _node_label(n: int) -> str:
    return f'N{n} ({NODE_AREAS[n]:.2f} m²)'


# =============================================================================
# NODAL FMB PARSER
# =============================================================================

def parse_nfmb(day: int, node: int) -> tuple[pd.DataFrame, float]:
    """Parse a nodal_fluid_mass_balance.{node}.dat file.

    Returns
    -------
    df        : pd.DataFrame  with all columns; extra column 'dt' for timestep width
    poly_area : float         Polygon control volume area [m²] from file header
    """
    path = _nfmb_path(day, node)
    with open(path, 'r') as fh:
        lines = fh.readlines()

    # ── read polygon control volume area from header ──────────────────────────
    poly_line = next(
        (ln for ln in lines if 'Polygon control volume area' in ln), None)
    if poly_line is None:
        raise RuntimeError(
            f'[NFMB] "Polygon control volume area" not found in {path}')
    poly_area = float(poly_line.split(':')[-1].strip())

    # ── VARIABLES line ────────────────────────────────────────────────────────
    var_line = next(ln for ln in lines if ln.strip().startswith('VARIABLES='))
    col_names = [c.replace('"', '').strip()
                 for c in var_line.strip().split('=', 1)[1].split(',')]

    # ── data start ────────────────────────────────────────────────────────────
    data_start = next(i + 1 for i, ln in enumerate(lines) if 'Zone T=' in ln)
    df = pd.read_csv(
        path, skiprows=data_start, names=col_names,
        sep=r'\s+', engine='python', header=None)
    df['dt'] = df['Time'].diff()
    df.loc[df.index[0], 'dt'] = df['Time'].iloc[0]
    return df, poly_area


def _get_vwc_at_time(df: pd.DataFrame, col: str, target_t: float) -> float:
    """Return VWC from *df[col]* at the row nearest to *target_t*."""
    if col not in df.columns:
        return np.nan
    idx = (df['Time'] - target_t).abs().idxmin()
    return float(df.loc[idx, col])


# =============================================================================
# DRN_NODAL LOADER
# =============================================================================

def load_drn_nodal(day: int, node: int) -> np.ndarray:
    """Load DRN_nodal_{day}.inp for *node*.

    Returns an (N_LAYERS+1)-element float array [cm/d]:
      index 0          → DRN_HGS(1)         OLF surface inflow
      index 1..N_LAYERS → DRN_HGS(2..N+1)   bottom boundary of each DSSAT layer

    The file may contain additional zero-padded values (Fortran reads only the
    first N_LAYERS+1); at least N_LAYERS+1 values are required.
    """
    path = _drn_nodal_path(day, node)
    with open(path) as fh:
        text = fh.read()
    vals = np.fromstring(text, sep=' ')
    n_req = len(DS_LAYERS) + 1   # DRN(1) .. DRN(N_LAYERS+1)
    if len(vals) < n_req:
        raise ValueError(
            f'DRN_nodal_{day}.inp node {node} has {len(vals)} values '
            f'(need ≥ {n_req})')
    return vals[:n_req]


# =============================================================================
# DSSAT TXT LOADERS (per node)
# =============================================================================

def load_dssat_txt_node(filename: str, node: int) -> pd.DataFrame:
    """Load a DSSAT write_to_file output from node *node*'s data folder.

    Format: <day>  <val_L1>  ...  <val_L20>
    Returns DataFrame indexed by integer day, columns '1'..'20'.
    """
    path = os.path.join(_dssat_data_dir(node), filename)
    df = pd.read_csv(path, sep=r'\s+', header=None, engine='python')
    n = df.shape[1]
    df.columns = ['day'] + [str(i) for i in range(1, n)]
    df['day'] = df['day'].astype(int)
    return df.set_index('day')


def _try_load_node(filename: str, node: int) -> pd.DataFrame | None:
    path = os.path.join(_dssat_data_dir(node), filename)
    if os.path.exists(path):
        return load_dssat_txt_node(filename, node)
    return None


def _safe_float_node(df: pd.DataFrame | None, row_key: int, col: str) -> float:
    if df is None or row_key not in df.index:
        return np.nan
    v = df.loc[row_key, col]
    return float(v) if not pd.isna(v) else np.nan


# =============================================================================
# DAY AUTO-DETECTION
# =============================================================================

def auto_detect_days_3d() -> list[int]:
    """Return sorted list of HGS simulation days from nodal_fluid_mass_balance
    files for the first node (NODES[0]; guaranteed to exist in any valid run)."""
    ref_node = NODES[0]
    days = []
    pat  = os.path.join(
        HGS_DIR,
        f'{MODEL_NAME}_day*o.nodal_fluid_mass_balance.{ref_node}.dat')
    for f in glob.glob(pat):
        m = re.search(r'_day(\d+)o\.nodal_fluid_mass_balance', f, re.IGNORECASE)
        if m:
            days.append(int(m.group(1)))
    return sorted(days)


# =============================================================================
# NFLUX PER-NODE ATTRIBUTION
# =============================================================================

def load_nflux_per_layer_per_node(day: int) -> dict:
    """Parse {day}nflux.txt and return per-layer, per-node ET in mm/d.

    File ordering: sorted PM sheets [MIN_SHEET..TOP_SHEET], for each sheet
    sorted nodes [1..N_COLS].  For DSSAT layer L, ET applied at sheet
    (OLF_SHEET-L):
        sheet 0-index in sorted list = OLF_SHEET - L - MIN_SHEET
        val index for node n (0-based col_idx) = sheet_idx * N_COLS + col_idx

    Returns
    -------
    result : dict  {L: {node: et_mm/d  (negative = extraction)}}
             for L in DS_LAYERS, node in NODES.  Empty dict if file missing.

    Also returns the layer totals (area-weighted mm/d over total domain):
        et_total[L] = sum over nodes of (rate × _ET_END_D × 1000 / TOTAL_AREA_M2)
    """
    path = _nflux_path(day)
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        lines = fh.readlines()
    n_total = int(lines[0].strip())
    vals = np.array([float(ln.strip()) for ln in lines[1:n_total + 1]])  # m³/d

    result = {}
    for L in range(1, N_LAYERS + 1):
        sheet_idx = OLF_SHEET - L - MIN_SHEET   # 0-based index in sorted PM sheet list
        result[L] = {}
        for n in NODES:
            idx = sheet_idx * len(NODES) + NODE_POS[n]
            if idx < len(vals):
                rate = float(vals[idx])          # m³/d (negative = sink)
                # ET over node area [mm/d]: daily_vol / node_area × 1000
                daily_vol = rate * _ET_END_D     # m³ (negative)
                et_mm_node = daily_vol * 1000.0 / NODE_AREAS[n]
                result[L][n] = et_mm_node
    return result


def load_nflux_per_node_totals(day: int) -> dict:
    """Return each node's total ET contribution [mm/d over total domain area].

    Sums ALL sheets [MIN_SHEET..TOP_SHEET] for each node so that the sum across
    nodes equals the global total nflux — matching the stacked-bar invariant.

    File layout: sorted PM sheets × sorted nodes, so for node n (0-based col_idx)
    across all n_sheets_in_file sheets:
        val_index = sheet_idx × N_COLS + col_idx    for sheet_idx in 0..n_sheets-1

    Returns
    -------
    totals : dict  {node: contribution_mm/d (negative = extraction)}
             for node in NODES.  Empty dict if file missing.
    """
    path = _nflux_path(day)
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        lines = fh.readlines()
    n_total = int(lines[0].strip())
    vals = np.array([float(ln.strip()) for ln in lines[1:n_total + 1]])

    totals = {}
    n_sheets_in_file = n_total // len(NODES)   # should be 10
    for n in NODES:
        node_rate = sum(
            float(vals[si * len(NODES) + NODE_POS[n]])
            for si in range(n_sheets_in_file)
            if si * len(NODES) + NODE_POS[n] < len(vals)
        )   # m³/d_rate (negative)
        totals[n] = node_rate * _ET_END_D * 1000.0 / TOTAL_AREA_M2  # mm/d (neg)
    return totals


def load_nflux_total_by_day(day: int) -> dict:
    """Return per-day nflux totals: total rate, daily m³, mm/d.

    Returns empty dict if file missing.
    """
    path = _nflux_path(day)
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        lines = fh.readlines()
    n_total = int(lines[0].strip())
    vals = np.array([float(ln.strip()) for ln in lines[1:n_total + 1]])
    total_rate   = float(vals.sum())
    nflux_daily  = total_rate * _ET_END_D
    nflux_mm     = nflux_daily * 1000.0 / TOTAL_AREA_M2
    return {
        'nflux_rate_m3_d': total_rate,
        'nflux_daily_m3' : nflux_daily,
        'nflux_mm'       : nflux_mm,
    }


# =============================================================================
# WATER BALANCE (global)
# =============================================================================

def _load_water_balance(day: int) -> dict:
    """Parse water_balance.dat for HGS day *day*.

    The nodal-sink column is located dynamically from the VARIABLES= header
    (any column whose name contains 'nodal', case-insensitive).  Falls back to
    column index 2 if the header is absent or no match is found.
    """
    rows = []
    nodal_idx = 2   # safe default
    with open(_wb_path(day), encoding='utf-8') as fh:
        lines = fh.readlines()

    # Locate VARIABLES= line and extract column names
    for ln in lines[:30]:
        if 'VARIABLES' in ln and '=' in ln:
            raw_names = [c.replace('"', '').strip()
                         for c in ln.strip().split('=', 1)[1].split(',')]
            for i, name in enumerate(raw_names):
                if 'nodal' in name.lower():
                    nodal_idx = i
                    break
            break

    for ln in lines:
        stripped = ln.strip()
        if stripped and stripped[0] not in ('#', 'T', 'V', 'D', 'Z'):
            try:
                row = [float(x) for x in stripped.split()]
                if len(row) >= 7:
                    rows.append(row)
            except ValueError:
                pass

    arr = np.array(rows)
    nc  = arr.shape[1]
    return {
        'time'       : arr[:, 0],
        'nodal'      : arr[:, nodal_idx],
        '_nodal_idx' : nodal_idx,          # diagnostic: which column was used
        'error'      : arr[:, 8] if nc > 8 else np.zeros(len(arr)),
    }


def compute_et_day_summary_3d(days: list) -> pd.DataFrame:
    """Build per-day comparison: total nflux vs WB nodal integral.

    Integrates the global nflux total and the water_balance.dat nodal sink
    column over each simulation day and converts both to mm/d using
    TOTAL_AREA_M2 (loaded dynamically from mapping_pkl.p).

    Returns DataFrame indexed by hgs_day with columns:
        nflux_rate_m3_d, nflux_daily_m3, nflux_mm,
        WB_nodal_daily_m3, WB_nodal_mm, diff_mm
    """
    records = []
    for d in days:
        nflux_info = load_nflux_total_by_day(d)
        if not nflux_info:
            continue
        if not os.path.exists(_wb_path(d)):
            continue
        try:
            wb = _load_water_balance(d)
        except Exception as e:
            warnings.warn(f'Day {d}: WB load error — {e}')
            continue
        if records == [] and '_nodal_idx' in wb:
            print(f'  [WB] nodal column index = {wb["_nodal_idx"]} '
                  f'(auto-detected from VARIABLES header)')
        t    = wb['time']
        nodal = wb['nodal']
        dt   = np.empty_like(t); dt[0] = t[0]; dt[1:] = np.diff(t)
        wb_daily = float((nodal * dt).sum())
        wb_mm    = wb_daily * 1000.0 / TOTAL_AREA_M2
        records.append({
            'hgs_day'          : d,
            'nflux_rate_m3_d'  : nflux_info['nflux_rate_m3_d'],
            'nflux_daily_m3'   : nflux_info['nflux_daily_m3'],
            'nflux_mm'         : nflux_info['nflux_mm'],
            'WB_nodal_daily_m3': wb_daily,
            'WB_nodal_mm'      : wb_mm,
            'diff_mm'          : nflux_info['nflux_mm'] - wb_mm,
        })
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).set_index('hgs_day')


# =============================================================================
# 3-D AUDIT TABLE
# =============================================================================

def build_audit_table_3d(
        days: list,
        sw_by_node:         dict,
        swdelts_by_node:    dict,
        swdeltx_mm_by_node: dict | None = None,
        swdeltu_mm_by_node: dict | None = None,
        swdeltx_bwb_by_node:dict | None = None,
        swdeltu_bwb_by_node:dict | None = None,
        nflux_by_day_node:  dict | None = None,
) -> pd.DataFrame:
    """Build per-(hgs_day, layer, node) audit DataFrame.

    Parameters
    ----------
    days                : list of int — HGS days to process
    sw_by_node          : {node: sw_df}  — SW_beforeWB per node (indexed by DAS)
    swdelts_by_node     : {node: swdelts_df}
    swdeltx_mm_by_node  : {node: df} or None
    swdeltu_mm_by_node  : {node: df} or None
    swdeltx_bwb_by_node : {node: df} or None
    swdeltu_bwb_by_node : {node: df} or None
    nflux_by_day_node   : {day: {L: {node: mm/d}}} or None

    Returns
    -------
    df_audit : pd.DataFrame  indexed by ['hgs_day', 'layer', 'node']
    df_area  : pd.DataFrame  area-weighted aggregate indexed by ['hgs_day', 'layer']
    """
    records = []

    for d in days:
        dssat_das = d + 1   # DSSAT DAS that reads DRN produced by HGS day d

        for node in NODES:
            # ── load nodal FMB ────────────────────────────────────────────────
            try:
                nfmb_df, poly_area = parse_nfmb(d, node)
            except (FileNotFoundError, RuntimeError, ValueError) as e:
                warnings.warn(f'Day {d} node {node}: NFMB not loaded — {e}')
                continue

            # ── load DRN_nodal ────────────────────────────────────────────────
            try:
                drn = load_drn_nodal(d, node)
            except (FileNotFoundError, ValueError) as e:
                warnings.warn(f'Day {d} node {node}: DRN not loaded — {e}')
                continue

            sw_df       = sw_by_node.get(node)
            swdelts_df  = swdelts_by_node.get(node)
            swdeltx_mm  = (swdeltx_mm_by_node or {}).get(node)
            swdeltu_mm  = (swdeltu_mm_by_node or {}).get(node)
            swdeltx_bwb = (swdeltx_bwb_by_node or {}).get(node)
            swdeltu_bwb = (swdeltu_bwb_by_node or {}).get(node)

            for L in range(1, N_LAYERS + 1):
                top_col = top_vwc_col(L)    # VWC{OLF_SHEET-L}
                bot_col = bot_vwc_col(L)    # VWC{TOP_SHEET-L}

                # ── VWC from nodal FMB (end of day) ───────────────────────────
                vwc_top = _get_vwc_at_time(nfmb_df, top_col, 1.0)
                vwc_bot = _get_vwc_at_time(nfmb_df, bot_col, 1.0)
                vwc_avg = (vwc_top + vwc_bot) / 2.0

                # ── VWC from nodal FMB (start of day, t ≈ 0) ──────────────────
                # element-average VWC at the first sub-daily timestep; paired
                # with vwc_avg (end of day) to form the daily storage change.
                vwc_top_start = _get_vwc_at_time(nfmb_df, top_col, 0.0)
                vwc_bot_start = _get_vwc_at_time(nfmb_df, bot_col, 0.0)
                vwc_avg_start = (vwc_top_start + vwc_bot_start) / 2.0

                # daily HGS storage change ΔVWC = VWC(end) − VWC(start) [cm³/cm³]
                dVWC_hgs_daily = (
                    vwc_avg - vwc_avg_start
                    if np.isfinite(vwc_avg) and np.isfinite(vwc_avg_start)
                    else np.nan
                )

                # VWC at end of ET window
                vwc_top_et = _get_vwc_at_time(nfmb_df, top_col, _ET_END_D)
                vwc_bot_et = _get_vwc_at_time(nfmb_df, bot_col, _ET_END_D)
                vwc_et_end = (vwc_top_et + vwc_bot_et) / 2.0

                dVWC_drain_mm = (
                    (vwc_avg - vwc_et_end) * TH_CM[L] * 10.0
                    if np.isfinite(vwc_avg) and np.isfinite(vwc_et_end)
                    else np.nan
                )

                # ── DRN values ────────────────────────────────────────────────
                drn_in  = float(drn[L - 1])   # DRN_HGS(L)
                drn_out = float(drn[L])        # DRN_HGS(L+1)
                drn_net = drn_in - drn_out

                # ── SWDELTS from formula ──────────────────────────────────────
                swdelts_formula = drn_net / TH_CM[L]

                # ── DSSAT SW (before/after WB) ────────────────────────────────
                sw_start = _safe_float_node(sw_df, dssat_das,     str(L))
                sw_end   = _safe_float_node(sw_df, dssat_das + 1, str(L))
                dsw_vol  = (sw_end - sw_start
                             if np.isfinite(sw_start) and np.isfinite(sw_end)
                             else np.nan)
                dsw_mm   = (dsw_vol * TH_CM[L] * 10.0
                             if np.isfinite(dsw_vol) else np.nan)

                # ── SWDELTS from DSSAT file ───────────────────────────────────
                swdelts_dssat = _safe_float_node(swdelts_df, dssat_das, str(L))
                swdelts_dssat_mm = (swdelts_dssat * TH_CM[L] * 10.0
                                     if np.isfinite(swdelts_dssat) else np.nan)
                swdelts_formula_mm = swdelts_formula * TH_CM[L] * 10.0

                # ── ET analysis ───────────────────────────────────────────────
                sx_mm = _safe_float_node(swdeltx_mm, d,  str(L))
                su_mm = _safe_float_node(swdeltu_mm, d,  str(L))
                et_dssat_mm = (sx_mm + su_mm
                                if np.isfinite(sx_mm) and np.isfinite(su_mm)
                                else np.nan)

                et_nflux_mm = np.nan
                if nflux_by_day_node and d in nflux_by_day_node:
                    et_nflux_mm = nflux_by_day_node[d].get(L, {}).get(node, np.nan)

                sx_bwb = _safe_float_node(swdeltx_bwb, dssat_das, str(L))
                su_bwb = _safe_float_node(swdeltu_bwb, dssat_das, str(L))
                dvwc_et = (sx_bwb + su_bwb
                            if np.isfinite(sx_bwb) and np.isfinite(su_bwb)
                            else np.nan)

                # ── Residuals ─────────────────────────────────────────────────
                resid_vwc_dssat = (vwc_avg - sw_end
                                    if np.isfinite(sw_end) else np.nan)
                # ET-corrected DSSAT SW: add back the ET removed during this
                # DSSAT day (dvwc_et ≤ 0, cm³/cm³) so it is on the same pre-ET
                # footing as the HGS end-of-day VWC (which carries lagged ET).
                sw_end_et = (sw_end - dvwc_et
                             if np.isfinite(sw_end) and np.isfinite(dvwc_et)
                             else np.nan)
                resid_vwc_dssat_et = (vwc_avg - sw_end_et
                                       if np.isfinite(sw_end_et) else np.nan)
                resid_swdelts   = (swdelts_formula - swdelts_dssat
                                    if np.isfinite(swdelts_dssat) else np.nan)
                resid_et        = (et_nflux_mm - et_dssat_mm
                                    if np.isfinite(et_nflux_mm) and np.isfinite(et_dssat_mm)
                                    else np.nan)

                records.append({
                    'hgs_day'             : d,
                    'dssat_das'           : dssat_das,
                    'layer'               : L,
                    'node'                : node,
                    'poly_area_m2'        : poly_area,
                    'area_frac'           : NODE_FRAC[node],
                    # VWC from nodal FMB
                    'VWC_hgs_top'         : vwc_top,
                    'VWC_hgs_bot'         : vwc_bot,
                    'VWC_hgs_avg'         : vwc_avg,           # end of day
                    'VWC_hgs_avg_start'   : vwc_avg_start,     # start of day
                    'dVWC_hgs_daily'      : dVWC_hgs_daily,    # end − start [cm³/cm³]
                    'VWC_hgs_et_end'      : vwc_et_end,
                    'dVWC_hgs_drain_mm'   : dVWC_drain_mm,
                    # DRN
                    'DRN_in_cm_d'         : drn_in,
                    'DRN_out_cm_d'        : drn_out,
                    'DRN_net_cm_d'        : drn_net,
                    # SWDELTS
                    'SWDELTS_formula'     : swdelts_formula,
                    'SWDELTS_dssat'       : swdelts_dssat,
                    'SWDELTS_formula_mm'  : swdelts_formula_mm,
                    'SWDELTS_dssat_mm'    : swdelts_dssat_mm,
                    # DSSAT SW
                    'SW_start'            : sw_start,
                    'SW_end_DSSAT'        : sw_end,
                    'SW_end_ET_DSSAT'     : sw_end_et,
                    'dSW_vol'             : dsw_vol,
                    'dSW_mm'              : dsw_mm,
                    # ET
                    'ET_DSSAT_mm'         : et_dssat_mm,
                    'ET_nflux_mm'         : et_nflux_mm,
                    'SWDELTX_mm'          : sx_mm,
                    'SWDELTU_mm'          : su_mm,
                    'dVWC_ET_das'         : dvwc_et,
                    # Residuals
                    'resid_VWC_OW_DSSAT'  : resid_vwc_dssat,
                    'resid_VWC_OW_DSSAT_ET': resid_vwc_dssat_et,
                    'resid_SWDELTS'       : resid_swdelts,
                    'resid_ET_nflux_DSSAT': resid_et,
                })

    if not records:
        raise RuntimeError('No audit records assembled — check file paths.')

    df = pd.DataFrame(records)
    df = df.set_index(['hgs_day', 'layer', 'node'])
    return df


def compute_area_weighted_avg(df_per_node: pd.DataFrame) -> pd.DataFrame:
    """Compute area-weighted averages across nodes for each (hgs_day, layer).

    For each scalar column X, the area-weighted value is:
        X_avg = Σ_node (X_node × area_frac_node)

    The 'poly_area_m2' column is replaced with TOTAL_AREA_M2 and
    'area_frac' is set to 1.0 in the aggregated output.

    Returns
    -------
    df_avg : pd.DataFrame  indexed by ['hgs_day', 'layer']
    """
    df_reset = df_per_node.reset_index()

    # Columns that should be averaged with area-weighting
    scalar_cols = [c for c in df_per_node.columns
                   if c not in ('poly_area_m2', 'area_frac', 'dssat_das')]

    records = []
    for (d, L), grp in df_reset.groupby(['hgs_day', 'layer']):
        row: dict = {'hgs_day': d, 'layer': L,
                     'dssat_das': int(d + 1),
                     'poly_area_m2': TOTAL_AREA_M2,
                     'area_frac': 1.0}
        for col in scalar_cols:
            if col in grp.columns and pd.api.types.is_numeric_dtype(grp[col]):
                wt = grp['area_frac'].values
                v  = grp[col].values.astype(float)
                mask = np.isfinite(v)
                if mask.any():
                    row[col] = float(np.sum(v[mask] * wt[mask]) / np.sum(wt[mask]))
                else:
                    row[col] = np.nan
        records.append(row)

    if not records:
        return pd.DataFrame()
    df_avg = pd.DataFrame(records).set_index(['hgs_day', 'layer'])
    return df_avg


# =============================================================================
# SUMMARY PRINT
# =============================================================================

def print_summary_3d(df: pd.DataFrame, df_avg: pd.DataFrame) -> None:
    print('\n' + '=' * 74)
    print('SUMMARY  —  RMS(resid_VWC_OW_DSSAT) per layer  [all nodes + area-avg]')
    print('=' * 74)

    header = f"{'L':>2}  " + ''.join(f'  N{n:>1}:{NODE_AREAS[n]:.2f}m²' for n in NODES) + '  AREA_AVG'
    print(header)
    print('-' * 74)
    for L in range(1, N_LAYERS + 1):
        rms_vals = []
        for n in NODES:
            try:
                sub = df.xs((L, n), level=('layer', 'node'))['resid_VWC_OW_DSSAT']
                rms_vals.append(float(np.sqrt(np.nanmean(sub ** 2))))
            except KeyError:
                rms_vals.append(np.nan)
        try:
            sub_avg = df_avg.xs(L, level='layer')['resid_VWC_OW_DSSAT']
            rms_avg = float(np.sqrt(np.nanmean(sub_avg ** 2)))
        except KeyError:
            rms_avg = np.nan

        node_str = ''.join(
            f'  {v:.4f}     ' if np.isfinite(v) else '   NaN       '
            for v in rms_vals)
        print(f' L{L}  {node_str}  {rms_avg:.4f}')
    print('=' * 74 + '\n')

    # Area-weighted RMS: raw vs ET-added-back (quantifies the ET-lag share of
    # the VWC mismatch; a small drop means the residual is real IC/physics).
    if 'resid_VWC_OW_DSSAT_ET' in df_avg.columns:
        print('AREA-AVG RMS(VWC residual) per layer  —  raw vs ET-added-back')
        print(f"{'L':>2}  {'RMS raw':>10}  {'RMS +ET':>10}")
        print('-' * 30)
        for L in range(1, N_LAYERS + 1):
            try:
                r = df_avg.xs(L, level='layer')['resid_VWC_OW_DSSAT']
                e = df_avg.xs(L, level='layer')['resid_VWC_OW_DSSAT_ET']
                print(f' L{L}  {float(np.sqrt(np.nanmean(r ** 2))):>10.4f}  '
                      f'{float(np.sqrt(np.nanmean(e ** 2))):>10.4f}')
            except KeyError:
                pass
        print('=' * 74 + '\n')


# =============================================================================
# HELPER: per-(day, layer) series across nodes
# =============================================================================

def _layer_series_node(df: pd.DataFrame, L: int, node: int,
                        col: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (days, values) for a given (layer, node, column)."""
    try:
        sub = df.xs((L, node), level=('layer', 'node'))
    except KeyError:
        return np.array([]), np.array([])
    days = np.sort(sub.index.values)
    vals = sub.loc[days, col].values.astype(float)
    return days, vals


def _layer_series_avg(df_avg: pd.DataFrame, L: int,
                       col: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (days, values) from area-averaged table for a given (layer, col)."""
    try:
        sub = df_avg.xs(L, level='layer')
    except KeyError:
        return np.array([]), np.array([])
    days = np.sort(sub.index.values)
    vals = sub.loc[days, col].values.astype(float)
    return days, vals


# =============================================================================
# COLOUR PALETTE  — one colour/marker per node, generated dynamically
# =============================================================================

def _build_node_palette(nodes: list) -> tuple[dict, dict]:
    """Return ({node: hex_color}, {node: marker}) for every node in *nodes*.

    The first 9 nodes use a hand-picked palette so short runs look identical
    to previous figures.  Any additional nodes cycle through tab20 / tab20b.
    """
    _fixed_colors = [
        '#1a6b96', '#2980b9', '#3498db', '#e67e22', '#e74c3c',
        '#c0392b', '#27ae60', '#2ecc71', '#1abc9c',
    ]
    _fixed_markers = ['o', 's', '^', 'D', '*', 'v', 'P', 'X', 'h']
    _extra_cmap    = plt.colormaps.get_cmap('tab20')
    _marker_cycle  = ['o', 's', '^', 'D', 'v', 'P', 'X', 'h', '*', '+']

    colors  = {}
    markers = {}
    for i, n in enumerate(nodes):
        if i < len(_fixed_colors):
            colors[n]  = _fixed_colors[i]
            markers[n] = _fixed_markers[i]
        else:
            j = i - len(_fixed_colors)
            colors[n]  = _extra_cmap(j % _extra_cmap.N)
            markers[n] = _marker_cycle[j % len(_marker_cycle)]
    return colors, markers


_NODE_COLORS, _NODE_MARKERS = _build_node_palette(NODES)


# =============================================================================
# PLOT 1 — nflux vs WB nodal (3-panel: totals / diff / per-node contributions)
# =============================================================================

def plot_nflux_vs_wb_nodal_3d(
        df_et: pd.DataFrame,
) -> None:
    """Two-panel layout: all ET totals on one axis.

    Top panel (single axis, 3 grouped bar positions per day):
      Position 1 (left)   — nflux total |ET| [mm/d]              (royalblue)
      Position 2 (centre) — WB nodal total |ET| [mm/d]            (darkorange)
      Position 3 (right)  — Per-node contribution stacked [mm/d]  (node colours)

    Legend placed between the two panels.

    Bottom panel (full width):
      Difference bars — nflux_mm − WB_nodal_mm
    """
    if df_et is None or df_et.empty:
        print('  [nflux/WB plot] No ET day data — skipping.')
        return

    days     = df_et.index.values.astype(float)
    nflux_mm = -df_et['nflux_mm'].values        # negate → positive extraction
    wb_mm    = -df_et['WB_nodal_mm'].values
    diff_mm  =  df_et['diff_mm'].values

    # ── per-node contribution per day (all N_NFLUX_SHEETS sheets summed per node) ────
    node_contrib: dict[int, np.ndarray] = {n: np.zeros(len(days)) for n in NODES}
    for di, d in enumerate(df_et.index):
        node_totals = load_nflux_per_node_totals(int(d))
        for n in NODES:
            node_contrib[n][di] = -node_totals.get(n, 0.0)   # negate → positive

    # ── export per-node contributions for the figures-only companion script ───
    # (just_figures_for_3_D_flux_loop.py reads this so it can rebuild the
    #  per-node stacked bars without re-parsing the raw nflux files)
    try:
        _contrib_df = pd.DataFrame({'hgs_day': df_et.index.values.astype(int)})
        for n in NODES:
            _contrib_df[str(n)] = node_contrib[n]      # mm/d, positive = extraction
        _contrib_csv = os.path.join(OUT_DIR, 'nflux_node_contrib_3d.csv')
        _contrib_df.to_csv(_contrib_csv, index=False)
        print(f'  Saved  {_contrib_csv}')
    except Exception as _exc:                              # pragma: no cover
        print(f'  [nflux/WB plot] could not write node-contrib CSV: {_exc}')


    # ── figure layout ─────────────────────────────────────────────────────────
    from matplotlib.gridspec import GridSpec
    # Widen figure to hold right-side legend without squashing the panels
    _n_leg_pre  = 2 + len(NODES)   # nflux + WB + per-node entries
    _ncols_pre  = max(1, (_n_leg_pre + 24) // 25)
    _fig_w      = 14 + max(2.0, _ncols_pre * 1.7)
    fig = plt.figure(figsize=(_fig_w, 9))
    gs  = GridSpec(2, 1, figure=fig,
                   height_ratios=[1.3, 0.7],
                   hspace=0.35)
    ax0 = fig.add_subplot(gs[0])   # Total daily ET — 3 grouped bars
    ax1 = fig.add_subplot(gs[1])   # Difference — full-width

    #fig.suptitle(
    #    f'Zone-total ET verification: nflux applied vs WB nodal sink rate\n'
    #    f'({len(NODES)} nodes, total area {TOTAL_AREA_M2:.1f} m\u00b2)',
    #    fontsize=11, y=0.99)

    # ── ax0: three grouped bars per day ───────────────────────────────────────
    bw = 0.30
    ax0.bar(days - bw, nflux_mm, width=bw, alpha=0.85,
            color='royalblue',  label='nflux total [DSSAT ET]')
    ax0.bar(days,       wb_mm,   width=bw, alpha=0.85,
            color='darkorange', label='WB nodal [HGS ET]')
    # stacked per-node contribution (3rd bar group)
    bottom = np.zeros(len(days))
    for n in NODES:
        ax0.bar(days + bw, node_contrib[n], bottom=bottom, width=bw,
                color=_NODE_COLORS[n], alpha=0.85, label=_node_label(n))
        bottom += node_contrib[n]
    ax0.axhline(0, color='k', lw=0.5, ls=':')
    ax0.set_ylabel('Total daily ET  [mm]', fontsize=9)
    ax0.set_title('A', fontsize=8, loc='left')
    ax0.grid(True, alpha=0.25, axis='y')
    ax0.tick_params(labelsize=8)
    ax0.set_xlabel('Simulation time (Days)', fontsize=8)

    # ── right-side legend, dynamically positioned outside the panels ──────────
    h0, l0     = ax0.get_legend_handles_labels()
    _n_ent     = len(l0)
    _leg_fs    = max(5, min(8, 200 // max(_n_ent, 1)))
    _leg_ncols = max(1, (_n_ent + 49) // 50)
    _right_adj = max(0.50, 0.88 - _leg_ncols * 0.07)
    fig.subplots_adjust(right=_right_adj, hspace=0.35)
    fig.legend(h0, l0,
               loc='center left',
               bbox_to_anchor=(_right_adj + 0.01, 0.50),
               ncol=_leg_ncols,
               fontsize=_leg_fs,
               frameon=True, framealpha=0.92,
               title=f'nflux / WB totals  |  per-node stacked ({len(NODES)} nodes)',
               title_fontsize=max(6, _leg_fs))

    # ── ax1: difference bars (full width, bottom panel) ──────────────────────
    colors = ['steelblue' if v >= 0 else 'tomato' for v in diff_mm]
    ax1.bar(days, diff_mm, color=colors, alpha=0.85, width=0.7)
    ax1.axhline(0, color='k', lw=0.7, ls=':')
    ax1.set_ylabel('Difference [mm]', fontsize=9)
    ax1.set_xlabel('Simulation time (Days)', fontsize=9)
    ax1.set_title('B', fontsize=8, loc='left')
    ax1.grid(True, alpha=0.25, axis='y')
    ax1.tick_params(labelsize=8)
    rms = float(np.sqrt(np.nanmean(diff_mm ** 2)))
    ax1.text(0.98, 0.92, f'RMS = {rms:.4f} mm',
             transform=ax1.transAxes, fontsize=9, ha='right', va='top',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    out = os.path.join(OUT_DIR, 'fig_nflux_vs_wb_nodal.png')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved  {out}')


# =============================================================================
# PLOT 2 — VWC residuals (resid_VWC_OW_DSSAT per layer, all nodes)
# =============================================================================

def plot_residuals_3d(df: pd.DataFrame, df_avg: pd.DataFrame) -> None:
    """VWC residual panel only: VWC_hgs_avg − SW_end_DSSAT per layer × node.

    Layout: one panel per DSSAT layer (N_LAYERS panels, arranged in a 3-column
    grid).  Each panel: one coloured line per node + thick black area-weighted
    average.
    """
    nrows, ncols = 3, 3
    fig, axs = plt.subplots(nrows, ncols,
                             figsize=(5 * ncols, 4.0 * nrows),
                             sharex=True, sharey=True)
    #fig.suptitle(
    #    'VWC residual per layer: VWC_hgs_avg (nodal FMB) − SW_end_DSSAT\n'
    #    '(≈ 0 = perfect coupling; each colour = one DSSAT node)',
    #    fontsize=11, y=1.02)

    axs_flat = axs.flatten()
    for li, L in enumerate(range(1, N_LAYERS + 1)):
        ax = axs_flat[li]
        # per-node lines
        for n in NODES:
            d_arr, v_arr = _layer_series_node(df, L, n, 'resid_VWC_OW_DSSAT')
            if len(d_arr):
                ax.plot(d_arr, v_arr,
                        color=_NODE_COLORS[n], lw=1.0, alpha=0.75,
                        marker=_NODE_MARKERS[n], ms=3,
                        label=_node_label(n) if li == 0 else '_nolegend_')
        # area-weighted average
        d_avg, v_avg = _layer_series_avg(df_avg, L, 'resid_VWC_OW_DSSAT')
        if len(d_avg):
            ax.plot(d_avg, v_avg, color='black', lw=2.0, ls='-',
                    label='area-avg' if li == 0 else '_nolegend_')
        ax.axhline(0, color='k', lw=0.5, ls=':')
        ax.set_title(_layer_label(L), fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=8)

    # axis labels
    for row in range(nrows):
        axs[row, 0].set_ylabel('VWC_hgs − SW_end\n[-]', fontsize=8)
    for col in range(ncols):
        axs[nrows - 1, col].set_xlabel('Simulation time (Days)', fontsize=8)

    # right-side legend outside the 3×3 grid
    h_leg, l_leg = axs_flat[0].get_legend_handles_labels()
    _n_ent     = len(h_leg)
    _leg_fs    = max(5, min(8, 200 // max(_n_ent, 1)))
    _leg_ncols = max(1, (_n_ent + 75) // 76)
    _right_adj = max(0.55, 0.88 - _leg_ncols * 0.07)
    fig.subplots_adjust(right=_right_adj, hspace=0.35)
    fig.legend(h_leg, l_leg,
               loc='center left',
               bbox_to_anchor=(_right_adj + 0.01, 0.50),
               ncol=_leg_ncols,
               fontsize=_leg_fs,
               frameon=True, framealpha=0.92,
               title=f'Nodes ({len(NODES)})  +  area-avg',
               title_fontsize=max(6, _leg_fs))

    out = os.path.join(OUT_DIR, 'fig_residuals.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved  {out}')


# =============================================================================
# PLOT 3 — VWC comparison: DSSAT realisations + HGS bracket
# =============================================================================

def plot_vwc_comparison_3d(df: pd.DataFrame, df_avg: pd.DataFrame) -> None:
    """VWC/SW panel per DSSAT layer showing all DSSAT realisations + HGS bracket.

    Layout: one panel per DSSAT layer (N_LAYERS panels, arranged in a 3-column
    grid, row-major order).

    Left y-axis (each panel):
      - Thin solid lines  : DSSAT SW_end per node  (node colours from palette)
      - Shaded fill       : spatial bracket = min / max of VWC_hgs_avg
      - Thick black line  : area-weighted HGS average VWC

    Right y-axis (each panel, rightmost column only shows ticks/label):
      - Dashed, semi-transparent lines: VWC residual = VWC_hgs_avg − SW_end_DSSAT
        (same node colours as the solid lines above)

    Legend placed below the panel grid, outside the axes.
    """
    # ── pre-compute global limits ───────────────────────────────────────────────
    # Left y-axis: zero-aligned with right axis.  If residuals have negative
    # values, the left axis extends below 0 so nothing is clipped.
    # Formula: vwc_lo = vwc_hi * r_lo / r_hi  (preserves zero fraction equality)
    resid_data: dict = {}   # {(L, n): (d_arr, resid_arr)}
    all_resid_vals:    list[float] = []
    all_vwc_left_vals: list[float] = []

    for _L in range(1, N_LAYERS + 1):
        for _n in NODES:
            _d_r, _v_r = _layer_series_node(df, _L, _n, 'resid_VWC_OW_DSSAT')
            if len(_d_r):
                resid_data[(_L, _n)] = (_d_r, _v_r)
                all_resid_vals.extend(_v_r[np.isfinite(_v_r)].tolist())
            for _col in ('VWC_hgs_avg', 'VWC_hgs_top', 'VWC_hgs_bot', 'SW_end_DSSAT'):
                _, _vc = _layer_series_node(df, _L, _n, _col)
                all_vwc_left_vals.extend(_vc[np.isfinite(_vc)].tolist())

    vwc_global_max = (max(all_vwc_left_vals) * 1.08) if all_vwc_left_vals else 0.5
    if all_resid_vals:
        _r_lo = min(all_resid_vals)
        _r_hi = max(all_resid_vals)
        _r_pad = (_r_hi - _r_lo) * 0.12 if _r_hi > _r_lo else 0.005
        r_lo = _r_lo - _r_pad
        r_hi = _r_hi + _r_pad
    else:
        r_lo, r_hi = -0.01, 0.01
    vwc_lo_aligned = (vwc_global_max * r_lo / r_hi) if r_hi > 0 else 0.0
    vwc_ylim:   tuple[float, float] = (vwc_lo_aligned, vwc_global_max)
    resid_ylim: tuple[float, float] = (r_lo, r_hi)

    # ── bracket data (area-weighted mean of top/bot VWC per layer) ──────────────
    bracket_data: dict = {}   # {L: (d_arr, vwc_top_avg, vwc_bot_avg)}
    for _L in range(1, N_LAYERS + 1):
        _dt, _vt = _layer_series_avg(df_avg, _L, 'VWC_hgs_top')
        _db, _vb = _layer_series_avg(df_avg, _L, 'VWC_hgs_bot')
        if len(_dt) and len(_db):
            bracket_data[_L] = (_dt, _vt, _vb)

    nrows, ncols = 3, 3
    fig, axs = plt.subplots(nrows, ncols,
                             figsize=(5.5 * ncols, 4.5 * nrows),
                             sharex=True, sharey=True)
    axs[0, 0].set_ylim(*vwc_ylim)   # propagates to all panels via sharey
    #fig.suptitle(
    #    'VWC/SW comparison: HGS nodal FMB bracket vs DSSAT SW realisations\n'
    #    '(solid = VWC / SW_end, left axis;  dashed semi-transparent = residual, right axis)',
    #    fontsize=11, y=1.01)

    legend_handles: list = []
    legend_labels:  list = []

    for li, L in enumerate(range(1, N_LAYERS + 1)):
        row, col = divmod(li, ncols)
        ax  = axs[row, col]
        ax2 = ax.twinx()
        ax2.set_ylim(*resid_ylim)
        # Show the 2nd (residual) y-axis on every panel; only label it on the
        # rightmost column to avoid clutter.
        ax2.tick_params(labelsize=6, colors='dimgray')
        ax2.spines['right'].set_edgecolor('dimgray')
        if col == ncols - 1:
            ax2.set_ylabel('VWC residual [-]', fontsize=7, color='dimgray')

        # ── collect per-node HGS VWC and DSSAT SW_end ─────────────────────────
        hgs_vwc_matrix: list[np.ndarray] = []
        dssat_sw_matrix: list[tuple] = []
        days_ref = None

        for n in NODES:
            d_arr, vwc_arr = _layer_series_node(df, L, n, 'VWC_hgs_avg')
            _, sw_arr      = _layer_series_node(df, L, n, 'SW_end_DSSAT')
            if len(d_arr) == 0:
                continue
            if days_ref is None:
                days_ref = d_arr
            hgs_vwc_matrix.append(vwc_arr)
            dssat_sw_matrix.append((n, sw_arr))

        if days_ref is None or not hgs_vwc_matrix:
            ax.set_title(_layer_label(L), fontsize=9)
            ax.tick_params(labelsize=8)
            continue

        hgs_stack = np.vstack(hgs_vwc_matrix)
        hgs_min   = np.nanmin(hgs_stack, axis=0)
        hgs_max   = np.nanmax(hgs_stack, axis=0)

        # ── HGS spatial bracket (node min/max VWC_hgs_avg) ─────────────────────
        p_spatial = ax.fill_between(days_ref, hgs_min, hgs_max,
                                     alpha=0.12, color='steelblue')
        if li == 0:
            legend_handles.append(p_spatial)
            legend_labels.append('HGS node bracket (min/max VWC_hgs_avg)')

        # ── HGS top/bot bracket (area-wtd mean of bounding sheet VWC) ──────────
        if L in bracket_data:
            _dt, _vt, _vb = bracket_data[L]
            p_tb = ax.fill_between(_dt, _vb, _vt,
                                    alpha=0.30, color='tomato', label='_')
            if li == 0:
                legend_handles.append(p_tb)
                legend_labels.append('HGS top/bot bracket (mean of bounding sheets)')

        # ── DSSAT SW_end realisations (solid lines) ────────────────────────────
        for n, sw_arr in dssat_sw_matrix:
            line, = ax.plot(days_ref, sw_arr,
                            color=_NODE_COLORS[n], lw=1.1, alpha=0.80,
                            marker=_NODE_MARKERS[n], ms=3)
            if li == 0:
                legend_handles.append(line)
                legend_labels.append(_node_label(n))

        # ── HGS area-weighted average ──────────────────────────────────────────
        d_avg, v_avg = _layer_series_avg(df_avg, L, 'VWC_hgs_avg')
        if len(d_avg):
            line_avg, = ax.plot(d_avg, v_avg, color='black', lw=2.2, ls='-')
            if li == 0:
                legend_handles.append(line_avg)
                legend_labels.append('HGS area-weighted avg')

        # ── DSSAT SW_end area-weighted, ET added back ──────────────────────────
        d_e, v_e = _layer_series_avg(df_avg, L, 'SW_end_ET_DSSAT')
        if len(d_e):
            line_et, = ax.plot(d_e, v_e, color='purple', lw=1.8, ls='--')
            if li == 0:
                legend_handles.append(line_et)
                legend_labels.append('DSSAT SW_end area-avg (+ET added back)')
        d_re, v_re = _layer_series_avg(df_avg, L, 'resid_VWC_OW_DSSAT_ET')
        if len(d_re):
            ax2.plot(d_re, v_re, color='purple', lw=1.3, ls='-', alpha=0.7)

        # ── VWC residuals on right axis (dashed, semi-transparent) ─────────────
        for n in NODES:
            if (L, n) in resid_data:
                _d_r, _v_r = resid_data[(L, n)]
                ax2.plot(_d_r, _v_r,
                         color=_NODE_COLORS[n], lw=0.9, alpha=0.35, ls='--')

        ax.set_title(_layer_label(L), fontsize=9, fontweight='bold')
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.25)

    # axis labels
    for r in range(nrows):
        axs[r, 0].set_ylabel('VWC / SW  [-]', fontsize=9)
    for c in range(ncols):
        axs[nrows - 1, c].set_xlabel('Simulation time (Days)', fontsize=9)

    # ── legend style indicators ────────────────────────────────────────────────
    import matplotlib.lines as mlines
    legend_handles.append(mlines.Line2D([0], [0], color='gray', lw=1.5, ls='-'))
    legend_labels.append('Solid — VWC / SW_end (left axis)')
    legend_handles.append(mlines.Line2D([0], [0], color='gray', lw=1.0,
                                         ls='--', alpha=0.40))
    legend_labels.append('Dashed — VWC residual (right axis, α=0.35, zero-aligned with extended left)')

    # ── legend below the 3×3 panel ─────────────────────────────────────────────
    _n_ent     = len(legend_handles)
    _leg_fs    = max(5, min(9, 200 // max(_n_ent, 1)))
    _leg_ncols = max(1, (_n_ent + 75) // 76)
    _right_adj = max(0.60, 0.88 - _leg_ncols * 0.21)
    fig.subplots_adjust(right=_right_adj, hspace=0.35)
    fig.legend(legend_handles, legend_labels,
               loc='center left',
               bbox_to_anchor=(_right_adj + 0.06, 0.50),
               ncol=_leg_ncols,
               fontsize=_leg_fs,
               frameon=True, framealpha=0.92,
               title=f'DSSAT nodes ({len(NODES)})  |  HGS bracket  |  area-avg  |  residual (dashed)',
               title_fontsize=max(6, _leg_fs))

    out = os.path.join(OUT_DIR, 'fig_VWC_comparison.png')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved  {out}')


def plot_vwc_comparison_free_3d(df: pd.DataFrame, df_avg: pd.DataFrame) -> None:
    """Free-axis variant: both left and right axes scaled to their own data range.

    No zero-alignment between left (VWC/SW) and right (residual) axes.
    Saved as fig_VWC_comparison_free.png.
    """
    # ── independent limits ───────────────────────────────────────────────────
    resid_data_f: dict = {}
    all_resid_f:  list[float] = []
    all_vwc_f:    list[float] = []

    for _L in range(1, N_LAYERS + 1):
        for _n in NODES:
            _d_r, _v_r = _layer_series_node(df, _L, _n, 'resid_VWC_OW_DSSAT')
            if len(_d_r):
                resid_data_f[(_L, _n)] = (_d_r, _v_r)
                all_resid_f.extend(_v_r[np.isfinite(_v_r)].tolist())
            for _col in ('VWC_hgs_avg', 'VWC_hgs_top', 'VWC_hgs_bot', 'SW_end_DSSAT'):
                _, _vc = _layer_series_node(df, _L, _n, _col)
                all_vwc_f.extend(_vc[np.isfinite(_vc)].tolist())

    vwc_lo_f = max(0.0, min(all_vwc_f) * 0.92) if all_vwc_f else 0.0
    vwc_hi_f = (max(all_vwc_f) * 1.08)          if all_vwc_f else 0.5
    if all_resid_f:
        _rlo, _rhi = min(all_resid_f), max(all_resid_f)
        _rpad = (_rhi - _rlo) * 0.12 if _rhi > _rlo else 0.005
        resid_lo_f, resid_hi_f = _rlo - _rpad, _rhi + _rpad
    else:
        resid_lo_f, resid_hi_f = -0.01, 0.01

    # ── bracket data ───────────────────────────────────────────────────
    bracket_data_f: dict = {}
    for _L in range(1, N_LAYERS + 1):
        _dt, _vt = _layer_series_avg(df_avg, _L, 'VWC_hgs_top')
        _db, _vb = _layer_series_avg(df_avg, _L, 'VWC_hgs_bot')
        if len(_dt) and len(_db):
            bracket_data_f[_L] = (_dt, _vt, _vb)

    nrows, ncols = 3, 3
    fig, axs = plt.subplots(nrows, ncols,
                             figsize=(5.5 * ncols, 4.5 * nrows),
                             sharex=True, sharey=True)
    axs[0, 0].set_ylim(vwc_lo_f, vwc_hi_f)
    #fig.suptitle(
    #    'VWC/SW comparison — free axes (no zero-alignment)\n'
    #    '(solid = VWC / SW_end, left axis;  dashed = residual, independent right axis)',
    #    fontsize=11, y=1.01)

    legend_handles: list = []
    legend_labels:  list = []

    for li, L in enumerate(range(1, N_LAYERS + 1)):
        row, col = divmod(li, ncols)
        ax  = axs[row, col]
        ax2 = ax.twinx()
        ax2.set_ylim(resid_lo_f, resid_hi_f)
        ax2.axhline(0, color='dimgray', lw=0.6, ls=':', alpha=0.6)
        # Show the 2nd (residual) y-axis on every panel; only label it on the
        # rightmost column to avoid clutter.
        ax2.tick_params(labelsize=6, colors='dimgray')
        ax2.spines['right'].set_edgecolor('dimgray')
        if col == ncols - 1:
            ax2.set_ylabel('VWC residual [-]', fontsize=7, color='dimgray')

        hgs_vwc_matrix: list[np.ndarray] = []
        dssat_sw_matrix: list[tuple] = []
        days_ref = None
        for n in NODES:
            d_arr, vwc_arr = _layer_series_node(df, L, n, 'VWC_hgs_avg')
            _, sw_arr      = _layer_series_node(df, L, n, 'SW_end_DSSAT')
            if len(d_arr) == 0:
                continue
            if days_ref is None:
                days_ref = d_arr
            hgs_vwc_matrix.append(vwc_arr)
            dssat_sw_matrix.append((n, sw_arr))

        if days_ref is None or not hgs_vwc_matrix:
            ax.set_title(_layer_label(L), fontsize=9)
            ax.tick_params(labelsize=8)
            continue

        hgs_stack = np.vstack(hgs_vwc_matrix)
        p_spatial = ax.fill_between(days_ref,
                                     np.nanmin(hgs_stack, axis=0),
                                     np.nanmax(hgs_stack, axis=0),
                                     alpha=0.12, color='steelblue')
        if li == 0:
            legend_handles.append(p_spatial)
            legend_labels.append('HGS node bracket (min/max VWC_hgs_avg)')

        if L in bracket_data_f:
            _dt, _vt, _vb = bracket_data_f[L]
            p_tb = ax.fill_between(_dt, _vb, _vt, alpha=0.30, color='tomato')
            if li == 0:
                legend_handles.append(p_tb)
                legend_labels.append('HGS top/bot bracket')

        for n, sw_arr in dssat_sw_matrix:
            line, = ax.plot(days_ref, sw_arr,
                            color=_NODE_COLORS[n], lw=1.1, alpha=0.80,
                            marker=_NODE_MARKERS[n], ms=3)
            if li == 0:
                legend_handles.append(line)
                legend_labels.append(_node_label(n))

        d_avg, v_avg = _layer_series_avg(df_avg, L, 'VWC_hgs_avg')
        if len(d_avg):
            line_avg, = ax.plot(d_avg, v_avg, color='black', lw=2.2, ls='-')
            if li == 0:
                legend_handles.append(line_avg)
                legend_labels.append('HGS area-weighted avg')

        for n in NODES:
            if (L, n) in resid_data_f:
                _d_r, _v_r = resid_data_f[(L, n)]
                ax2.plot(_d_r, _v_r,
                         color=_NODE_COLORS[n], lw=0.9, alpha=0.35, ls='--')

        ax.set_title(_layer_label(L), fontsize=9, fontweight='bold')
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.25)

    for r in range(nrows):
        axs[r, 0].set_ylabel('VWC / SW  [-]', fontsize=9)
    for c in range(ncols):
        axs[nrows - 1, c].set_xlabel('Simulation time (Days)', fontsize=9)

    import matplotlib.lines as mlines
    legend_handles.append(mlines.Line2D([0], [0], color='gray', lw=1.5, ls='-'))
    legend_labels.append('Solid — VWC / SW_end (left axis)')
    legend_handles.append(mlines.Line2D([0], [0], color='gray', lw=1.0, ls='--', alpha=0.40))
    legend_labels.append('Dashed — VWC residual (right axis, free scale)')

    _n_ent     = len(legend_handles)
    _leg_fs    = max(5, min(9, 200 // max(_n_ent, 1)))
    _leg_ncols = max(1, (_n_ent + 75) // 76)
    _right_adj = max(0.65, 0.88 - _leg_ncols * 0.14)
    fig.subplots_adjust(right=_right_adj, hspace=0.35)
    fig.legend(legend_handles, legend_labels,
               loc='center left',
               bbox_to_anchor=(_right_adj + 0.06, 0.50),
               ncol=_leg_ncols,
               fontsize=_leg_fs,
               frameon=True, framealpha=0.92,
               title=f'DSSAT nodes ({len(NODES)})  |  HGS bracket  |  area-avg  |  residual (dashed, free)',
               title_fontsize=max(6, _leg_fs))

    out = os.path.join(OUT_DIR, 'fig_VWC_comparison_free.png')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved  {out}')


# =============================================================================
# PLOT 4 — Day-by-day VWC difference per node (fig_diff_columns.png)
# =============================================================================

def plot_diff_columns_3d(df: pd.DataFrame) -> None:
    """Per-node VWC difference: one figure per node, saved as fig_diff_columns_N{n}.png.

    Each figure has 3 rows (DSSAT layers 1–3), 1 column:
      Left y-axis  : Absolute VWC context lines  (VWC_hgs_avg steelblue,
                     SW_end_DSSAT tomato)  [cm³/cm³]
      Right y-axis : VWC difference bars  (VWC_hgs_avg − SW_end_DSSAT)  [cm³/cm³]
                     blue = HGS wetter, red = HGS drier

    Zero on left and right axes coincides at the same graphical height (zero-aligned)
    so diff bars and absolute VWC levels can be compared directly.

    All figures share identical axis limits so nodes are visually comparable.
    """
    PLOT_LAYERS = [1, 2, 3]

    # ── Pass 1: collect global y-ranges across all nodes × all layers ─────────
    all_diff_vals:    list[float] = []
    all_vwc_abs_vals: list[float] = []
    data_cache: dict = {}   # {(L, n): (d_arr, diff, vwc_arr, sw_end)}

    for L in PLOT_LAYERS:
        for n in NODES:
            d_arr, diff = _layer_series_node(df, L, n, 'resid_VWC_OW_DSSAT')
            _, vwc_arr  = _layer_series_node(df, L, n, 'VWC_hgs_avg')
            _, sw_end   = _layer_series_node(df, L, n, 'SW_end_DSSAT')
            if len(d_arr) == 0:
                data_cache[(L, n)] = None
                continue
            data_cache[(L, n)] = (d_arr, diff, vwc_arr, sw_end)
            all_diff_vals.extend(diff[np.isfinite(diff)].tolist())
            all_vwc_abs_vals.extend(vwc_arr[np.isfinite(vwc_arr)].tolist())
            all_vwc_abs_vals.extend(sw_end[np.isfinite(sw_end)].tolist())

    if not all_diff_vals:
        print('  [diff_columns] No data — skipping.')
        return

    def _padded(lo: float, hi: float, frac: float = 0.10) -> tuple[float, float]:
        pad = (hi - lo) * frac if hi > lo else 0.05
        return lo - pad, hi + pad

    y_left_lo, y_left_hi = _padded(min(all_diff_vals), max(all_diff_vals))
    y_vwc_hi = max(all_vwc_abs_vals) * 1.08 if all_vwc_abs_vals else 0.5

    # Zero-alignment formula: y_left_lo * y_vwc_hi / y_left_hi
    # Ensures (0 − y_left_lo)/(y_left_hi − y_left_lo)
    #       = (0 − y_vwc_lo )/(y_vwc_hi  − y_vwc_lo )
    if y_left_hi > 0:
        y_vwc_lo = y_left_lo * y_vwc_hi / y_left_hi
    else:
        y_vwc_lo = 0.0

    # ── Pass 2: one figure per node ───────────────────────────────────────────
    for n in NODES:
        fig, axs = plt.subplots(len(PLOT_LAYERS), 1,
                                 figsize=(12, 4.0 * len(PLOT_LAYERS)),
                                 sharex=True)
        #fig.suptitle(
        #    f'VWC difference: VWC_hgs_avg − SW_end_DSSAT  |  {_node_label(n)}\n'
        #    f'Left: Abs. VWC [cm³/cm³]   Right (zero-aligned): VWC diff [cm³/cm³]',
        #    fontsize=11)

        legend_handles: list = []
        legend_labels:  list = []
        first_row = True

        for ri, L in enumerate(PLOT_LAYERS):
            ax    = axs[ri]
            cache = data_cache.get((L, n))

            # left axis — absolute VWC
            ax.set_ylim(y_vwc_lo, y_vwc_hi)
            ax.set_ylabel(f'{_layer_label(L)}\nAbs. VWC [-]', fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.25, axis='y')
            ax.axhline(0, color='k', lw=0.8, ls=':')

            # right axis — VWC diff, zero-aligned with left
            ax2 = ax.twinx()
            ax2.set_ylim(y_left_lo, y_left_hi)
            ax2.set_ylabel('VWC diff [-]', fontsize=8, color='dimgray')
            ax2.tick_params(labelsize=7, colors='dimgray')
            ax2.spines['right'].set_edgecolor('dimgray')

            if cache is None:
                ax.set_title(f'{_layer_label(L)} — no data', fontsize=8)
                continue

            d_arr, diff, vwc_arr, sw_end = cache

            # absolute VWC context lines (left axis)
            l_vwc, = ax.plot(d_arr, vwc_arr, color='steelblue', lw=1.4,
                              ls='-', alpha=0.85)
            l_sw,  = ax.plot(d_arr, sw_end,  color='tomato',    lw=1.4,
                              ls='-', alpha=0.85)

            # diff bars (right axis, zero-aligned)
            bar_colors = ['steelblue' if v >= 0 else 'tomato' for v in diff]
            ax2.bar(d_arr, diff, color=bar_colors, alpha=0.65, width=0.8)

            mean_d = np.nanmean(diff)
            rms_d  = float(np.sqrt(np.nanmean(diff[np.isfinite(diff)] ** 2)))
            ax.set_title(
                f'{_layer_label(L)}   mean={mean_d:.4f} [-]   '
                f'RMS={rms_d:.4f} [-]',
                fontsize=8, loc='left')

            # legend from first row only
            if first_row:
                import matplotlib.patches as mpatches
                legend_handles += [
                    l_vwc, l_sw,
                    mpatches.Patch(color='steelblue', alpha=0.65),
                    mpatches.Patch(color='tomato',    alpha=0.65),
                ]
                legend_labels += [
                    'VWC_hgs_avg (left axis)',
                    'SW_end_DSSAT (left axis)',
                    'VWC diff > 0 — HGS wetter (right axis)',
                    'VWC diff < 0 — HGS drier  (right axis)',
                ]
                first_row = False

        axs[-1].set_xlabel('Simulation time (Days)', fontsize=9)

        fig.subplots_adjust(bottom=0.12)
        fig.legend(legend_handles, legend_labels,
                   loc='lower center',
                   bbox_to_anchor=(0.5, 0.0),
                   ncol=4, fontsize=8,
                   frameon=True, framealpha=0.9,
                   title='Lines = abs. VWC (left axis)   Bars = VWC diff (right axis, zero-aligned)',
                   title_fontsize=7)

        sub_dir = os.path.join(OUT_DIR, 'diff_3_layers')
        os.makedirs(sub_dir, exist_ok=True)
        out = os.path.join(sub_dir, f'fig_diff_columns_N{n}.png')
        fig.savefig(out, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f'  Saved  {out}')


# =============================================================================
# PLOT 4b — Day-by-day VWC difference per node, ALL layers
# =============================================================================

def plot_diff_columns_all_layers_3d(df: pd.DataFrame) -> None:
    """Per-node VWC difference for all N_LAYERS layers.

    Identical to plot_diff_columns_3d but covers every DSSAT layer (all
    DS_LAYERS, not just layers 1–3).  Saved as
    fig_diff_columns_N{n}_all_layers.png.
    """
    PLOT_LAYERS = list(DS_LAYERS)   # all N_LAYERS layers

    # ── Pass 1: collect global y-ranges across all nodes × all layers ─────────
    all_diff_vals:    list[float] = []
    all_vwc_abs_vals: list[float] = []
    data_cache: dict = {}   # {(L, n): (d_arr, diff, vwc_arr, sw_end)}

    for L in PLOT_LAYERS:
        for n in NODES:
            d_arr, diff = _layer_series_node(df, L, n, 'resid_VWC_OW_DSSAT')
            _, vwc_arr  = _layer_series_node(df, L, n, 'VWC_hgs_avg')
            _, sw_end   = _layer_series_node(df, L, n, 'SW_end_DSSAT')
            if len(d_arr) == 0:
                data_cache[(L, n)] = None
                continue
            data_cache[(L, n)] = (d_arr, diff, vwc_arr, sw_end)
            all_diff_vals.extend(diff[np.isfinite(diff)].tolist())
            all_vwc_abs_vals.extend(vwc_arr[np.isfinite(vwc_arr)].tolist())
            all_vwc_abs_vals.extend(sw_end[np.isfinite(sw_end)].tolist())

    if not all_diff_vals:
        print('  [diff_columns_all_layers] No data — skipping.')
        return

    def _padded(lo: float, hi: float, frac: float = 0.10) -> tuple[float, float]:
        pad = (hi - lo) * frac if hi > lo else 0.05
        return lo - pad, hi + pad

    y_left_lo, y_left_hi = _padded(min(all_diff_vals), max(all_diff_vals))
    y_vwc_hi = max(all_vwc_abs_vals) * 1.08 if all_vwc_abs_vals else 0.5

    if y_left_hi > 0:
        y_vwc_lo = y_left_lo * y_vwc_hi / y_left_hi
    else:
        y_vwc_lo = 0.0

    # ── Pass 2: one figure per node ───────────────────────────────────────────
    for n in NODES:
        fig, axs = plt.subplots(len(PLOT_LAYERS), 1,
                                 figsize=(12, 3.5 * len(PLOT_LAYERS)),
                                 sharex=True)
        #fig.suptitle(
        #    f'VWC difference — all {len(PLOT_LAYERS)} layers: '
        #    f'VWC_hgs_avg − SW_end_DSSAT  |  {_node_label(n)}\n'
        #    f'Left: Abs. VWC [cm³/cm³]   Right (zero-aligned): VWC diff [cm³/cm³]',
        #    fontsize=11)

        legend_handles: list = []
        legend_labels:  list = []
        first_row = True

        for ri, L in enumerate(PLOT_LAYERS):
            ax    = axs[ri]
            cache = data_cache.get((L, n))

            ax.set_ylim(y_vwc_lo, y_vwc_hi)
            ax.set_ylabel(f'{_layer_label(L)}\nAbs. VWC [-]', fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.25, axis='y')
            ax.axhline(0, color='k', lw=0.8, ls=':')

            ax2 = ax.twinx()
            ax2.set_ylim(y_left_lo, y_left_hi)
            ax2.set_ylabel('VWC diff [-]', fontsize=7, color='dimgray')
            ax2.tick_params(labelsize=6, colors='dimgray')
            ax2.spines['right'].set_edgecolor('dimgray')

            if cache is None:
                ax.set_title(f'{_layer_label(L)} — no data', fontsize=7)
                continue

            d_arr, diff, vwc_arr, sw_end = cache

            l_vwc, = ax.plot(d_arr, vwc_arr, color='steelblue', lw=1.4,
                              ls='-', alpha=0.85)
            l_sw,  = ax.plot(d_arr, sw_end,  color='tomato',    lw=1.4,
                              ls='-', alpha=0.85)

            bar_colors = ['steelblue' if v >= 0 else 'tomato' for v in diff]
            ax2.bar(d_arr, diff, color=bar_colors, alpha=0.65, width=0.8)

            mean_d = np.nanmean(diff)
            rms_d  = float(np.sqrt(np.nanmean(diff[np.isfinite(diff)] ** 2)))
            ax.set_title(
                f'{_layer_label(L)}   mean={mean_d:.4f} [-]   '
                f'RMS={rms_d:.4f} [-]',
                fontsize=7, loc='left')

            if first_row:
                import matplotlib.patches as mpatches
                legend_handles += [
                    l_vwc, l_sw,
                    mpatches.Patch(color='steelblue', alpha=0.65),
                    mpatches.Patch(color='tomato',    alpha=0.65),
                ]
                legend_labels += [
                    'VWC_hgs_avg (left axis)',
                    'SW_end_DSSAT (left axis)',
                    'VWC diff > 0 — HGS wetter (right axis)',
                    'VWC diff < 0 — HGS drier  (right axis)',
                ]
                first_row = False

        axs[-1].set_xlabel('Simulation time (Days)', fontsize=9)

        fig.subplots_adjust(bottom=0.06)
        fig.legend(legend_handles, legend_labels,
                   loc='lower center',
                   bbox_to_anchor=(0.5, 0.0),
                   ncol=4, fontsize=8,
                   frameon=True, framealpha=0.9,
                   title='Lines = abs. VWC (left axis)   Bars = VWC diff (right axis, zero-aligned)',
                   title_fontsize=7)

        sub_dir = os.path.join(OUT_DIR, 'diff_all_layers')
        os.makedirs(sub_dir, exist_ok=True)
        out = os.path.join(sub_dir, f'fig_diff_columns_N{n}_all_layers.png')
        fig.savefig(out, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f'  Saved  {out}')


# =============================================================================
# PLOT 5 — STEP-BY-STEP FLUX TRANSFORMATION AUDIT (per node)
# =============================================================================

def _audit_series(df: pd.DataFrame, node: int, L: int,
                  col: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (days, values) for a (node, layer, column) slice of the audit CSV.

    Works on the *flat* (un-indexed) flux_loop_audit_3d.csv DataFrame whose
    columns include 'hgs_day', 'layer', 'node'.  No raw model files are touched.
    """
    if col not in df.columns:
        return np.array([]), np.array([])
    sub = df[(df['node'] == node) & (df['layer'] == L)].sort_values('hgs_day')
    return (sub['hgs_day'].to_numpy(dtype=float),
            sub[col].to_numpy(dtype=float))


def _flux_audit_layer_dir(L: int) -> str:
    """Return (creating on demand) the per-layer folder OUT_DIR/flux_audit_{L}/."""
    d = os.path.join(OUT_DIR, f'flux_audit_{L}')
    os.makedirs(d, exist_ok=True)
    return d


def plot_flux_chain_per_node(audit_csv: str | None = None,
                             node_filter:  list | None = None,
                             layer_filter: list | None = None) -> None:
    """Step-by-step flux-transformation audit — one figure per (node, layer).

    Tracks the *daily dynamics* of the coupling-interface conversion chain over
    time (HGS day / DSSAT DAS).  Each figure covers a SINGLE DSSAT soil layer of
    a single node and is written into a layer-specific folder
    ``OUT_DIR/flux_audit_{L}/`` so the nine layers never share a figure:

        Stage 1  HGS daily ΔVWC          'dVWC_hgs_daily'  [cm³/cm³]
                 = VWC(end of day) − VWC(start of day)  (element-average nodal
                 VWC; replaces the former absolute-state plot)
        Stage 2  Calculated DRN net      'DRN_net_cm_d'    [cm/d]
                 (= DRN_in − DRN_out = DRN_HGS(L) − DRN_HGS(L+1))
        Stage 3  Resulting DSSAT SWDELS  'SWDELTS_dssat'   [cm³/cm³/d]
                 with 'SWDELTS_formula' (DRN-derived expectation) overlaid dashed
        Stage 4  HGS daily ΔVWC  vs  DSSAT SWDELS  on a SHARED [cm³/cm³] axis
                 — both quantities are a per-day change in volumetric water
                 content, so with no unit scaling the two lines coincide iff the
                 HGS subsurface storage change is transferred 1:1 into DSSAT.
                 Grey bars (twin axis) show the raw HGS−DSSAT difference and an
                 RMS box quantifies any residual (e.g. the ET term removed by
                 FIX-11, or a scaling mismatch).

    Unit transparency
    -----------------
        Stage 1  ΔVWC          [cm³/cm³]    (dimensionless volume fraction)
        Stage 2  DRN net       [cm/d]       (= ΔVWC × layer_thickness_cm)
        Stage 3  SWDELS        [cm³/cm³/d]  (= DRN_net / layer_thickness_cm)
        Stage 4  ΔVWC, SWDELS  [cm³/cm³]    (compared directly, NO scaling)
    No multiplicative factors are applied between Stage 1 and Stage 4, so any
    offset between the two Stage-4 lines is a genuine physical/coupling residual,
    not a units artefact.

    All tracking variables are parsed *directly* from the pre-compiled
    ``flux_loop_audit_3d.csv`` (no raw HGS/DSSAT files re-read).  If the CSV
    predates the daily-delta columns, the delta is reconstructed from
    ``VWC_hgs_avg`` − ``VWC_hgs_avg_start`` when both are present; otherwise the
    routine asks for a regeneration via ``main()`` and returns.

    Parameters
    ----------
    audit_csv    : str or None
        Path to the pre-compiled per-node audit CSV.  Defaults to
        ``OUT_DIR/flux_loop_audit_3d.csv``.
    node_filter  : list or None
        Optional subset of node ids to plot (default: all nodes).
    layer_filter : list or None
        Optional subset of layer ids to plot (default: all layers).
    """
    if audit_csv is None:
        audit_csv = os.path.join(OUT_DIR, 'flux_loop_audit_3d.csv')
    if not os.path.exists(audit_csv):
        print(f'  [flux_chain] audit CSV not found: {audit_csv} - skipping.')
        return

    df = pd.read_csv(audit_csv)

    # ── daily HGS storage change ΔVWC = end-of-day − start-of-day ─────────────
    if 'dVWC_hgs_daily' not in df.columns:
        if {'VWC_hgs_avg', 'VWC_hgs_avg_start'} <= set(df.columns):
            df['dVWC_hgs_daily'] = df['VWC_hgs_avg'] - df['VWC_hgs_avg_start']
        else:
            print('  [flux_chain] CSV has no start-of-day VWC '
                  '(VWC_hgs_avg_start / dVWC_hgs_daily) — re-run main() to '
                  'regenerate flux_loop_audit_3d.csv with the daily-delta '
                  'columns. Skipping.')
            return

    required = {'hgs_day', 'layer', 'node', 'dVWC_hgs_daily',
                'DRN_net_cm_d', 'SWDELTS_dssat', 'SWDELTS_formula'}
    missing = required - set(df.columns)
    if missing:
        print(f'  [flux_chain] audit CSV missing columns {sorted(missing)} '
              f'- skipping.')
        return

    layers = sorted(int(L) for L in df['layer'].unique())
    nodes  = sorted(int(n) for n in df['node'].unique())
    if layer_filter is not None:
        layers = [L for L in layers if L in set(layer_filter)]
    if node_filter is not None:
        nodes = [n for n in nodes if n in set(node_filter)]

    n_saved = 0
    for L in layers:
        layer_dir = _flux_audit_layer_dir(L)
        for n in nodes:
            d_arr,  v_dvwc = _audit_series(df, n, L, 'dVWC_hgs_daily')
            _,      v_drn  = _audit_series(df, n, L, 'DRN_net_cm_d')
            _,      v_swd  = _audit_series(df, n, L, 'SWDELTS_dssat')
            _,      v_swf  = _audit_series(df, n, L, 'SWDELTS_formula')
            if len(d_arr) == 0:
                continue

            fig, axs = plt.subplots(4, 1, figsize=(13, 13), sharex=True)
            #fig.suptitle(
            #    f'Flux-transformation audit (daily dynamics)  |  '
            #    f'{_node_label(n)}  |  {_layer_label(L)}\n'
            #    f'HGS ΔVWC → DRN net → DSSAT SWDELS  '
            #    f'(all values from flux_loop_audit_3d.csv)',
            #    fontsize=11)

            # ── Stage 1 — HGS daily ΔVWC (end − start) ────────────────────────
            ax = axs[0]
            bar_c = ['steelblue' if v >= 0 else 'tomato' for v in v_dvwc]
            ax.bar(d_arr, v_dvwc, width=0.7, color=bar_c, alpha=0.85)
            ax.axhline(0, color='k', lw=0.5, ls=':')
            ax.set_title('Stage 1 — HGS daily ΔVWC = VWC(end of day) − '
                         'VWC(start of day)   (blue ≥ 0 wetting, red < 0 drying)',
                         fontsize=9, loc='left')
            ax.set_ylabel('ΔVWC  [-]', fontsize=9)
            ax.grid(True, alpha=0.25, axis='y')
            ax.tick_params(labelsize=8)

            # ── Stage 2 — Calculated DRN net ──────────────────────────────────
            ax = axs[1]
            ax.plot(d_arr, v_drn / 100.0, color='seagreen', lw=1.4, marker='o', ms=3)
            ax.axhline(0, color='k', lw=0.5, ls=':')
            ax.set_title('Stage 2 — Calculated DRN net  (DRN_in − DRN_out)  '
                         '[= ΔVWC × layer thickness]', fontsize=9, loc='left')
            ax.set_ylabel('DRN net  [m d$^{-1}$]', fontsize=9)
            ax.grid(True, alpha=0.25)
            ax.tick_params(labelsize=8)

            # ── Stage 3 — Resulting DSSAT SWDELS ──────────────────────────────
            ax = axs[2]
            ax.plot(d_arr, v_swd, color='tomato', lw=1.5, marker='s', ms=3,
                    label='SWDELTS_dssat (DSSAT)')
            ax.plot(d_arr, v_swf, color='black', lw=1.0, ls='--', alpha=0.75,
                    label='SWDELTS_formula (DRN-derived)')
            ax.axhline(0, color='k', lw=0.5, ls=':')
            ax.set_title('Stage 3 — Resulting DSSAT SWDELS  '
                         '[= DRN_net / layer_thickness_cm]  '
                         '(dashed = DRN-derived expectation)',
                         fontsize=9, loc='left')
            ax.set_ylabel('SWDELS  [-]', fontsize=9)
            ax.legend(fontsize=7, loc='best')
            ax.grid(True, alpha=0.25)
            ax.tick_params(labelsize=8)

            # ── Stage 4 — HGS ΔVWC vs DSSAT SWDELS (shared cm³/cm³ axis) ───────
            ax = axs[3]
            ax.plot(d_arr, v_dvwc, color='steelblue', lw=1.6, marker='o', ms=3,
                    label='HGS ΔVWC (end − start)')
            ax.plot(d_arr, v_swd,  color='tomato', lw=1.6, marker='s', ms=3,
                    label='DSSAT SWDELS')
            ax.axhline(0, color='k', lw=0.5, ls=':')
            ax.set_title('Stage 4 — HGS daily ΔVWC vs DSSAT SWDELS  '
                         '(identical units [-], NO scaling → coincident '
                         'lines ⇔ 1:1 transfer)', fontsize=9, loc='left')
            ax.set_ylabel('VWC change  [-]', fontsize=9)
            ax.grid(True, alpha=0.25)
            ax.tick_params(labelsize=8)

            # difference on a twin axis — transparent scaling/coupling check
            diff = (v_dvwc - v_swd
                    if len(v_dvwc) == len(v_swd) else None)
            if diff is not None:
                ax4b = ax.twinx()
                ax4b.bar(d_arr, diff, width=0.5, color='dimgray', alpha=0.30)
                ax4b.set_ylabel('ΔVWC − SWDELS  [-]', fontsize=8,
                                color='dimgray')
                ax4b.tick_params(labelsize=7, colors='dimgray')
                ax4b.spines['right'].set_edgecolor('dimgray')
                fin = np.isfinite(diff)
                rms = (float(np.sqrt(np.nanmean(diff[fin] ** 2)))
                       if fin.any() else np.nan)
                ax.text(0.99, 0.95,
                        f'RMS(HGS ΔVWC − SWDELS) = {rms:.3e} [-]',
                        transform=ax.transAxes, ha='right', va='top',
                        fontsize=8,
                        bbox=dict(boxstyle='round,pad=0.3',
                                  facecolor='white', alpha=0.85))
            ax.legend(fontsize=7, loc='lower left')

            axs[-1].set_xlabel('Simulation time (Days)', fontsize=9)
            fig.subplots_adjust(hspace=0.34)

            out = os.path.join(layer_dir, f'fig_flux_chain_N{n}_L{L}.png')
            fig.savefig(out, dpi=130, bbox_inches='tight')
            plt.close(fig)
            n_saved += 1

    print(f'  Saved {n_saved} per-(node, layer) flux-chain figures into '
          f'{OUT_DIR}\\flux_audit_{{L}}\\  '
          f'({len(layers)} layers × {len(nodes)} nodes)')


# =============================================================================
# ENTRY POINT
# =============================================================================

def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    # ── Step 1: detect available days ─────────────────────────────────────────
    available = auto_detect_days_3d()
    if not available:
        raise RuntimeError(
            f'No nodal_fluid_mass_balance files found for node {NODES[0]} in {HGS_DIR!r}')
    start = START_DAY
    end   = END_DAY if END_DAY is not None else max(available)
    days  = [d for d in available if start <= d <= end]
    print(f'HGS days to process: {days[0]}–{days[-1]}  ({len(days)} total)')
    print(f'Nodes: {NODES}  (areas: {NODE_AREAS})')

    # ── Step 2: load per-node DSSAT time-series files ─────────────────────────
    print('\nLoading per-node DSSAT time-series files ...')
    sw_by_node:          dict = {}
    swdelts_by_node:     dict = {}
    swdeltx_mm_by_node:  dict = {}
    swdeltu_mm_by_node:  dict = {}
    swdeltx_bwb_by_node: dict = {}
    swdeltu_bwb_by_node: dict = {}

    for node in NODES:
        sw_by_node[node]      = load_dssat_txt_node('SW_beforeWB.txt',      node)
        swdelts_by_node[node] = load_dssat_txt_node('SWDELTS_beforeWB.txt', node)
        swdeltx_mm_by_node[node]  = _try_load_node('SWDELTXmm.txt',         node)
        swdeltu_mm_by_node[node]  = _try_load_node('SWDELTUmm.txt',         node)
        swdeltx_bwb_by_node[node] = _try_load_node('SWDELTX_beforeWB.txt',  node)
        swdeltu_bwb_by_node[node] = _try_load_node('SWDELTU_beforeWB.txt',  node)
        print(f'  Node {node}: SW_beforeWB({len(sw_by_node[node])} rows), '
              f'ET-X {"✓" if swdeltx_mm_by_node[node] is not None else "—"}  '
              f'ET-U {"✓" if swdeltu_mm_by_node[node] is not None else "—"}')

    # ── Step 3: pre-load nflux per node ───────────────────────────────────────
    print('\nLoading per-node nflux files ...')
    nflux_by_day_node: dict = {}
    for d in days:
        nd = load_nflux_per_layer_per_node(d)
        if nd:
            nflux_by_day_node[d] = nd
    if nflux_by_day_node:
        print(f'  nflux loaded for {len(nflux_by_day_node)} days')
    else:
        print('  nflux files not found — ET attribution disabled')
        nflux_by_day_node = None

    # ── Step 4: build per-node audit table ────────────────────────────────────
    print('\nBuilding 3-D audit table ...')
    df_audit = build_audit_table_3d(
        days,
        sw_by_node, swdelts_by_node,
        swdeltx_mm_by_node, swdeltu_mm_by_node,
        swdeltx_bwb_by_node, swdeltu_bwb_by_node,
        nflux_by_day_node,
    )
    print(f'  Per-node table shape: {df_audit.shape}')

    # ── Step 5: compute area-weighted aggregate ────────────────────────────────
    print('Computing area-weighted aggregate ...')
    df_area_avg = compute_area_weighted_avg(df_audit)
    print(f'  Area-avg table shape: {df_area_avg.shape}')

    # ── Step 6: console summary ────────────────────────────────────────────────
    print_summary_3d(df_audit, df_area_avg)

    # ── Step 7: zone-total ET day summary ─────────────────────────────────────
    print('Computing zone-total ET day summary (nflux vs WB nodal) ...')
    df_et_day = compute_et_day_summary_3d(days)
    if not df_et_day.empty:
        print(f'  ET day summary: {len(df_et_day)} days')
        print(df_et_day[['nflux_mm', 'WB_nodal_mm', 'diff_mm']].to_string())
    else:
        print('  ET day summary: no data')

    # ── Step 8: figures ────────────────────────────────────────────────────────
    print('\nGenerating figures ...')

    # Plot 1 — nflux vs WB nodal + per-node contributions
    plot_nflux_vs_wb_nodal_3d(df_et_day)

    # Plot 2 — VWC residuals per layer, all nodes
    plot_residuals_3d(df_audit, df_area_avg)

    # Plot 3 — VWC comparison (DSSAT realisations + HGS bracket)
    plot_vwc_comparison_3d(df_audit, df_area_avg)
    plot_vwc_comparison_free_3d(df_audit, df_area_avg)

    # Plot 4 — diff columns: one figure per node (fig_diff_columns_N{n}.png)
    plot_diff_columns_3d(df_audit)

    # Plot 4b — all-layers variant (fig_diff_columns_N{n}_all_layers.png)
    plot_diff_columns_all_layers_3d(df_audit)

    # ── Step 9: save CSV outputs ───────────────────────────────────────────────
    out_csv_per_node = os.path.join(OUT_DIR, 'flux_loop_audit_3d.csv')
    df_audit.to_csv(out_csv_per_node)
    print(f'\nPer-node audit table → {out_csv_per_node}')

    out_csv_avg = os.path.join(OUT_DIR, 'flux_loop_audit_3d_area_avg.csv')
    df_area_avg.to_csv(out_csv_avg)
    print(f'Area-avg audit table  → {out_csv_avg}')

    if not df_et_day.empty:
        out_et = os.path.join(OUT_DIR, 'et_day_summary_3d.csv')
        df_et_day.to_csv(out_et)
        print(f'ET day summary        → {out_et}')

    # ── Step 10: per-node step-by-step flux-transformation audit plots ─────────
    # Parses the pre-compiled flux_loop_audit_3d.csv just written above
    # (no raw HGS/DSSAT files re-read) and writes one chain figure per node
    # into OUT_DIR/flux_audit/.
    print('\nGenerating per-node flux-transformation audit plots ...')
    plot_flux_chain_per_node(out_csv_per_node)

    print('\nDone.')


if __name__ == '__main__':
    main()
