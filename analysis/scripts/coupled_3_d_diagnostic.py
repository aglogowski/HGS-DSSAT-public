"""
coupled_3_d_diagnostic.py
=========================
3-D FSM diagnostic: per-node HGS vs DSSAT water balance comparison for the
coupled_FSM_v2 model.  Spatial geometry, layer counts, and sheet numbers are
loaded dynamically from mapping_pkl.p and the HGS grok file — no hardcoded
constants for node count, areas, or layer thicknesses.

Dynamic configuration (loaded at import time)
──────────────────────────────────────────────
  NODES        : sorted list of HGS node IDs from mapping hncvdm
  N_COLS       : total number of nodes (= len(NODES))
  NODE_AREAS   : {node_id: CVFE_area_m2} — CVFE polygon area per node [m²]
  DS_LAYERS    : sorted DSSAT layer indices [1 .. N_LAYERS]
  OLF_SHEET    : OLF surface sheet index (= max PM sheet + 1)
  TOP_SHEET    : highest PM sheet index  (= max(hnsdb.keys()))
  MIN_SHEET    : lowest PM sheet index   (= min(hnsdb.keys()))
  TH_DICT      : {L: thickness_m} — read from grok 'proportional sublayering'

Output CSV — one row per Column_ID per run:
  Column_ID                   : HGS node / DSSAT zone ID
  Poly_Area_m2                : CVFE polygon area from nodal FMB header [m²]
  HGS_Initial_Water_mm        : CVFE VWC integral at the first available FMB day [mm]
  HGS_Final_Water_mm          : CVFE VWC integral at the last  available FMB day [mm]
  DSSAT_Initial_Water_mm      : SoilWatBal.OUT or SoilWater.OUT fallback [mm]
  DSSAT_Final_Water_mm        : SoilWatBal.OUT or SoilWater.OUT fallback [mm]
  DSSAT_Scaled_Total_ET_mm    : cumulative nflux ET (days 1–DAY_FINAL) summed over
                                all N_NFLUX_SHEETS sheets for this node [mm]

HGS depth conversion: VWC-based, area-independent (VWC is m³/m³)
  water_mm = Σ_L (VWC{OLF_SHEET-L} + VWC{TOP_SHEET-L}) / 2 × TH_DICT[L] × 1000
nflux ET depth:  mm = Σ_sheets(node_rate × 1/24) / NODE_AREAS[node] × 1000

Reference: ModelInfoExchange.py :: GenerateDSSATDailyDRNHGSNodalFlux2,
                                   GenerateNodalFluxTimeValueTableDSSATET
"""

import os
import re
import glob
import pickle
import warnings
import numpy as np
import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────────────
# Resolve paths relative to the repository so the script is portable across
# machines. This file lives at
#   <repo>/codebase/pyHGSDSSAT/High_prio_diagnostic/coupled_3_d_diagnostic.py
# so the repo root is four directories up.
REPO_ROOT   = os.path.dirname(os.path.dirname(os.path.dirname(
                  os.path.dirname(os.path.abspath(__file__)))))

# Input coupled-model directory under <repo>/model.
#   'coupled_FSM'   -> MODEL_PREFIX = 'FSM_e'         (default)
#   'coupled_FSM_1_D' is also possible (same MODEL_PREFIX).
MODEL_DIR_NAME = 'Coupled_FSM_20261123'   # or 'coupled_FSM_1_D'

# Output diagnostics directory under <repo>/analysis.
#   'Coupled_FSM'                  -> MODEL_PREFIX = 'FSM_e'         (default)
#   'Coupled_1_D_9_area_restart'   -> MODEL_PREFIX = 'lys_e_for_FSM'
OUT_DIR_NAME   = 'Coupled_FSM_20261123'   # or 'Coupled_1_D_9_area_restart'

BASE        = os.path.join(REPO_ROOT,'HGS-DSSAT' ,'model', MODEL_DIR_NAME)
HGS_DIR     = os.path.join(BASE, 'hgs')
DSSAT_DIR   = os.path.join(BASE, 'dssat')
OUT_DIR     = os.path.join(REPO_ROOT, 'HGS-DSSAT', 'analysis', OUT_DIR_NAME)
OUT_CSV     = os.path.join(OUT_DIR, 'coupled_3d_diagnostic_v3.csv')

# HGS output-file prefix. Use 'FSM_e' for coupled_FSM.
# NOTE: for the Coupled_1_D_9_area_restart variant set MODEL_PREFIX = 'lys_e_for_FSM'.
MODEL_PREFIX = 'FSM_e'#lys_e_for_FSM FSM_e lys_e_triangular_FSM

# ── Dynamic configuration from mapping_pkl.p + grok ───────────────────────────
with open(os.path.join(BASE, 'mapping', 'mapping_pkl.p'), 'rb') as _f:
    _mapping = pickle.load(_f)

_hncvdm = _mapping['hncvdm']   # {node_id_str: [dssat_id_str, cvfe_area_m2]}
_dlhl   = _mapping['dlhl']     # {dssat_layer: hgs_element_sheet}
_hnsdb  = _mapping['hnsdb']    # {pm_sheet: dssat_layer_index}

# Node geometry
NODES      = sorted([int(k) for k in _hncvdm.keys()])
N_COLS     = len(NODES)
NODE_AREAS = {int(k): float(v[1]) for k, v in _hncvdm.items()}

# nflux file inner-node ordering — MUST match the generator exactly.
# GenerateNodalFluxTimeValueTableDSSATET (ModelInfoExchange.py) builds the per-sheet
# node loop with `nodes_list = sorted(mapping['hncvdm'].keys(), key=int)` — i.e.
# ASCENDING NUMERIC node number.  HGS applies the nflux values to the
# 'coupled_section' node set in that same ascending-node-number order.  We
# replicate that ordering here and map each node id to its 0-based column
# position in the nflux value list.  (dssat_id values themselves are kept as
# TEXT — see DSSAT_IDS below — only the ORDERING is numeric.)
NODE_FILE_ORDER = sorted(_hncvdm.keys(), key=int)        # ascending numeric node order
NODE_FILE_IDX   = {int(k): i for i, k in enumerate(NODE_FILE_ORDER)}

# dssat_id per node, kept as TEXT (characters) exactly as stored in the mapping.
DSSAT_IDS       = {int(k): str(v[0]) for k, v in _hncvdm.items()}

# Sheet / layer configuration (derived from mapping)
DS_LAYERS      = sorted(_dlhl.keys())                    # [1, 2, ..., N_layers]
TOP_SHEET      = int(max(_hnsdb.keys()))                 # highest PM sheet
OLF_SHEET      = TOP_SHEET + 1                          # OLF surface sheet
MIN_SHEET      = int(min(_hnsdb.keys()))                 # lowest PM sheet
N_LAYERS       = len(DS_LAYERS)                          # 9
N_NFLUX_SHEETS = len(_hnsdb)                             # sheets in nflux (= N_LAYERS + 1)


def _load_th_from_grok(_hgs_dir, _model_pfx, _ds_layers):
    """Read layer thicknesses [m] from grok 'proportional sublayering' block."""
    for _gp in [os.path.join(_hgs_dir, _model_pfx + '_day0.grok'),
                os.path.join(_hgs_dir, _model_pfx + '.grok')]:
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
        f'Tried: {_model_pfx}_day0.grok, {_model_pfx}.grok')


TH_DICT = _load_th_from_grok(HGS_DIR, MODEL_PREFIX, DS_LAYERS)


# ── Dynamic simulation length (from nodal FMB files for Node 1) ───────────────
def _detect_fmb_days(_hgs_dir, _model_pfx, _ref_node=1):
    """Return sorted list of HGS simulation days for _ref_node.

    Scans for nodal_fluid_mass_balance.{_ref_node}.dat files and extracts
    the integer day from each filename.  Node 1 (the first in NODES) is
    guaranteed to exist in any valid run and is used as the reference probe.
    """
    _days = []
    _pat  = os.path.join(
        _hgs_dir,
        f'{_model_pfx}_day*o.nodal_fluid_mass_balance.{_ref_node}.dat')
    for _fp in glob.glob(_pat):
        _m = re.search(r'_day(\d+)o\.nodal_fluid_mass_balance', _fp, re.IGNORECASE)
        if _m:
            _days.append(int(_m.group(1)))
    return sorted(_days)


_fmb_days = _detect_fmb_days(HGS_DIR, MODEL_PREFIX, _ref_node=NODES[0])
if not _fmb_days:
    raise RuntimeError(
        f'No nodal FMB files found for node {NODES[0]} in {HGS_DIR!r}')

DAY_INIT   = _fmb_days[0]         # first available day (typically 0)
DAY_FINAL  = _fmb_days[-1]        # last  available day (max simulation day)
NFLUX_DAYS = range(1, DAY_FINAL + 1)   # nflux starts at day 1 (day 0 = initial state)
print(f'  FMB days detected: {DAY_INIT}–{DAY_FINAL}  ({len(_fmb_days)} files, node {NODES[0]})')


# ── Helper: parse a nodal FMB file ────────────────────────────────────────────
def _parse_nodal_fmb(day, col):
    """Return (poly_area_m2, DataFrame) for node `col` on simulation `day`.

    Reads the nodal_fluid_mass_balance.{col}.dat file produced by HGS for the
    given day.  Uses the same parsing logic as GenerateDSSATDailyDRNHGSNodalFlux2
    in ModelInfoExchange.py: polygon area from the '# Polygon control volume
    area:' header line; column names from the VARIABLES= line; data from the
    first Zone T= block onward.
    """
    fpath = os.path.join(
        HGS_DIR,
        f'{MODEL_PREFIX}_day{day}o.nodal_fluid_mass_balance.{col}.dat')

    with open(fpath, 'r') as fh:
        lines = fh.readlines()

    area_line = next(
        (ln for ln in lines if 'Polygon control volume area' in ln), None)
    if area_line is None:
        raise RuntimeError(f'Area header not found in {fpath}')
    poly_area = float(area_line.split(':')[-1].strip())

    vars_line = next(ln for ln in lines if ln.strip().startswith('VARIABLES='))
    col_names = [c.replace('"', '').strip()
                 for c in vars_line.strip().split('=', 1)[1].split(',')]

    data_start = next(i + 1 for i, ln in enumerate(lines) if 'Zone T=' in ln)

    df = pd.read_csv(
        fpath, skiprows=data_start, names=col_names,
        sep=r'\s+', engine='python', header=None, comment='#')

    return poly_area, df


# ── Helper: HGS profile water depth [mm] via CVFE element-average VWC ────────
def _hgs_water_mm(df, row_idx):
    """Total profile water [mm] for one node at one timestep row.

    Uses the CVFE element-average formula for each DSSAT layer L:

        water_L [mm] = (VWC{OLF_SHEET-L} + VWC{TOP_SHEET-L}) / 2
                       × TH_DICT[L] × 1000

    Summed over all DS_LAYERS (N_LAYERS coupled DSSAT layers).  Sheet indices
    OLF_SHEET and TOP_SHEET are derived dynamically from mapping_pkl.p.

    Why NOT summing Volume columns directly
    ----------------------------------------
    Summing nodal CV Volume columns over-counts because the boundary half-
    elements above (OLF interface) and below (deepest PM sheet) extend outside
    the coupled zone, inflating the total significantly.

    The VWC-based formula uses only the coupled layer thicknesses from TH_DICT
    and is identical to the VWC-cascade in GenerateDSSATDailyDRNHGSNodalFlux2.
    """
    total_mm = 0.0
    for L in DS_LAYERS:
        vwc_top = float(df[f'VWC{OLF_SHEET - L:02d}'].iloc[row_idx])
        vwc_bot = float(df[f'VWC{TOP_SHEET - L:02d}'].iloc[row_idx])
        total_mm += (vwc_top + vwc_bot) / 2.0 * TH_DICT[L] * 1000.0
    return total_mm


# ── Helper: read Soil H20 start and final from SoilWatBal.OUT ─────────────────
# ── Helper: read crop evaluation columns from Evaluate.OUT ──────────────────
EVAL_COLS = ['HWAMS', 'CWAMS', 'VN%MS', 'HINMS', 'CNAMS', 'ADAPS', 'MDAPS']
# Rename VN%MS to a DataFrame-safe name
EVAL_RENAME = {'VN%MS': 'VN_pct_MS'}


def _read_evaluate_out(dssat_col):
    """Parse Evaluate.OUT for one DSSAT node.

    Returns a list of dicts — one entry per Run — containing:
      Run_ID, HWAMS, CWAMS, VN_pct_MS, HINMS, CNAMS, ADAPS, MDAPS
    DSSAT missing-value sentinel (-99 / -99.0) is replaced with None.
    """
    fpath = os.path.join(DSSAT_DIR, str(dssat_col), 'Evaluate.OUT')
    if not os.path.isfile(fpath):
        return []   # file absent in a partial/crashed run — caller handles empty list
    with open(fpath) as fh:
        lines = fh.readlines()

    # Header row starts with '@'
    header_line = next(ln for ln in lines if ln.startswith('@'))
    headers = header_line.split()
    headers[0] = 'RUN'   # strip leading '@'

    # Data rows: skip !, *, @, $ lines
    skip_chars = ('!', '*', '@', '$')
    data_lines = [ln for ln in lines
                  if ln.strip() and not ln.strip()[0] in skip_chars]

    rows = []
    for dl in data_lines:
        parts = dl.split()
        if len(parts) < len(headers):
            continue
        # zip to max of headers length (extra trailing tokens ignored)
        row_raw = dict(zip(headers, parts[:len(headers)]))

        def _val(key):
            raw = row_raw.get(key, None)
            if raw is None:
                return None
            try:
                v = float(raw)
                return None if v in (-99.0, -99) else v
            except ValueError:
                return raw   # keep strings (EXCODE, CR, etc.)

        rows.append({
            'Run_ID'    : int(row_raw['RUN']),
            'HWAMS'     : _val('HWAMS'),
            'CWAMS'     : _val('CWAMS'),
            'VN_pct_MS' : _val('VN%MS'),
            'HINMS'     : _val('HINMS'),
            'CNAMS'     : _val('CNAMS'),
            'ADAPS'     : _val('ADAPS'),
            'MDAPS'     : _val('MDAPS'),
        })
    return rows


def _read_soilwatbal(dssat_col):
    """Return (start_mm, final_mm) total soil water for DSSAT node dssat_col.

    Primary source : SoilWatBal.OUT — regex for 'Soil H20 (start)/(final)'.
    Fallback source: SoilWater.OUT  — sum SW1D..SW{N_LAYERS}D for the first
                     and last data rows (i.e. first and last simulation day).
    """
    # ── Primary: SoilWatBal.OUT ───────────────────────────────────────────────
    swb_path = os.path.join(DSSAT_DIR, str(dssat_col), 'SoilWatBal.OUT')
    if os.path.isfile(swb_path):
        try:
            with open(swb_path) as fh:
                content = fh.read()
            m_start = re.search(
                r'Soil H20 \(start\) on Year/day \d+/\d+\s+([\d.]+)', content)
            m_final = re.search(
                r'Soil H20 \(final\) on Year/day \d+/\d+\s+([\d.]+)', content)
            if m_start and m_final:
                return float(m_start.group(1)), float(m_final.group(1))
        except OSError:
            pass

    # ── Fallback: SoilWater.OUT ───────────────────────────────────────────────
    sw_path  = os.path.join(DSSAT_DIR, str(dssat_col), 'SoilWater.OUT')
    sw_cols  = [f'SW{i}D' for i in range(1, N_LAYERS + 1)]
    with open(sw_path) as fh:
        lines = fh.readlines()
    # Last '@' header line covers the final run when multiple runs are present
    header_idx = max(i for i, ln in enumerate(lines) if ln.startswith('@'))
    headers = lines[header_idx].split()
    headers[0] = headers[0].lstrip('@')
    skip_chars = frozenset({'@', '!', '*', '$'})
    data_lines = [ln for ln in lines[header_idx + 1:]
                  if ln.strip() and ln.strip()[0] not in skip_chars]
    if not data_lines:
        raise RuntimeError(f'SoilWater.OUT for node {dssat_col} has no data rows')

    def _row_sum(ln):
        """Sum profile water depth [mm]: VWC × layer_thickness_mm per layer.

        SW{i}D in SoilWater.OUT is volumetric water content [cm³/cm³].
        Multiplying by layer thickness in mm gives water depth in mm.
        """
        parts = ln.split()
        row   = dict(zip(headers, parts))
        return sum(
            float(row[c]) * TH_DICT[i] * 1000.0
            for i, c in enumerate(sw_cols, start=1)
            if c in row
        )

    return _row_sum(data_lines[0]), _row_sum(data_lines[-1])


def _read_et_last_day_esaa(dssat_col):
    """Return the last simulated day's soil evaporation ESAA [mm/d] from ET.OUT.

    ESAA is the daily actual soil evaporation (mm/d) column in ET.OUT.  The
    HGS final water balance is captured at the end of the last coupled day but
    does not subtract that day's DSSAT soil evaporation; this value lets the
    caller form a corrected HGS final water depth.

    Uses the LAST '@'-header in the file (covers the final run when multiple
    runs are present) and the LAST data row beneath it (final simulation day).
    Returns float('nan') if ET.OUT is absent or has no data rows.
    """
    fpath = os.path.join(DSSAT_DIR, str(dssat_col), 'ET.OUT')
    if not os.path.isfile(fpath):
        return float('nan')
    with open(fpath) as fh:
        lines = fh.readlines()

    header_idx = max((i for i, ln in enumerate(lines) if ln.startswith('@')),
                     default=None)
    if header_idx is None:
        return float('nan')
    headers = lines[header_idx].split()
    headers[0] = headers[0].lstrip('@')
    if 'ESAA' not in headers:
        return float('nan')
    esaa_idx = headers.index('ESAA')

    skip_chars = frozenset({'@', '!', '*', '$'})
    data_lines = [ln for ln in lines[header_idx + 1:]
                  if ln.strip() and ln.strip()[0] not in skip_chars]
    if not data_lines:
        return float('nan')

    parts = data_lines[-1].split()
    if esaa_idx >= len(parts):
        return float('nan')
    try:
        return float(parts[esaa_idx])
    except ValueError:
        return float('nan')


# ── Step 1: cache nodal FMB data for DAY_INIT and DAY_FINAL ──────────────────
print('Parsing HGS nodal fluid mass balance files ...')
fmb = {}   # fmb[(day, col)] = (poly_area_m2, DataFrame)
for day in (DAY_INIT, DAY_FINAL):
    for col in NODES:
        print(f'  day={day:3d}  col={col}', end='\r')
        fmb[(day, col)] = _parse_nodal_fmb(day, col)
print('\n  Done.')


# ── Step 2: accumulate DSSAT ET from nflux archive files ──────────────────────
# nflux file layout: outer = sorted PM sheets [MIN_SHEET..TOP_SHEET] (N_NFLUX_SHEETS
# entries), inner = NUMERICALLY-sorted node ids (see NODE_FILE_IDX — matches the
# generator's `sorted(hncvdm.keys(), key=int)` and HGS's ascending-node-number BC
# assignment).  Total = N_COLS × N_NFLUX_SHEETS.
# 0-based index for node at file position col_idx, sheet sheet_idx: idx = sheet_idx * N_COLS + col_idx
print(f'Summing nflux ET across days {NFLUX_DAYS.start}-{NFLUX_DAYS.stop - 1} ...')
et_total = np.zeros(N_COLS * N_NFLUX_SHEETS)   # all nodes × sheets, cumulative m³

_expected_nflux = N_COLS * N_NFLUX_SHEETS   # sanity-check against file header

for day in NFLUX_DAYS:
    fpath = os.path.join(HGS_DIR, f'{day}nflux.txt')
    if not os.path.isfile(fpath):
        continue   # partial run — skip missing nflux day
    with open(fpath) as fh:
        raw = fh.readlines()
    n_in_file = int(raw[0].strip())   # honour the count written by the coupling script
    if n_in_file != _expected_nflux:
        warnings.warn(
            f'Day {day}: nflux file declares {n_in_file} values '
            f'but expected {_expected_nflux} (N_COLS={N_COLS} × '
            f'N_NFLUX_SHEETS={N_NFLUX_SHEETS}). Skipping day.')
        continue
    vals = np.array([float(ln.strip()) for ln in raw[1:n_in_file + 1] if ln.strip()])
    # nflux values are rates [m³/d] applied over a 1-hour ET window.
    # Actual daily ET volume = rate × (et_duration_h / 24) = rate / 24.
    # (rate_factor in GenerateNodalFluxTimeValueTableDSSATET = (24/1)/1000,
    #  so: nflux = ET_mm * area/1000 * 24  →  ET_m3/day = nflux / 24)
    et_total += np.abs(vals) / 24.0

# Aggregate: for each column C sum over all N_NFLUX_SHEETS sheets
# File layout: sorted sheets × NUMERICALLY-sorted nodes (see NODE_FILE_IDX);
# node C across all sheets: indices = [file_idx + s * N_COLS for s in range(N_NFLUX_SHEETS)]
et_col_m3 = {}
for col in NODES:
    col_idx = NODE_FILE_IDX[col]
    indices = [col_idx + s * N_COLS for s in range(N_NFLUX_SHEETS)]
    et_col_m3[col] = et_total[indices].sum()

print('  Done.')

# Cumulative ET [mm]: summed over all N_NFLUX_SHEETS sheets, normalised by node area
# ── Step 3: build per-node output table ──────────────────────────────────────
print('Building output table ...')
records = []

for col in NODES:
    area_m2 = NODE_AREAS[col]

    poly_area_init,  df_init  = fmb[(DAY_INIT,  col)]
    poly_area_final, df_final = fmb[(DAY_FINAL, col)]

    # HGS total water depth [mm]: CVFE element-average VWC over N_LAYERS DSSAT layers
    # (area-independent — VWC is m³/m³, depth = integral of VWC over profile)
    hgs_init_mm  = _hgs_water_mm(df_init,  row_idx=0)   # first timestep of DAY_INIT
    hgs_final_mm = _hgs_water_mm(df_final, row_idx=-1)  # last  timestep of DAY_FINAL

    # DSSAT water balance — SoilWatBal.OUT with SoilWater.OUT fallback [mm]
    try:
        dssat_start_mm, dssat_final_mm = _read_soilwatbal(col)
    except Exception as _e:
        warnings.warn(f'Node {col}: soil water read failed — {_e}')
        dssat_start_mm = dssat_final_mm = float('nan')

    # Cumulative ET [mm]: summed over all N_NFLUX_SHEETS sheets, normalised by node area
    et_mm = et_col_m3[col] / area_m2 * 1000.0

    # Last coupled day's DSSAT soil evaporation ESAA [mm] from ET.OUT.
    # HGS_Final_Water_mm does not subtract this final-day ET, so expose it and
    # provide a corrected HGS final water depth (HGS_Final - ESAA).
    esaa_last_mm = _read_et_last_day_esaa(col)
    corrected_hgs_final_mm = (hgs_final_mm - esaa_last_mm
                              if not np.isnan(esaa_last_mm) else float('nan'))

    # Evaluate.OUT: one entry per run; returns [] if file absent (crashed run)
    eval_runs = _read_evaluate_out(col)
    if not eval_runs:
        eval_runs = [{'Run_ID': None, 'HWAMS': None, 'CWAMS': None,
                      'VN_pct_MS': None, 'HINMS': None, 'CNAMS': None,
                      'ADAPS': None, 'MDAPS': None}]

    # dssat_id as TEXT (characters) — the canonical key used to merge with the
    # spatial shapefile and across the framework.  Column_ID is the HGS node id,
    # also written as text so downstream joins are always string-keyed.
    dssat_id_txt = DSSAT_IDS[col]

    for run in eval_runs:
        records.append({
            'Column_ID'                            : str(col),
            'dssat_id'                             : dssat_id_txt,
            'Run_ID'                               : run['Run_ID'],
            'Poly_Area_m2'                         : area_m2,
            'HGS_Initial_Water_mm'                 : round(hgs_init_mm,  2),
            'HGS_Final_Water_mm'                   : round(hgs_final_mm, 2),
            'ET_Last_Day_ESAA_mm'                  : (round(esaa_last_mm, 3)
                                                      if not np.isnan(esaa_last_mm)
                                                      else float('nan')),
            'corrected_HGS_Final_Water_mm'         : (round(corrected_hgs_final_mm, 2)
                                                      if not np.isnan(corrected_hgs_final_mm)
                                                      else float('nan')),
            'DSSAT_Initial_Water_mm'               : dssat_start_mm,
            'DSSAT_Final_Water_mm'                 : dssat_final_mm,
            'DSSAT_Scaled_Total_ET_mm'             : round(et_mm, 2),
            # Crop evaluation from Evaluate.OUT (simulated values, S suffix)
            'Yield at harvest maturity [kg dm/ha]' : run['HWAMS'],   # Yield at harvest maturity [kg dm/ha]
            'Tops weight at maturity [kg dm/ha]'   : run['CWAMS'],   # Tops weight at maturity [kg dm/ha]
            'Vegetative N at maturity [%]'         : run['VN_pct_MS'],  # Vegetative N at maturity [%]
            'N harvest index at maturity'          : run['HINMS'],   # N harvest index at maturity
            'Tops N at maturity [kg N/ha]'         : run['CNAMS'],   # Tops N at maturity [kg N/ha]
            'Anthesis day'                         : run['ADAPS'],   # Anthesis day
            'Physiological maturity day'           : run['MDAPS'],   # Physiological maturity day
        })

df_out = pd.DataFrame(records)

# ── Diagnostic: compare HGS vs DSSAT initial water ────────────────────────────
hgs_mean   = df_out['HGS_Initial_Water_mm'].mean()
dssat_mean = df_out['DSSAT_Initial_Water_mm'].mean()
diff       = hgs_mean - dssat_mean
print('\n── Initial Water Storage Diagnostic ──────────────────────────────────────')
print(f'  HGS  mean initial water : {hgs_mean:.2f} mm')
print(f'  DSSAT mean initial water: {dssat_mean:.2f} mm')
print(f'  Difference (HGS - DSSAT): {diff:+.2f} mm  '
      f'({"MATCH" if abs(diff) < 5 else "WARNING: mismatch > 5 mm"})')
print('──────────────────────────────────────────────────────────────────────────')
print(df_out.to_string(index=False))

try:
    os.makedirs(OUT_DIR, exist_ok=True)
    df_out.to_csv(OUT_CSV, index=False)
    print(f'\nSaved {len(df_out)}-row CSV → {OUT_CSV}')
except PermissionError:
    print(f'\nWARNING: could not write {OUT_CSV} — close the file in Excel first.')
