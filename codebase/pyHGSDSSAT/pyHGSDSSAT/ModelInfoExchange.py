import os
import numpy as np
import pandas as pd
import pickle as pkl
import matplotlib.pyplot as plt

# Verbose diagnostic output (per-node DRN tables, cascade rows, aggregation
# cross-checks, soil-water sync echoes).  Off by default so the coupled run keeps
# the terminal limited to coupling progress.  Set ModelInfoExchange.VERBOSE = True
# (or env MIE_VERBOSE=1) to restore the full diagnostic dump.  WARNING messages
# are always printed regardless of this flag.
VERBOSE = os.environ.get('MIE_VERBOSE', '0') not in ('0', '', 'false', 'False')


def _dbg(*args, **kwargs):
    """Print only when VERBOSE is enabled (routine diagnostic output)."""
    if VERBOSE:
        print(*args, **kwargs)


def ExposeMappingVariables(coupled_mod_dir):
    """

    Parameters:
    coupled_mod_dir (str): path to coupled model
            
    Returns:
    mapping_dict (dict): dictionary containing all mapping information

    """
    # Get path
    mapping_dict_path = os.path.join(coupled_mod_dir,r'mapping\mapping_pkl.p')
    # Unpickle the file
    with open(mapping_dict_path,'rb') as file:
        mapping = pkl.load(file)
    return mapping


def CoupledNodes(mapping):
    """Ascending (numeric) list of the 2-D node ids that drive a DSSAT column.

    Partial coupling (CouplingModes) stores uncoupled nodes in mapping['hncvdm']
    with dssat_id None/blank; they stay in the dict because len(hncvdm) is the
    per-sheet node count used for HGS global node numbering.  Legacy mappings
    (every node has a dssat_id) return all nodes — unchanged behaviour.
    """
    from .CouplingModes import is_blank_id
    return [n for n in sorted(mapping['hncvdm'].keys(), key=int)
            if not is_blank_id(mapping['hncvdm'][n][0])]

def _round_vwc_conserving_storage(vwc, dz_mm, target_mm, decimals=3):
    """Round layer VWC to ``decimals`` places so the profile storage is conserved.

    DSSAT carries the initial soil water with 3 decimals (the input module
    writes SWINIT to DSSAT48.INP as F5.3), so independent rounding of every
    layer shifts the profile storage sum(SH2O * DLAYR) by up to ~0.1 mm.  Here
    each layer is rounded either down or up (never more than one unit of the
    last decimal away from the exact value) and the combination is chosen that
    (1) brings the storage closest to ``target_mm`` and (2) among those, stays
    closest to the exact layer values (thickness-weighted squared error).

    vwc, dz_mm : sequences per layer (exact VWC [-], thickness [mm])
    Returns the list of rounded VWC values.
    """
    import itertools
    scale = 10 ** decimals
    options = []
    for v in vwc:
        x = v * scale
        if abs(x - round(x)) < 1e-6:                 # already on the grid
            options.append((int(round(x)),))
        else:
            lo = int(np.floor(x))
            options.append((lo, lo + 1))

    def _key(combo):
        total = sum(k * d for k, d in zip(combo, dz_mm)) / scale
        fidelity = sum(d * (k / scale - v) ** 2 for k, v, d in zip(combo, vwc, dz_mm))
        return (round(abs(total - target_mm), 6), fidelity)

    if sum(len(o) > 1 for o in options) <= 16:       # exhaustive (<= 65 536 combos)
        best = min(itertools.product(*options), key=_key)
    else:                                            # greedy fallback for deep profiles
        best = [min(o, key=lambda k, v=v: abs(k / scale - v))
                for o, v in zip(options, vwc)]
        improved = True
        while improved:
            improved = False
            for i, o in enumerate(options):
                for k in o:
                    trial = list(best)
                    trial[i] = k
                    if _key(trial) < _key(best):
                        best, improved = trial, True
    return [k / scale for k in best]


def SyncDSSATInitialSoilWaterToHGS(mapping, model_name,
                                   coupled_mod_hgs_dir, coupled_mod_dssat_dir,
                                   whx_filename='SWSW7501.WHX', day=0,
                                   match_storage=False, other_fields='as_written',
                                   return_report=False):
    """Align each DSSAT node's *INITIAL CONDITIONS SH2O with the HGS starting state.

    Purpose
    -------
    Before Day 0 of the coupled run, both models must begin from an identical
    water state.  HydroGeoSphere (HGS) holds the authoritative initial volumetric
    water content (VWC) on its vertical PM sheets; DSSAT holds its own initial
    soil water as the per-layer ``SH2O`` column inside the ``*INITIAL CONDITIONS``
    block of the experiment ``.WHX`` FileX.  This routine overwrites those static
    ``SH2O`` values, per node, with the HGS day-0 VWC sheet-average for each DSSAT
    soil layer, so the two models share the same starting profile.

    Logic
    -----
    1. Read initial HGS VWC
         The routine works per DSSAT zone (the distinct ``dssat_id`` values of
         ``mapping['hncvdm']``).  For each zone the day-0 nodal fluid mass
         balance file of that zone's control area is opened:
             ``{model_name}_day{day}o.nodal_fluid_mass_balance.{dssat_id}.dat``
         and the *very first* recorded data row (HGS t = 0) is taken.  The VWC
         columns are ``VWC{sheet:02d}`` exactly as in
         ``GenerateDSSATDailyDRNHGSNodalFlux2``.  When every HGS node drives its
         own DSSAT column (``dssat_id == node id``) this is one file per node;
         when several nodes share one DSSAT column (e.g. coupled_v5: nine nodes,
         one zone) the zone file is read once and the .WHX is written once.

    2. Sheet-to-layer average (CVFE element average)
         The sheet topology is derived dynamically from ``mapping['hnsdb']``:
             ``top_sheet = max(hnsdb.keys())``   (highest PM sheet)
             ``olf_sheet = top_sheet + 1``       (OLF surface sheet)
         For DSSAT layer ``L`` (1-based Fortran index from ``mapping['dlhl']``):
             top node sheet = ``olf_sheet - L``   ->  ``VWC{olf_sheet-L:02d}``
             bot node sheet = ``top_sheet - L``   ->  ``VWC{top_sheet-L:02d}``
             ``SH2O(L) = (VWC_top + VWC_bot) / 2``
         identical to the element-average mapping used by the daily DRN cascade,
         so the initial state is consistent with the per-day flux exchange.

    3. Rewrite the .WHX *INITIAL CONDITIONS block
         The ``.WHX`` for the node is located at
             ``{coupled_mod_dssat_dir}/{dssat_id}/{whx_filename}``
         (falling back to a ``data`` sub-directory if not present in the node
         root).  The ``*INITIAL CONDITIONS`` section is parsed down to its
         ``@C  ICBL  SH2O  SNH4  SNO3`` header, and each following layer line has
         its ``SH2O`` field replaced with the matching HGS-derived value.  Every
         line is re-emitted with the exact DSSAT FileX fixed-width FORMAT used by
         the reader ``IPSLIN.for``:

             ``FORMAT (I3, F5.0, 3(1X, F5.0))``

             cols  1- 3 : level number  (I3)
             cols  4- 8 : ICBL depth    (F5.0)
             col      9 : blank (1X)
             cols 10-14 : SH2O          (F5.0)   <- overwritten here
             col     15 : blank (1X)
             cols 16-20 : SNH4          (F5.0)
             col     21 : blank (1X)
             cols 22-26 : SNO3          (F5.0)

         SH2O is written as ``'{:5.3f}'`` (e.g. ``0.235``) so it occupies the full
         5-character field and DSSAT reads the complete value without truncation.
         ICBL / SNH4 / SNO3 are recovered from the original line by whitespace
         tokenisation and re-emitted in their correct fields, so the rewritten
         block is strictly aligned to the FORMAT regardless of any pre-existing
         column drift in the source file.

    Indexing note (Python 0-based vs Fortran 1-based)
    -------------------------------------------------
    ``ds_layers`` are the 1-based Fortran layer numbers from ``mapping['dlhl']``.
    The IC layer lines are matched to them positionally: the k-th IC layer line
    (Python ``k = 0, 1, ...``) corresponds to Fortran layer ``ds_layers[k]``.
    Surplus IC lines beyond ``len(ds_layers)`` are left untouched; missing ones
    are simply not written.

    Parameters
    ----------
    mapping               : dict  mapping dictionary from ExposeMappingVariables
    model_name            : str   HGS model prefix (e.g. 'lys_e_for_FSM')
    coupled_mod_hgs_dir   : str   path to HGS output directory (holds day-0 FMB)
    coupled_mod_dssat_dir : str   path to DSSAT models root directory
    whx_filename          : str   experiment FileX name (default 'SWSW7501.WHX')
    day                   : int   HGS day index of the initial state (default 0)
    match_storage         : bool  False (default): every layer is rounded to 3
                            decimals independently, as before.  True: the layers
                            are rounded with ``_round_vwc_conserving_storage`` so
                            that the DSSAT profile storage sum(SH2O * DLAYR) equals
                            the HGS storage sum(layer-mean VWC * thickness) — the
                            trapezoidal VWC integral over the coupled depth — to
                            the resolution of DSSAT's 3-decimal initial condition.
    other_fields          : str   how ICBL / SNH4 / SNO3 are carried over.
                            'as_written' (default): whitespace tokens, re-emitted
                            in their correct columns (repairs column drift, so
                            DSSAT may read different SNH4/SNO3 than before).
                            'as_read': the values DSSAT's fixed-column reader
                            ``FORMAT (I3,F5.0,3(1X,F5.0))`` gets from the existing
                            line are kept, so SH2O is the only quantity DSSAT
                            reads differently after the rewrite.
    return_report         : bool  also return the per-zone storage report.

    Returns
    -------
    dict   {dssat_id: {L: SH2O_value, ...}, ...}  the HGS layer VWC per zone
           (4 decimals), for logging / verification by the calling controller.
    With ``return_report=True`` a tuple ``(that dict, report)`` where
    ``report[dssat_id]`` holds ``hgs_layer_vwc``, ``sh2o`` (values written),
    ``dz_cm``, ``hgs_storage_mm``, ``dssat_storage_mm``, ``diff_mm``
    (HGS − DSSAT), ``hgs_time_d`` and ``whx_path``.

    Notes
    -----
    Call this once from the main execution controller *before* the Day 0 DSSAT
    invocation, e.g.::

        mapping = ModelInfoExchange.ExposeMappingVariables(coupled_mod_dir)
        ModelInfoExchange.SyncDSSATInitialSoilWaterToHGS(
            mapping, model_name, coupled_mod_hgs_dir, coupled_mod_dssat_dir)
    """
    dl_dict    = mapping['dlhl']
    ds_layers  = sorted(dl_dict.keys())                 # [1, 2, ..., N_layers]
    # DSSAT zones in ASCENDING NUMERIC order of their first HGS node (node ids
    # are strings: key=int inside CoupledNodes), each zone handled once.  Only
    # DSSAT-coupled nodes (partial coupling: uncoupled nodes have no WHX).
    # With one DSSAT column per node this is the node list itself.
    zone_ids = []
    for _node in CoupledNodes(mapping):
        _did = mapping['hncvdm'][_node][0]
        if _did not in zone_ids:
            zone_ids.append(_did)
    hnsdb_dict = mapping['hnsdb']
    top_sheet  = int(np.max(list(hnsdb_dict.keys())))   # highest PM node sheet
    olf_sheet  = top_sheet + 1                          # OLF surface sheet
    if other_fields not in ('as_written', 'as_read'):
        raise ValueError("other_fields must be 'as_written' or 'as_read'")

    def _fmt_f5(value):
        """Render a numeric value into a DSSAT F5.0-compatible 5-char field."""
        s = '{:5.3f}'.format(value)        # VWC in (0,1)  ->  '0.235'
        if len(s) > 5:                     # safety for unexpected magnitudes
            s = '{:5.2f}'.format(value)
        if len(s) > 5:
            s = '{:>5}'.format(round(value, 2))
        return s[-5:]

    def _f5_read(field):
        """Value a Fortran F5.0 edit descriptor reads from a field (blank -> 0)."""
        s = field.replace(' ', '')
        return float(s) if s else 0.0

    def _fmt_num5(value):
        """Shortest plain rendering of a number, right-justified in 5 columns."""
        s = '{:g}'.format(value)
        if len(s) > 5 or 'e' in s:
            s = '{:.1f}'.format(value)
        if len(s) > 5:
            s = '{:.0f}'.format(value)
        return s[-5:].rjust(5)

    written = {}
    report  = {}

    for dssat_id in zone_ids:                           # DSSAT zone / folder ID
        node = dssat_id                                 # label of the zone's control area

        # ── 1. Read the initial (first-row) nodal VWC from the day-0 FMB ──────
        nfmb_path = os.path.join(
            coupled_mod_hgs_dir,
            model_name + '_day' + str(day)
            + 'o.nodal_fluid_mass_balance.{}.dat'.format(node))
        with open(nfmb_path, 'r') as fh:
            flines = fh.readlines()

        vars_line = next(ln for ln in flines
                         if ln.strip().startswith('VARIABLES='))
        nfmb_vars = [c.replace('"', '').strip()
                     for c in vars_line.strip().split('=', 1)[1].split(',')]
        data_start = next(i + 1 for i, ln in enumerate(flines) if 'Zone T=' in ln)
        nfmb_df = pd.read_csv(nfmb_path, skiprows=data_start, names=nfmb_vars,
                              sep=r'\s+', engine='python', header=None)
        first_row = nfmb_df.iloc[0]                      # HGS t = 0 state

        # ── 2. Sheet-to-layer average VWC for every DSSAT layer ─────────────
        vwc_init = {}
        for L in ds_layers:
            top_sh = olf_sheet - L                       # top boundary sheet
            bot_sh = top_sheet - L                       # bottom boundary sheet
            v_top  = float(first_row['VWC{:02d}'.format(top_sh)])
            v_bot  = float(first_row['VWC{:02d}'.format(bot_sh)])
            vwc_init[L] = (v_top + v_bot) / 2.0

        # ── 3. Locate the node's .WHX (node root, else data sub-directory) ──
        cand_paths = [
            os.path.join(coupled_mod_dssat_dir, str(dssat_id), whx_filename),
            os.path.join(coupled_mod_dssat_dir, str(dssat_id), 'data', whx_filename),
        ]
        whx_path = next((p for p in cand_paths if os.path.isfile(p)), None)
        if whx_path is None:
            print('[SyncSH2O node={} dssat={}] WARNING: {} not found in {} — '
                  'skipped.'.format(node, dssat_id, whx_filename,
                                    ' or '.join(cand_paths)))
            continue

        # Preserve exact line terminators (CRLF / LF) by reading with newline=''.
        with open(whx_path, 'r', newline='') as fh:
            raw_lines = fh.readlines()

        # Find '*INITIAL CONDITIONS' section, then its '@C ... ICBL SH2O ...' header.
        ic_start = next((i for i, ln in enumerate(raw_lines)
                         if ln.upper().lstrip().startswith('*INITIAL CONDITION')),
                        None)
        if ic_start is None:
            print('[SyncSH2O node={} dssat={}] WARNING: no *INITIAL CONDITIONS '
                  'block in {} — skipped.'.format(node, dssat_id, whx_path))
            continue
        hdr_idx = next((i for i in range(ic_start + 1, len(raw_lines))
                        if raw_lines[i].upper().lstrip().startswith('@C')
                        and 'ICBL' in raw_lines[i].upper()
                        and 'SH2O' in raw_lines[i].upper()), None)
        if hdr_idx is None:
            print('[SyncSH2O node={} dssat={}] WARNING: ICBL/SH2O header not '
                  'found in {} — skipped.'.format(node, dssat_id, whx_path))
            continue

        # Collect the layer data lines (stop at blank / next section / next header).
        layer_idxs = []
        for i in range(hdr_idx + 1, len(raw_lines)):
            s = raw_lines[i].strip()
            if s == '' or s.startswith('*') or s.startswith('@') or s.startswith('!'):
                break
            layer_idxs.append(i)

        # ── Parse each IC layer line (other fields carried over unchanged) ──
        parsed = []                                      # (idx, L, ln_no, icbl, snh4, sno3, term)
        for k, idx in enumerate(layer_idxs):
            if k >= len(ds_layers):
                break                                    # extra IC layers: leave as-is
            L   = ds_layers[k]                           # Fortran 1-based layer number
            raw = raw_lines[idx]
            content = raw.rstrip('\r\n')
            term    = raw[len(content):]                 # original terminator
            toks    = content.split()
            if len(toks) < 3:
                continue                                 # malformed; skip safely
            if other_fields == 'as_read':
                # exactly what FORMAT (I3,F5.0,3(1X,F5.0)) reads from this line
                fixed = content.ljust(26)
                try:
                    ln_no = int(fixed[0:3])
                    icbl  = _f5_read(fixed[3:8])
                    snh4  = _fmt_num5(_f5_read(fixed[15:20]))
                    sno3  = _fmt_num5(_f5_read(fixed[21:26]))
                except ValueError:
                    print('[SyncSH2O dssat={}] WARNING: cannot parse IC line {} of '
                          '{} in fixed columns - left unchanged.'.format(
                              dssat_id, idx + 1, whx_path))
                    continue
            else:
                ln_no = int(float(toks[0]))              # level number (col 1-3)
                icbl  = float(toks[1])                   # ICBL depth   (col 4-8)
                snh4  = toks[3] if len(toks) > 3 else '-99'  # preserved verbatim
                sno3  = toks[4] if len(toks) > 4 else '-99'  # preserved verbatim
            parsed.append((idx, L, ln_no, icbl, snh4, sno3, term))

        # ── Layer thickness and profile storage (HGS vs DSSAT) ──────────────
        # DSSAT: DLAYR from the IC depths (ICBL, cm).  HGS: sheet elevations of
        # the mapping when available, so the HGS storage is the trapezoidal VWC
        # integral over the coupled depth; otherwise the DSSAT thicknesses.
        exact  = [vwc_init[p[1]] for p in parsed]
        dz_cm  = [p[3] - (parsed[i - 1][3] if i else 0.0) for i, p in enumerate(parsed)]
        dz_mm  = [d * 10.0 for d in dz_cm]
        hnsz   = mapping.get('hnsz')
        dz_hgs = dz_mm
        if hnsz is not None:
            try:
                dz_hgs = [(float(hnsz[olf_sheet - p[1]]) - float(hnsz[top_sheet - p[1]]))
                          * 1000.0 for p in parsed]
            except KeyError:
                dz_hgs = dz_mm
            if any(abs(a - b) > 0.01 for a, b in zip(dz_hgs, dz_mm)):
                print('[SyncSH2O dssat={}] WARNING: HGS layer thicknesses {} mm differ '
                      'from the DSSAT IC depths {} mm - storages are compared on '
                      'different geometries.'.format(
                          dssat_id, [round(d, 2) for d in dz_hgs],
                          [round(d, 2) for d in dz_mm]))
        hgs_storage = sum(v * d for v, d in zip(exact, dz_hgs))          # [mm]
        can_match = (len(parsed) == min(len(layer_idxs), len(ds_layers))
                     and all(d > 0 for d in dz_mm))
        if match_storage and not can_match:
            print('[SyncSH2O dssat={}] WARNING: IC layer depths of {} are not usable '
                  'for storage matching - layers rounded independently.'.format(
                      dssat_id, whx_path))
        if match_storage and can_match:
            sh2o_vals = _round_vwc_conserving_storage(exact, dz_mm, hgs_storage)
        else:
            sh2o_vals = [float(_fmt_f5(v)) for v in exact]

        # ── Rewrite each IC layer line, replacing SH2O, in strict FORMAT ────
        node_written = {}
        for (idx, L, ln_no, icbl, snh4, sno3, term), value in zip(parsed, sh2o_vals):
            sh2o = _fmt_f5(vwc_init[L]) if not (match_storage and can_match) \
                else _fmt_f5(value)                      # HGS-derived value

            # FORMAT (I3, F5.0, 3(1X, F5.0)) — single space = each 1X separator.
            new_content = '{:3d}{:5.0f} {} {:>5} {:>5}'.format(
                ln_no, icbl, sh2o, snh4, sno3)
            raw_lines[idx] = new_content + term
            node_written[L] = round(vwc_init[L], 4)

        with open(whx_path, 'w', newline='') as fh:
            fh.writelines(raw_lines)

        dssat_storage = sum(v * d for v, d in zip(sh2o_vals, dz_mm))     # [mm]
        written[dssat_id] = node_written
        report[dssat_id] = {
            'hgs_layer_vwc':    exact,
            'sh2o':             sh2o_vals,
            'dz_cm':            dz_cm,
            'hgs_storage_mm':   hgs_storage,
            'dssat_storage_mm': dssat_storage,
            'diff_mm':          hgs_storage - dssat_storage,
            'hgs_time_d':       float(first_row.iloc[0]),
            'whx_path':         whx_path,
        }
        _dbg('[SyncSH2O node={} dssat={}] {} <- HGS day{} VWC  SH2O={}'.format(
            node, dssat_id, os.path.basename(whx_path), day,
            {L: '{:.3f}'.format(v) for L, v in node_written.items()}))

    if return_report:
        return written, report
    return written

def GenerateNodalFluxTimeValueTableDSSATET(mapping, day, coupled_mod_hgs_dir,
                                           coupled_mod_dssat_dir, first_day=False,
                                           et_duration_h=1):
    """Build the daily ET nodal-flux file (nflux.txt) that drives DSSAT ET as HGS sinks.

    Parameters
    ----------
    mapping         : dict  — mapping dictionary from ExposeMappingVariables
    day             : int   — simulation day (used to look up today's DSSAT ET row)
    coupled_mod_hgs_dir   : str — path to HGS output/input directory
    coupled_mod_dssat_dir : str — path to DSSAT models root directory
    first_day       : bool  — unused legacy flag (default False)
    et_duration_h   : float — duration over which the flux is applied [hours].
                              Default = 1 (original 1-hour burst).  Set to 24 to
                              distribute ET uniformly over the full day, which
                              reduces the 24× intensity spike and the resulting
                              capillary-recovery artefact in the Richards equation.
                              Must match the grok time-file-table end time:
                                et_duration_h=1  → end time = 0.0416664 d
                                et_duration_h=24 → end time = 1.0 d
                              Use ModelPrep.CreateETNodalFluxBlock(et_duration_h=...)
                              to keep the grok file consistent.

    Spatial mapping (FIX-10 — CVFE 50/50 split)
    --------------------------------------------
    DSSAT layer L spans from HGS sheet (14-L) [top] to sheet (13-L) [bottom]:

        L=1  → sheets 13 (top) – 12 (bottom)    HGS element 12
        L=2  → sheets 12 (top) – 11 (bottom)    HGS element 11
        ...
        L=9  → sheets  5 (top) –  4 (bottom)    HGS element  4

    In DSSAT, SWDELTX(L) + SWDELTU(L) represents ET extracted *uniformly from the
    full volume* of layer L [mm/d].  In HGS CVFE, a distributed volumetric source
    in element L is lumped equally to the two bounding nodes (standard 1-D linear
    basis function assembly):

        node at top boundary (sheet 14-L)    receives  50 % of ET_L
        node at bottom boundary (sheet 13-L) receives  50 % of ET_L

    mapping['hnsdb'][sheet] = dslay_below = the DSSAT layer whose TOP is at `sheet`.
    Therefore dslay_above = dslay_below − 1 = the DSSAT layer whose BOTTOM is at
    `sheet` (0 means above the coupled zone, 10 means below it — both contribute 0).

    Per-sheet allocation (node area a_i; 9 nodes per sheet; Σa_i = AREA_M2):

        sheet 13:  val_i = 0.5 × ET_L1 × factor × a_i           (L1 top only)
        sheet 12:  val_i = 0.5 × (ET_L1 + ET_L2) × factor × a_i (L1 bottom + L2 top)
        sheet 11:  val_i = 0.5 × (ET_L2 + ET_L3) × factor × a_i
        ...
        sheet  5:  val_i = 0.5 × (ET_L8 + ET_L9) × factor × a_i
        sheet  4:  val_i = 0.5 × ET_L9 × factor × a_i            (L9 bottom only)

    where  factor = (24 / et_duration_h) / 1000
           [h/d per hour-window] / [mm→m]

    Unit check for one node (area a_i m²):
        val_i [m³/d] × (et_duration_h/24) [d] = ET_L [mm] × 0.5 × a_i [m²] / 1000
        Summing both boundary nodes of layer L:
            total volume = ET_L [mm] × a_i [m²] / 1000  ✓  (mass conserved per node)
    """
    # ── node/sheet geometry ───────────────────────────────────────────────────
    # CRITICAL: nflux.txt is written sheet-major then node-minor and HGS applies
    # the values to the 'coupled_section' node set in ASCENDING NUMERIC node
    # number order.  Node ids are strings, so sort them by key=int (numeric)
    # NOT lexicographically ('1','10','2',...) — otherwise ET sinks land on the
    # wrong nodes for any node id >= 10 and the spatial pattern is scrambled.
    # Partial coupling: only DSSAT nodes are in the 'coupled_section' node set
    # (CreateETNodalFluxBlock node_list_file = CouplingModes.WriteCoupledNodeList,
    # sheet-major / node-minor = ascending global node number), so iterate the
    # same subset here.  Legacy mappings -> all nodes, unchanged.
    sheets_list = sorted(mapping['hnsdb'].keys())
    nodes_list  = CoupledNodes(mapping)
    num_nodes   = len(sheets_list) * len(nodes_list)

    # ── read DSSAT ET for this day ────────────────────────────────────────────
    # SWDELTXmm = root-water uptake [mm/d per layer]
    # SWDELTUmm = soil evaporation  [mm/d per layer]
    # Both negative in DSSAT convention (water lost from soil); we take the
    # absolute values via straight summation because they are already negative
    # and HGS sinks are also negative (extraction = negative flux nodal).
    vals_dict = {}
    model_ids_list = list(mapping['dm_area_shp'].keys())
    headers = ['day'] + [str(n) for n in np.arange(1, 21)]

    for id in model_ids_list:
        vals_dict[id] = {}
        data_path = os.path.join(coupled_mod_dssat_dir, str(id), 'data')
        rwu_df    = pd.read_csv(os.path.join(data_path, 'SWDELTXmm.txt'),
                                names=headers, sep=r'\s+')
        uptake_df = pd.read_csv(os.path.join(data_path, 'SWDELTUmm.txt'),
                                names=headers, sep=r'\s+')
        for layer in mapping['dlhl'].keys():
            # Total ET for this layer today [mm/d] (sum of root uptake + soil evap)
            # Values in DSSAT files are already negative; sum gives total extraction.
            # Use each DataFrame's own day-column for row selection to avoid
            # cross-frame index alignment issues.
            vals_dict[id][layer] = (
                uptake_df.loc[uptake_df['day'] == day, str(layer)].values[0]
                + rwu_df.loc[rwu_df['day'] == day, str(layer)].values[0]
            )

    # ── rate factor: converts mm/d → m³/d for the chosen application window ──
    # val [m³/d] applied for (et_duration_h/24) d  →  total vol = ET_mm × area / 1000
    rate_factor = (24.0 / et_duration_h) / 1000.0   # [d⁻¹ per (mm × m²)]

    # ── build nodal flux list ─────────────────────────────────────────────────
    vals_list = []
    for sheet in sheets_list:
        for node in nodes_list:
            id   = mapping['hncvdm'][node][0]
            area = mapping['hncvdm'][node][1]   # nodal control-volume area [m²]

            # FIX-10: CVFE 50/50 spatial split
            # dslay_below = layer whose TOP is at this sheet (hnsdb definition)
            # dslay_above = layer whose BOTTOM is at this sheet
            # Values outside [1..9] (0 = above surface, 10 = below coupled zone)
            # contribute 0 — no extraction from outside the coupled zone.
            dslay_below = mapping['hnsdb'][sheet]          # layer below this sheet
            dslay_above = dslay_below - 1                  # layer above this sheet

            et_below = vals_dict[id][dslay_below] if 1 <= dslay_below <= 9 else 0.0
            et_above = vals_dict[id][dslay_above] if 1 <= dslay_above <= 9 else 0.0

            # 50 % from the layer below (top-half of that layer's CV at this node),
            # 50 % from the layer above (bottom-half of that layer's CV at this node).
            # Negative sign convention: ET_L < 0 (extraction), so val < 0 (sink).
            val = 0.5 * (et_below + et_above) * rate_factor * area
            vals_list.append(val)
    ## Write out file
    # nflux file path
    
    nflux_path = os.path.join(coupled_mod_hgs_dir,'nflux.txt')
    arch_nflux_path = os.path.join(coupled_mod_hgs_dir,str(day)+'nflux.txt')
    # Write vals from val list
    with open(nflux_path,'w') as file:
        file.write(str(num_nodes) + '\n')
        for val in vals_list:
            file.write(str(val) + '\n')
    with open(arch_nflux_path,'w') as file:
        file.write(str(num_nodes) + '\n')
        for val in vals_list:
            file.write(str(val) + '\n')


def _read_daily_leach(coupled_mod_dssat_dir, dssat_id, day):
    """Return TLeachD [kg N/ha/d] for `day` from the Fortran NLEACHkgha.txt export.

    NLEACHkgha.txt is written once per day by SOILNI.for via
    HGS_output.for::write_scalar_to_file, one line per day:
        <day_counter>  <TLeachD>
    TLeachD = NDOWN(NLAYR) = mineral-N leached out of the bottom DSSAT layer.
    """
    path = os.path.join(coupled_mod_dssat_dir, str(dssat_id), 'data', 'NLEACHkgha.txt')
    df = pd.read_csv(path, names=['day', 'tleachd'], sep=r'\s+')
    row = df.loc[df['day'] == day, 'tleachd']
    if row.empty:
        raise ValueError(
            '[NO3Leach] no NLEACHkgha.txt row for day {} in {}'.format(day, path))
    return float(row.values[0])


def GenerateDSSATDailyNO3LeachFlux(mapping, day, coupled_mod_hgs_dir,
                                   coupled_mod_dssat_dir, first_day=False,
                                   leach_duration_h=24, return_nodal=False):
    """Map DSSAT bottom-of-root-zone NO3-N leaching to an HGS solute mass-flux BC.

    Structural clone of GenerateNodalFluxTimeValueTableDSSATET, but a positive
    solute mass source (not an ET water sink).  Reads per-node daily leached NO3
    [kg N/ha/d] (TLeachD) from the Fortran export NLEACHkgha.txt, converts to a
    per-node mass rate [kg N/d] over the nodal control-volume footprint, and
    writes a node-major flux file (nleach.txt live + {day}nleach.txt archive)
    applied at the BOTTOM coupled sheet — the top of the HGS-owned transport zone
    (disjoint-domain hand-off: DSSAT owns 0-1.5 m chemistry, HGS transports below).

    Unit chain (design II.2, 1 kg/ha = 1e-4 kg/m2):
        mdot_i = TLeachD_i * (A_i / 1e4) * (24 / leach_duration_h)   [kg N/d]
    so that  mdot_i * (leach_duration_h / 24) [d] = TLeachD_i * A_i / 1e4 [kg N],
    i.e. the daily leached mass is conserved over the application window.

    Values are written for the bottom-sheet node set only (the node set the paired
    ModelPrep.CreateNO3LeachBC creates), in ascending numeric node order — matching
    the ordering HGS uses when it applies the BC.

    Route A (active): the grok delivers the mass with a single
    'specified uniform mass flux' block (ModelPrep.CreateNO3LeachMassFluxBC), so
    the RETURN VALUE (total mass rate, sum of the per-node rates [kg N/d]) is
    what the controller patches into the day-grok.  HGS distributes the total
    over the sheet nodes by projected CV area, which reproduces the per-node
    rates exactly when TLeachD is uniform across zones.  The nodal file
    {day}nleach.txt is still written as the conserved per-day mass accounting
    record (used by the diagnostics for the strict DSSAT<->HGS mass audit).

    On first_day=True (HGS day 0: no DSSAT exports yet) zero rates are written
    and 0.0 is returned.

    Returns
    -------
    float — total NO3-N mass rate over all bottom-sheet nodes [kg N/d]
    If return_nodal=True: (total, {node(str): mdot_i [kg N/d]}) — the per-node
    rates in nodes_list order, for the spatially resolved per-node BC
    (ModelPrep.CreateNO3LeachNodalMassFluxBC, multi-treatment runs).
    """
    nodes_list  = CoupledNodes(mapping)               # DSSAT nodes only (partial coupling)
    bot_sheet   = min(mapping['hnsdb'].keys())        # lowest coupled sheet
    rate_factor = 24.0 / leach_duration_h             # spread over application window

    vals_list = []
    for node in nodes_list:
        dssat_id = mapping['hncvdm'][node][0]
        area_m2  = mapping['hncvdm'][node][1]
        if first_day:
            vals_list.append(0.0)
            continue
        tleachd  = _read_daily_leach(coupled_mod_dssat_dir, dssat_id, day)  # kg N/ha/d
        mdot     = tleachd * (area_m2 / 1.0e4) * rate_factor               # kg N/d
        vals_list.append(mdot)
        _dbg('[NO3Leach node={} dssat={} sheet={}] TLeachD={:.6g} kgN/ha/d '
             '-> mdot={:.6g} kgN/d (A={:.4g} m2)'.format(
                 node, dssat_id, bot_sheet, tleachd, mdot, area_m2))

    num_nodes   = len(vals_list)
    nleach_path = os.path.join(coupled_mod_hgs_dir, 'nleach.txt')
    arch_path   = os.path.join(coupled_mod_hgs_dir, str(day) + 'nleach.txt')
    for path in (nleach_path, arch_path):
        with open(path, 'w') as file:
            file.write(str(num_nodes) + '\n')
            for val in vals_list:
                file.write(str(val) + '\n')
    total = float(sum(vals_list))
    if return_nodal:
        return total, dict(zip(nodes_list, vals_list))
    return total


def _read_daily_drain(coupled_mod_dssat_dir, dssat_id, day):
    """Return DRAIN [mm/d] for `day` from the Fortran DRAINmm.txt export
    (DRAIN = DRN(NLAYR)*10 = drainage water leaving the bottom DSSAT layer)."""
    path = os.path.join(coupled_mod_dssat_dir, str(dssat_id), 'data', 'DRAINmm.txt')
    df = pd.read_csv(path, names=['day', 'drain'], sep=r'\s+')
    row = df.loc[df['day'] == day, 'drain']
    if row.empty:
        raise ValueError(
            '[NO3Leach] no DRAINmm.txt row for day {} in {}'.format(day, path))
    return float(row.values[0])


def ComputeDSSATDailyNO3LeachConc(mapping, day, coupled_mod_dssat_dir,
                                  min_drain_mm=1.0e-6):
    """Flux-averaged NO3-N leachate concentration [mg N/L] for the HGS
    specified-concentration BC at the bottom coupled sheet (route B).

        C(day) = 100 * TLeachD(day) / DRAIN(day)          [mg N/L]
            TLeachD [kg N/ha/d]  (NLEACHkgha.txt)
            DRAIN   [mm/d]       (DRAINmm.txt, = DRN(NLAYR)*10)

    Unit check: TLeachD kg/ha = TLeachD*100 mg/m2; DRAIN mm = DRAIN L/m2;
                C = (TLeachD*100)/DRAIN mg/L.

    On no-/near-zero-drainage days (DRAIN <= min_drain_mm) there is no water to
    carry solute, so the concentration is 0.0 (the daily leached mass is then
    also ~0, so no mass is lost by this convention).  Concentration is intensive,
    so for the 1-D single-zone model it applies uniformly to the bottom-sheet
    nodes (nodal areas cancel); this returns the concentration of the zone that
    owns the coupled column.
    """
    dssat_id = sorted({v[0] for v in mapping['hncvdm'].values()}, key=int)[0]
    tleachd = _read_daily_leach(coupled_mod_dssat_dir, dssat_id, day)  # kg N/ha/d
    drain   = _read_daily_drain(coupled_mod_dssat_dir, dssat_id, day)  # mm/d
    conc = 0.0 if drain <= min_drain_mm else 100.0 * tleachd / drain
    _dbg('[NO3LeachConc day={} dssat={}] TLeachD={:.6g} kgN/ha/d  '
         'DRAIN={:.6g} mm/d  -> C={:.6g} mgN/L'.format(
             day, dssat_id, tleachd, drain, conc))
    return conc


def ReadHGSNodalConcentration(model_name, day, coupled_mod_hgs_dir, species='NO3'):
    """Read the end-of-day HGS nodal concentration field from the binary restart
    snapshot ``{model_name}_day{day}o.conc_pm.{species}.0001`` (Objective-3
    fallback: the NO3 mass-balance .dat files are whole-domain only, but phgs
    already writes the full nodal field every day — no hsplot pass needed).

    File layout (Fortran unformatted sequential, little-endian; verified against
    the observation-well concentration profile of the same day):
        record 1: CHARACTER(80)  — timestamp / HGS version tag
        record 2: REAL(8) × n_pm_nodes — concentration [kg m-3], node order =
                  global PM node numbering (node3d = (sheet-1)*n2d + node2d)

    Returns
    -------
    np.ndarray (n_pm_nodes,) — concentration [kg N m-3]; index i = node i+1.
    """
    import struct
    path = os.path.join(coupled_mod_hgs_dir,
                        '{0}_day{1}o.conc_pm.{2}.0001'.format(model_name, day, species))
    with open(path, 'rb') as fh:
        raw = fh.read()
    off = 0
    arrays = []
    while off + 8 <= len(raw):
        n = struct.unpack_from('<i', raw, off)[0]
        payload = raw[off + 4: off + 4 + n]
        off += 8 + n
        if n >= 8 and n % 8 == 0 and n > 80:
            arrays.append(np.frombuffer(payload, '<f8'))
    if not arrays:
        raise ValueError('[NO3Conc] no float64 data record in {}'.format(path))
    return arrays[-1]


def ComputeDSSATDailyNO3ReturnMass(mapping, day, model_name, coupled_mod_hgs_dir,
                                   coupled_mod_dssat_dir, species='NO3'):
    """PROTOTYPE — upward (HGS -> DSSAT) NO3 mass across the 1.5 m coupling
    plane, closing the nitrate loop on upwelling days.

    The route-A hand-off only moves mass downward (DSSAT TLeachD -> HGS uniform
    mass flux).  On days when the plane water flux is upward (negative DRN
    bottom), nitrate below the plane should re-enter the DSSAT root zone.  The
    whole-domain mass-balance .NO3.dat files cannot resolve this, so the mass is
    reconstructed per nodal control volume:

        m_up_i [kg N] = max(-DRN_bot_i, 0)/100 [m] * A_i [m2] * C_i [kg N m-3]

    where DRN_bot_i is the signed plane flux the DRN generator handed to DSSAT
    (DRN_nodal_{day}.inp slot n_layers+1, cm, downward +) and C_i is the
    end-of-day HGS concentration at the plane node of CV i
    (ReadHGSNodalConcentration; node3d = (bot_sheet-1)*n2d + node2d).

    Per DSSAT zone the nodal masses are area-aggregated and expressed in
    kg N/ha over the zone footprint, then written to
    ``{zone}/data/NO3UPkgha_{day}.inp`` (one value) — the file a future
    SOILNI.for coupling hook would add to the bottom-layer NO3 pool.

    Returns
    -------
    dict {dssat_id: mass_kg_ha} — upward NO3-N return per zone [kg N/ha/d].
    """
    bot_sheet = min(mapping['hnsdb'].keys())
    n_layers  = len(mapping['dlhl'])
    n2d       = len(mapping['hncvdm'])
    conc = ReadHGSNodalConcentration(model_name, day, coupled_mod_hgs_dir,
                                     species=species)
    zone_mass_kg = {}
    zone_area_m2 = {}
    for node in CoupledNodes(mapping):               # DSSAT nodes only (partial coupling)
        dssat_id, area_m2 = mapping['hncvdm'][node]
        inp = os.path.join(coupled_mod_dssat_dir, str(dssat_id), 'data',
                           'DRN_nodal_{}.inp'.format(day))
        if not os.path.isfile(inp):
            continue
        with open(inp) as fh:
            vals = [float(x) for x in fh.read().split()]
        drn_bot_cm = vals[n_layers]                      # signed, downward +
        node3d = (bot_sheet - 1) * n2d + int(node)
        c_kgm3 = max(float(conc[node3d - 1]), 0.0)       # clip numeric noise
        m_up = max(-drn_bot_cm, 0.0) / 100.0 * area_m2 * c_kgm3   # kg N
        zone_mass_kg[dssat_id] = zone_mass_kg.get(dssat_id, 0.0) + m_up
        zone_area_m2[dssat_id] = zone_area_m2.get(dssat_id, 0.0) + area_m2
        _dbg('[NO3Return node={} dssat={}] DRN_bot={:.4g} cm  C={:.4g} kg/m3 '
             '-> m_up={:.4g} kg N'.format(node, dssat_id, drn_bot_cm, c_kgm3, m_up))
    out = {}
    for dssat_id, m_kg in zone_mass_kg.items():
        kg_ha = m_kg / zone_area_m2[dssat_id] * 1.0e4
        out[dssat_id] = kg_ha
        path = os.path.join(coupled_mod_dssat_dir, str(dssat_id), 'data',
                            'NO3UPkgha_{}.inp'.format(day))
        with open(path, 'w') as fh:
            fh.write('{:.10g}\n'.format(kg_ha))
    return out


def _read_whx_sdate(irrig_source):
    """Return the DSSAT simulation start date SDATE [YYDDD int] from the
    *SIMULATION CONTROLS section of a FileX, or None if not found."""
    with open(irrig_source) as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        if '@N GENERAL' in line and 'SDATE' in line and i + 1 < len(lines):
            parts = lines[i + 1].split()
            for p in parts:
                if p.isdigit() and len(p) == 5:
                    return int(p)
    return None


def _yyddd_to_ordinal(yyddd):
    """Convert a DSSAT YYDDD date (e.g. 75150) to a comparable ordinal day count.
    Handles the 2-digit year window DSSAT uses (00-30 -> 2000s, else 1900s)."""
    yy = yyddd // 1000
    doy = yyddd % 1000
    year = 2000 + yy if yy <= 30 else 1900 + yy
    return year * 366 + doy   # monotonic; adequate for day-difference indexing


def _read_whx_treatment_irrig_level(irrig_source, treatment):
    """Return the irrigation management level (MI factor) used by `treatment` in
    the *TREATMENTS table of a FileX, or None if the treatment is not found.

    The *IRRIGATION @I IDATE schedule rows are keyed by this LEVEL, not by the
    treatment number.  A returned value of 0 means the treatment applies no
    irrigation (rain-fed).
    """
    with open(irrig_source) as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        st = line.strip()
        if st.startswith('@N') and 'TNAME' in st:
            toks = st.split()
            tname_idx = next(k for k, t in enumerate(toks) if t.startswith('TNAME'))
            factor_names = toks[tname_idx + 1:]
            if 'MI' not in factor_names:
                return None
            mi_idx = factor_names.index('MI')
            for row in lines[i + 1:]:
                rst = row.strip()
                if rst == '' or rst[0] in ('*', '@', '>'):
                    break
                rtoks = rst.split()
                if not rtoks or not rtoks[0].isdigit():
                    break
                if int(rtoks[0]) == int(treatment):
                    levels = rtoks[-len(factor_names):]
                    try:
                        return int(levels[mi_idx])
                    except (ValueError, IndexError):
                        return None
            return None
    return None


def BuildIrrigationSchedule(irrig_source, n_days, day0_yyddd=None, treatment=1):
    """Parse the WHX *IRRIGATION schedule and map it onto the coupled-run day
    index (day 0 = simulation start).  Returns {day_index: irval_mm} summed per
    day (full IRVAL, no efficiency scaling per the confirmed design).

    Parameters
    ----------
    irrig_source : str  — path to the WHX FileX (or a separate same-format file)
    n_days       : int  — number of coupled days (0..n_days); events outside are dropped
    day0_yyddd   : int  — YYDDD of coupled day 0; if None, read SDATE from irrig_source
    treatment    : int  — FileX treatment/level column to select (default 1)
    """
    if day0_yyddd is None:
        day0_yyddd = _read_whx_sdate(irrig_source)
    if day0_yyddd is None:
        raise ValueError('[Irrig] could not determine day-0 date (SDATE); '
                         'pass day0_yyddd explicitly.')
    ord0 = _yyddd_to_ordinal(day0_yyddd)

    # The @I IDATE rows are keyed by irrigation LEVEL (the MI factor in
    # *TREATMENTS), not by the treatment number.  Resolve the treatment's level.
    level = _read_whx_treatment_irrig_level(irrig_source, treatment)
    if level is None:
        raise ValueError('[Irrig] treatment {} not found in *TREATMENTS of {}'.format(
            treatment, os.path.basename(irrig_source)))
    if level == 0:
        _dbg('[Irrig] treatment {} is rain-fed (MI level 0); no irrigation.'.format(
            treatment))
        return {}

    sched = {}
    in_sched = False
    with open(irrig_source) as f:
        for line in f:
            st = line.strip()
            if st.startswith('@I IDATE'):
                in_sched = True
                continue
            if in_sched:
                if st == '' or st.startswith('*') or st.startswith('@'):
                    in_sched = False
                    continue
                parts = st.split()
                # rows: <lvl> <IDATE_YYDDD> <IROP> <IRVAL_mm>
                if len(parts) >= 4 and parts[0].isdigit() and int(parts[0]) == level:
                    try:
                        idate = int(parts[1]); irval = float(parts[3])
                    except ValueError:
                        continue
                    d = _yyddd_to_ordinal(idate) - ord0
                    if 0 <= d <= n_days:
                        sched[d] = sched.get(d, 0.0) + irval
    _dbg('[Irrig] schedule ({} events) from {}: {}'.format(
        len(sched), os.path.basename(irrig_source), sched))
    return sched


def GenerateDailyIrrigationSource(mapping, day, irrig_by_day, coupled_mod_hgs_dir,
                                  top_sheet=None, irrig_duration_h=24,
                                  irrig_nodes=None):
    """Write {day}irrig.txt: the positive nodal fluid-source rates [m3/d] that
    inject today's irrigation directly into the top coupled soil sheet
    (subsurface, ponding-free — the confirmed placement).

        val_i = (IRVAL_mm / 1000) * A_i * (24 / irrig_duration_h)   [m3/d]

    applied over [0, irrig_duration_h/24] d so that
        val_i * (irrig_duration_h/24) [d] = IRVAL_mm/1000 * A_i [m3]  (full depth).

    irrig_by_day comes from BuildIrrigationSchedule (static, from the WHX FileX).
    Node ordering = ascending numeric node id on `top_sheet` (default = highest
    coupled sheet), matching the order HGS applies the BC.  A zero-source file is
    still written on non-irrigation days so the grok reference always resolves.

    irrig_nodes : optional set of HGS node ids (str or int) that receive
    irrigation; nodes not in the set get a 0.0 source (rain-fed treatments in a
    mixed-treatment field).  None (default) = all nodes irrigated.
    Nodes without a DSSAT column (partial coupling, dssat_id blank) always get
    0.0 — irrigation is a DSSAT management input.  The file still lists EVERY
    top-sheet node because CreateIrrigationBC selects the whole sheet.
    """
    if top_sheet is None:
        top_sheet = max(mapping['hnsdb'].keys())
    nodes_list  = sorted(mapping['hncvdm'].keys(), key=int)
    coupled     = set(CoupledNodes(mapping))
    irval_mm    = float(irrig_by_day.get(day, 0.0))
    rate_factor = (24.0 / irrig_duration_h) / 1000.0   # (mm->m) over the window
    if irrig_nodes is not None:
        irrig_nodes = {str(n) for n in irrig_nodes}

    vals_list = []
    for node in nodes_list:
        if str(node) not in coupled:
            vals_list.append(0.0)
            continue
        if irrig_nodes is not None and str(node) not in irrig_nodes:
            vals_list.append(0.0)
            continue
        area_m2 = mapping['hncvdm'][node][1]
        vals_list.append(irval_mm * rate_factor * area_m2)   # m3/d, positive source

    num_nodes  = len(vals_list)
    live_path  = os.path.join(coupled_mod_hgs_dir, 'irrig.txt')
    arch_path  = os.path.join(coupled_mod_hgs_dir, str(day) + 'irrig.txt')
    for path in (live_path, arch_path):
        with open(path, 'w') as file:
            file.write(str(num_nodes) + '\n')
            for val in vals_list:
                file.write(str(val) + '\n')
    _dbg('[Irrig day={} sheet={}] IRVAL={:.4g} mm -> {} nodal sources '
         '(sum={:.4g} m3/d)'.format(day, top_sheet, irval_mm, num_nodes,
                                    sum(vals_list)))


def GenerateDSSATDailyDRNHGSNodalFlux(mapping, day, model_name,
                                       coupled_mod_hgs_dir, coupled_mod_dssat_dir,
                                       et_duration_h=1):
    """Generate daily DRN files from per-node HGS nodal fluid mass balance.

    Replicates the Vol-cascade logic of GenerateDSSATDailyDRNHGSVWCDiff but
    reads one nodal_fluid_mass_balance.{node}.dat file per HGS node instead of
    the single global fluid_mass_balance.1.dat.  Writes one DRN_nodal{day}.inp
    to each corresponding DSSAT node folder.

    3-D / Multi-node spatial structure
    -----------------------------------
    For the FSM model (2 m × 2 m lysimeter, 3×3 = 9 nodes):

        HGS node  DSSAT zone  Nodal area (m²)
        ─────────────────────────────────────
           1  →      1           0.25   (corner)
           2  →      2           0.50   (edge)
           3  →      3           0.25   (corner)
           4  →      4           0.50   (edge)
           5  →      5           1.00   (centre)
           6  →      6           0.50   (edge)
           7  →      7           0.25   (corner)
           8  →      8           0.50   (edge)
           9  →      9           0.25   (corner)
        ─────────────────────────────────────
                          Sum =  4.00   m²

    Node mapping is read from mapping['hncvdm']:
        hncvdm[node] = [dssat_zone_id, nodal_area_m2]

    14-sheet / Dual-node column mapping
    ------------------------------------
    Nodal FMB files track 14 sheets (vs 13 in the zone FMB) due to the HGS
    dual-node (OLF + PM) structure:

      Sheet 14  = OLF surface node   (precipitation / overland flow)
      Sheet 13  = OLF/PM interface   — surface inflow to DSSAT L1
      Sheet 12  = bottom of DSSAT L1 / top of DSSAT L2
      ...
      Sheet  4  = bottom of DSSAT L9 (NoCoup boundary)

    DSSAT-layer / HGS-element mapping (identical to zone FMB):
      hgs_el = 13 − L   for L = 1..9   (L=1 → 12, L=9 → 4)

    Column name differences vs zone FMB:
      Zone FMB               Nodal FMB
      ─────────────────────  ──────────────────────────────
      QV-{i:02d}         →   QVD-{i:02d}  (downward component)
      Vol{i:02d}         →   Volume{i:02d}
      (no VWC/Sat cols)       VWC{i:02d}, Sat{i:02d} (ignored)

    Spatial unification (cross-reference constraint)
    -------------------------------------------------
    Each nodal FMB file reports fluxes and volumes for that node's control
    volume only.  Dividing by the HGS-printed polygon control volume area
    (poly_area_hgs, read from the file header) converts m³ → cm depth, giving
    spatially unified DRN values comparable to the global FMB approach:

        DRN_node_i [cm/d] = raw_m3 / poly_area_hgs_i × 100

    For uniform soil conditions all nodes yield the same DRN values, satisfying:

        Σ_i (DRN_node_i × poly_area_hgs_i) = DRN_global × total_area   [cm·m²]

    FIX-11 ET bias correction (per node)
    -------------------------------------
    Identical in principle to GenerateDSSATDailyDRNHGSVWCDiff: the Volume
    column embeds the ET sink (Eq. 8-9 in the coupling reference), inflating
    raw DRN by |E_L|/10 cm (Eq. 10-11).  For each node the correction reads
    from that node's own DSSAT data folder (dssat/{dssat_id}/data/), ensuring
    the correction is spatially consistent with the ET that was applied to HGS
    at that specific node location:

        et_correction_cm[L] = (SWDELTXmm[day,L] + SWDELTUmm[day,L]) / 10  [cm, ≤0]
        DRN_corr(L+1) = DRN_raw(L+1) + et_correction_cm[L]                 (Eq. 12)

    Correction is applied for day >= 1 only.

    Parameters
    ----------
    mapping               : dict  mapping dictionary from ExposeMappingVariables
    day                   : int   simulation day index
    model_name            : str   HGS model prefix (e.g. 'lys_e_for_FSM')
    coupled_mod_hgs_dir   : str   path to HGS output directory
    coupled_mod_dssat_dir : str   path to DSSAT models root directory
    et_duration_h         : float ET application window [hours] (retained for
                                  API consistency; unused in Vol-cascade)

    Writes
    ------
    {dssat_data_dir}/DRN_nodal{day}.inp   (one per DSSAT node folder)
        10 float values [cm/d], space-separated, padded to 19 with zeros:
          DRN_HGS(1)     = surface inflow (sheet 13 QVD downward flux)
          DRN_HGS(2..10) = drainage at bottom of DSSAT layers 1..9
    """
    dl_dict   = mapping['dlhl']
    ds_layers = sorted(dl_dict.keys())                        # [1, 2, ..., 9]
    hnsdb_dict = mapping['hnsdb']
    top_sheet  = int(np.max(list(hnsdb_dict.keys())))         # = 13

    # ── Iterate over HGS nodes (from hncvdm) ─────────────────────────────────
    # hncvdm[node] = [dssat_zone_id, nodal_area_m2]
    # node     → used to build the nodal FMB file name
    # dssat_id → used to find DSSAT ET data and write DRN output
    # Sort node ids by ASCENDING NUMERIC node number (key=int), not lexicographic.
    nodes_list = CoupledNodes(mapping)              # DSSAT nodes only (partial coupling)

    for node in nodes_list:
        dssat_id = mapping['hncvdm'][node][0]   # DSSAT zone / folder ID

        # ── FIX-11: per-node ET bias correction ──────────────────────────────
        # Read from each node's own DSSAT folder so the correction is
        # spatially consistent with the ET applied to HGS at this node.
        et_correction_cm = {}   # {L: correction [cm, negative]}
        if day >= 1:
            _hdrs = ['day'] + [str(n) for n in range(1, 21)]
            _dp   = os.path.join(coupled_mod_dssat_dir, str(dssat_id), 'data')
            try:
                _rwu    = pd.read_csv(os.path.join(_dp, 'SWDELTXmm.txt'),
                                      names=_hdrs, sep=r'\s+')
                _uptake = pd.read_csv(os.path.join(_dp, 'SWDELTUmm.txt'),
                                      names=_hdrs, sep=r'\s+')
                for _L in ds_layers:
                    _rx = float(_rwu.loc[_rwu['day'] == day, str(_L)].values[0])
                    _ru = float(_uptake.loc[_uptake['day'] == day, str(_L)].values[0])
                    et_correction_cm[_L] = (_rx + _ru) / 10.0   # mm → cm, negative
            except (FileNotFoundError, IndexError, KeyError, OSError) as _e:
                print('[DRN_nodal day={} node={}] WARNING: DSSAT ET files '
                      'unavailable ({}) — FIX-11 skipped.'.format(day, node, _e))

        # ── 1.  Parse nodal fluid_mass_balance file ───────────────────────────
        # File: {model_name}_day{day}o.nodal_fluid_mass_balance.{node}.dat
        nfmb_path = os.path.join(
            coupled_mod_hgs_dir,
            model_name + '_day' + str(day) + 'o.nodal_fluid_mass_balance.{}.dat'.format(node))
        with open(nfmb_path, 'r') as fh:
            lines = fh.readlines()

        # ── Parse HGS-printed polygon control volume area ────────────────────
        # HGS writes "# Polygon control volume area: <value>" before VARIABLES.
        # This is the CVFE area of the single node selected by the grok polygon
        # (e.g. 0.25 m² for a corner, 0.50 m² for an edge, 1.00 m² for centre).
        # It is the authoritative normalisation area for depth conversions.
        poly_area_line = next(
            (ln for ln in lines if 'Polygon control volume area' in ln), None)
        if poly_area_line is None:
            raise RuntimeError(
                '[DRN_nodal] "Polygon control volume area" not found in {}.'
                ' Check HGS version / grok configuration.'.format(nfmb_path))
        poly_area_hgs = float(poly_area_line.split(':')[-1].strip())   # [m²]

        # ── Parse VARIABLES header (not at a fixed line index) ───────────────
        vars_line = next(ln for ln in lines if ln.strip().startswith('VARIABLES='))
        nfmb_vars = [c.replace('"', '').strip()
                     for c in vars_line.strip().split('=', 1)[1].split(',')]
        data_start = next(i + 1 for i, ln in enumerate(lines) if 'Zone T=' in ln)
        nfmb_df = pd.read_csv(
            nfmb_path, skiprows=data_start, names=nfmb_vars,
            sep=r'\s+', engine='python', header=None)
        nfmb_df['dt'] = nfmb_df['Time'].diff()
        nfmb_df.loc[nfmb_df.index[0], 'dt'] = nfmb_df['Time'].iloc[0]

        # ── 2.  Surface inflow  DRN_HGS(1) ───────────────────────────────────
        # QVD-13 = downward flux at the OLF/PM interface (sheet 13), equivalent
        # to QV-13 in the zone FMB.  Sign: negative = downward.
        # Negate → positive = water entering the PM domain.
        # Normalise by poly_area_hgs → converts m³/d to cm/d water depth.
        q_surface = (
            nfmb_df['QVD-{:02d}'.format(top_sheet)] * -1.0
            * nfmb_df['dt'] * 100.0 / poly_area_hgs
        ).sum()

        # ── 3.  Per-layer Vol-cascade ─────────────────────────────────────────
        drn_hgs = [q_surface]   # DRN_HGS(1); grows to 10 values
        q_in    = q_surface

        print('[DRN_nodal day={} node={} dssat={}]  '
              'poly_area={:.4f} m²  surface inflow = {:.6f} cm'.format(
                  day, node, dssat_id, poly_area_hgs, q_surface))
        print('  {:>5}  {:>6}  {:>14}  {:>14}  {:>10}  {:>10}  {:>14}'.format(
            'L', 'hgs_el', 'Vol_start(m3)', 'Vol_end(m3)',
            'dq(cm)', 'ET_corr(cm)', 'DRN_HGS(L+1)'))

        for L in ds_layers:
            # HGS element index for DSSAT layer L (same formula as zone FMB):
            #   hgs_el = 13 − L   (L=1 → 12, L=9 → 4)
            hgs_el  = top_sheet - L
            vol_col = 'Volume{:02d}'.format(hgs_el)   # nodal FMB column name

            vol_start = float(nfmb_df[vol_col].iloc[0])
            vol_end   = float(nfmb_df[vol_col].iloc[-1])

            # Net storage change of HGS element hgs_el over the day [m³]:
            #   Positive = element gained water; negative = element drained.
            delta_vol = vol_end - vol_start

            # Convert to equivalent water depth [cm], normalised by poly_area_hgs.
            # Layer thickness cancels (delta_VWC × DLAYR_m × 100 = delta_vol/area × 100).
            dq    = delta_vol / poly_area_hgs * 100.0

            # Mass-balance cascade (Eq. 7 in coupling reference):
            #   DRN_HGS(L+1) = DRN_HGS(L) − dq
            q_out = q_in - dq

            # FIX-11: remove ET inflation (Eq. 12).
            # Volume column embeds ET extraction → dq is inflated by |ET_L|/10 cm.
            # Adding the (negative) DSSAT ET correction restores the true drainage.
            et_corr = et_correction_cm.get(L, 0.0)   # cm, negative
            q_out  += et_corr

            drn_hgs.append(q_out)
            print('  {:>5}  {:>6}  {:>14.6e}  {:>14.6e}  {:>10.6f}  {:>10.6f}  {:>14.6f}'.format(
                L, hgs_el, vol_start, vol_end, dq, et_corr, q_out))
            q_in = q_out

        # drn_hgs holds 10 values: [DRN_HGS(1) .. DRN_HGS(10)]

        # ── 4.  Write DRN_nodal{day}.inp to this node's DSSAT folder ─────────
        node_data_path = os.path.join(coupled_mod_dssat_dir,
                                      r'{}\data'.format(dssat_id))
        drn_path = os.path.join(node_data_path, 'DRN_nodal{}.inp'.format(day))
        with open(drn_path, 'w') as fh:
            line = ''
            for val in drn_hgs:
                line += (f'{val:7.6f}' + '   ')
            for _ in range(9):   # pad to 19 total (Fortran reads only first 10)
                line += (' 0.000000' + '   ')
            fh.write(line)
        print('  -> written: {}'.format(drn_path))


def GenerateDSSATDailyDRNHGSNodalFlux2(mapping, day, model_name,
                                        coupled_mod_hgs_dir, coupled_mod_dssat_dir,
                                        et_duration_h=1):
    """Generate daily DRN files from per-node HGS nodal FMB via hybrid Vol-cascade.

    Hybrid approach
    ---------------
    DRN_HGS(1)  — OLF surface sheet exception
        Integrates the time-series of QV-{olf_sheet}, where
            olf_sheet = max(mapping['hnsdb'].keys()) + 1
        (e.g. sheet 14 for a 13-PM-sheet model, sheet 26 for a 25-PM-sheet model).
        The OLF surface sheet has no QVD component; only QV-{olf_sheet} is
        available.  QV-{olf_sheet} < 0 for downward flow (HGS Z+ convention);
        negate to get positive surface inflow.  Validated: matches QV-{top_sheet}
        of the global FMB exactly.

        IRRIGATION CREDIT (fix for the irrigation-attribution artifact):
        irrigation enters HGS as a nodal source at the top PM sheet (BC+{top_sheet}
        in the nodal FMB), i.e. INSIDE DSSAT layer 1 and invisible to
        QV-{olf_sheet}.  Without crediting it, the storage rise it causes is
        mis-booked as upward flux at every layer bottom.  Therefore:

            q_irrig    = Σ( BC+{top_sheet} · Δt ) · 100 / poly_area   [cm]
            DRN_HGS(1) = q_surface + q_irrig

        The rain (q_surface) and irrigation (q_irrig) components are written
        separately in slots 11 and 12 of the DRN file so DSSAT can book them
        as PRED / IRRD in SoilWatBal.OUT.

    DRN_HGS(L+1) for L = 1..N_layers  — VWC-based element-average cascade
        Uses the CVFE element-average VWC change for each DSSAT layer:

            dq_L = (dVWC_{olf_sheet-L} + dVWC_{top_sheet-L}) / 2
                   * th_dict[L] * 100                                [cm]
            DRN_HGS(L+1) = DRN_HGS(L) - dq_L

        where VWC{olf_sheet-L} and VWC{top_sheet-L} are the nodal VWC values at
        the top and bottom nodes of DSSAT layer L, and th_dict[L] is the layer
        thickness [m] read from the grok 'proportional sublayering' block.

        This is the standard CVFE element-average approximation:
            element_avg_VWC ≈ (VWC_top_node + VWC_bot_node) / 2
        which exactly reproduces the global FMB Vol-cascade for uniform
        conditions and gives the correct per-node answer for heterogeneous cases.

    Why NOT QVD-{i} alone
    ----------------------
    QVD-{i} captures only the downward Darcy flux component at the lower face
    of node i's CVFE control volume.  It misses the upward capillary flux
    component.  For a wetting-front scenario (dry soil receiving rain), the net
    flux at the DSSAT L1 bottom is UPWARD (capillary pull) = DRN_HGS(2) < 0.
    The VWC-based cascade correctly produces negative DRN values in such cases
    because the storage change naturally reflects the full capillary response.
    No max(0,...) or abs() filtering is applied anywhere; negative values are
    algebraically preserved throughout.

    Sheet / column mapping (derived dynamically from mapping['hnsdb'])
    -------------------------------------------------------------------
      top_sheet = max(mapping['hnsdb'].keys())    (highest PM sheet)
      olf_sheet = top_sheet + 1                   (OLF surface sheet)

      DSSAT L   top node sheet     bot node sheet    VWC columns
      ─────────────────────────────────────────────────────────────
         1      olf_sheet − 1      top_sheet − 1     VWC{top_sheet:02d}  VWC{top_sheet-1:02d}
         L      olf_sheet − L      top_sheet − L     VWC{olf_sheet-L:02d} VWC{top_sheet-L:02d}
         N      olf_sheet − N      top_sheet − N     VWC{olf_sheet-N:02d} VWC{top_sheet-N:02d}
      ─────────────────────────────────────────────────────────────

    Layer thicknesses (th_dict)
    ---------------------------
    Read from the grok file ('{model_name}_day{day}.grok' or '{model_name}.grok'
    in coupled_mod_hgs_dir).  The 'proportional sublayering' block lists all
    sublayer thicknesses [m] with the total count as the first value.  The first
    len(ds_layers) values are assigned to DSSAT layers 1..N.

    Validated against coupled_v5 DRN_0.inp (Day 0, Node 5, poly_area = 1.0 m²):
      DRN(1) = +0.103500 cm   diff = 0.00e+00  ✓
      DRN(2) = -0.085854 cm   diff = 4.6e-05   ✓ (< 4-decimal-place precision)
      DRN(3..10): match to within 4e-05 cm      ✓

    FIX-11 ET bias correction
    -------------------------
    The VWC change embeds the ET sink (same as Vol change in the global cascade).
    For day >= 1, the per-node ET correction is read from the node's own DSSAT
    folder and added to q_out (negative correction = reduces inflated DRN):

        et_correction_cm[L] = (SWDELTXmm[day,L] + SWDELTUmm[day,L]) / 10  [cm]
        DRN_corr(L+1) = DRN_raw(L+1) + et_correction_cm[L]

    Aggregation identity (spatial cross-check, printed as diagnostic)
    ------------------------------------------------------------------
    For uniform soil conditions:
        sum_i( DRN_nodal_i [cm] * poly_area_i [m2] ) == DRN_global [cm] * total_area

    Parameters
    ----------
    mapping               : dict  mapping dictionary from ExposeMappingVariables
    day                   : int   simulation day index
    model_name            : str   HGS model prefix  (e.g. 'lys_e_for_FSM')
    coupled_mod_hgs_dir   : str   path to HGS output directory
    coupled_mod_dssat_dir : str   path to DSSAT models root directory
    et_duration_h         : float retained for API consistency; unused here

    Writes
    ------
    {coupled_mod_dssat_dir}/{dssat_id}/data/DRN_nodal{day}.inp   (one per node)
        Slots 1-10 : cascade values [cm/d] (slot 1 = rain + irrigation inflow).
        Slot 11    : q_irrig  [cm]  (irrigation component, from BC+{top_sheet})
        Slot 12    : q_surface [cm] (rain/OLF component, from −QV-{olf_sheet})
        Slots 13-19: zero padding.
        Values may be negative (upward/capillary flux) and are preserved as-is.
    """
    dl_dict    = mapping['dlhl']
    ds_layers  = sorted(dl_dict.keys())                    # [1, 2, ..., N_layers]
    # Sort node ids by ASCENDING NUMERIC node number (key=int), not lexicographic.
    nodes_list = CoupledNodes(mapping)                     # DSSAT nodes only (partial coupling)
    hnsdb_dict = mapping['hnsdb']
    top_sheet  = int(np.max(list(hnsdb_dict.keys())))      # highest PM node sheet
    olf_sheet  = top_sheet + 1                             # OLF surface sheet

    # ── Layer thicknesses from grok 'proportional sublayering' block ──────────
    # Searches for '{model_name}_day{day}.grok' then '{model_name}.grok' in
    # coupled_mod_hgs_dir.  The block starts with a sublayer count followed by
    # one thickness [m] per line.  The first len(ds_layers) values map to
    # DSSAT layers 1..N (top to bottom), matching the HGS grid definition.
    th_dict = {}
    _grok_paths = [
        os.path.join(coupled_mod_hgs_dir, model_name + '_day' + str(day) + '.grok'),
        os.path.join(coupled_mod_hgs_dir, model_name + '_day0.grok'),
        os.path.join(coupled_mod_hgs_dir, model_name + '.grok'),
    ]
    for _gp in _grok_paths:
        if not os.path.isfile(_gp):
            continue
        try:
            with open(_gp, 'r') as _fh:
                _glines = _fh.readlines()
            _ps = [i for i, ln in enumerate(_glines)
                   if 'proportional sublayering' in ln.lower()]
            if _ps:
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
                # _vals[0] = total sublayer count; remaining = thicknesses [m]
                _thk = _vals[1:]
                if len(_thk) >= len(ds_layers):
                    th_dict = {L: _thk[L - 1] for L in ds_layers}
                    _dbg('[DRN_nodal2 day={}] th_dict from {}: {}'.format(
                        day, os.path.basename(_gp), th_dict))
                    break
        except (IOError, OSError) as _e:
            print('[DRN_nodal2 day={}] WARNING: grok read failed ({}): {}'.format(
                day, _gp, _e))
    if not th_dict:
        raise RuntimeError(
            '[DRN_nodal2 day={}] Could not read layer thicknesses from grok file. '
            'Tried: {}'.format(day, _grok_paths))

    agg_drn = None   # accumulate area-weighted DRN for aggregation check

    for node in nodes_list:
        dssat_id = mapping['hncvdm'][node][0]   # DSSAT zone / folder ID

        # ── FIX-11: per-node ET bias correction ──────────────────────────────
        # VWC change embeds ET extraction (same as Vol-cascade).  Read from each
        # node's own DSSAT folder so the correction is spatially consistent.
        et_correction_cm = {}
        if day >= 1:
            _hdrs = ['day'] + [str(n) for n in range(1, 21)]
            _dp   = os.path.join(coupled_mod_dssat_dir, str(dssat_id), 'data')
            try:
                _rwu    = pd.read_csv(os.path.join(_dp, 'SWDELTXmm.txt'),
                                      names=_hdrs, sep=r'\s+')
                _uptake = pd.read_csv(os.path.join(_dp, 'SWDELTUmm.txt'),
                                      names=_hdrs, sep=r'\s+')
                for _L in ds_layers:
                    _rx = float(_rwu.loc[_rwu['day'] == day, str(_L)].values[0])
                    _ru = float(_uptake.loc[_uptake['day'] == day, str(_L)].values[0])
                    et_correction_cm[_L] = (_rx + _ru) / 10.0   # mm → cm, negative
            except (FileNotFoundError, IndexError, KeyError, OSError) as _e:
                print('[DRN_nodal2 day={} node={}] WARNING: DSSAT ET files '
                      'unavailable ({}) — FIX-11 skipped.'.format(day, node, _e))

        # ── 1.  Parse nodal fluid mass balance file ───────────────────────────
        nfmb_path = os.path.join(
            coupled_mod_hgs_dir,
            model_name + '_day' + str(day) + 'o.nodal_fluid_mass_balance.{}.dat'.format(node))
        with open(nfmb_path, 'r') as fh:
            lines = fh.readlines()

        # Polygon control volume area (HGS-printed, authoritative for depth conversion)
        poly_area_line = next(
            (ln for ln in lines if 'Polygon control volume area' in ln), None)
        if poly_area_line is None:
            raise RuntimeError(
                '[DRN_nodal2] "Polygon control volume area" not found in {}.'
                .format(nfmb_path))
        poly_area_hgs = float(poly_area_line.split(':')[-1].strip())   # [m²]

        # VARIABLES header (not at a fixed line index in nodal FMB)
        vars_line = next(ln for ln in lines if ln.strip().startswith('VARIABLES='))
        nfmb_vars = [c.replace('"', '').strip()
                     for c in vars_line.strip().split('=', 1)[1].split(',')]
        data_start = next(i + 1 for i, ln in enumerate(lines) if 'Zone T=' in ln)
        nfmb_df = pd.read_csv(
            nfmb_path, skiprows=data_start, names=nfmb_vars,
            sep=r'\s+', engine='python', header=None)
        nfmb_df['dt'] = nfmb_df['Time'].diff()
        nfmb_df.loc[nfmb_df.index[0], 'dt'] = nfmb_df['Time'].iloc[0]

        # ── 2.  DRN_HGS(1): OLF surface sheet exception — surface inflow ─────
        # olf_sheet = top_sheet + 1 (the OLF dual-node surface, e.g. 14 for a
        # 13-PM-sheet model or 26 for a 25-PM-sheet model).  The OLF surface
        # sheet exposes only QV-{olf_sheet} (no QVD column).  Sign convention:
        # QV-{olf_sheet} < 0 for downward flow (HGS Z+ up); negate for inflow.
        q_surface = (
            nfmb_df['QV-{:02d}'.format(olf_sheet)] * -1.0
            * nfmb_df['dt'] * 100.0 / poly_area_hgs
        ).sum()

        # Irrigation nodal source at the top PM sheet (BC+{top_sheet}): enters
        # INSIDE DSSAT layer 1, so it must be credited to the top inflow or the
        # cascade mis-books it as upward flux at every layer bottom.
        _bc_col = 'BC+{:02d}'.format(top_sheet)
        if _bc_col in nfmb_df.columns:
            q_irrig = (
                nfmb_df[_bc_col] * nfmb_df['dt'] * 100.0 / poly_area_hgs
            ).sum()
        else:
            q_irrig = 0.0

        drn_hgs = [q_surface + q_irrig]   # grows to 10 values
        q_in    = drn_hgs[0]

        _dbg('[DRN_nodal2 day={} node={} dssat={}]  '
              'poly_area={:.4f} m2  DRN_HGS(1) = {:.6f} cm '
              '(rain {:.6f} + irrig {:.6f})'.format(
                  day, node, dssat_id, poly_area_hgs, q_in,
                  q_surface, q_irrig))
        _dbg('  {:>5}  {:>8}  {:>8}  {:>10}  {:>10}  {:>10}  {:>14}'.format(
            'L', 'top_sh', 'bot_sh', 'dVWC_top', 'dVWC_bot', 'ET_corr', 'DRN_HGS(L+1)'))

        # ── 3.  DRN_HGS(L+1): VWC-based element-average cascade ─────────────
        # For DSSAT layer L:
        #   top node = sheet (olf_sheet - L)   →  VWC{olf_sheet-L:02d}
        #   bot node = sheet (top_sheet - L)   →  VWC{top_sheet-L:02d}
        #   avg VWC change = (dVWC_top + dVWC_bot) / 2
        #   dq = avg_VWC_change * th_dict[L] * 100   [cm]  (th_dict from grok)
        #   DRN(L+1) = DRN(L) - dq   (cascade; negative dq = upward = valid)
        # Raw sign is preserved — NO max(0,...) or abs() filtering.
        for L in ds_layers:
            top_sh   = olf_sheet - L     # top boundary sheet of DSSAT layer L
            bot_sh   = top_sheet - L     # bottom boundary sheet of DSSAT layer L
            vwc_top  = 'VWC{:02d}'.format(top_sh)
            vwc_bot  = 'VWC{:02d}'.format(bot_sh)

            dvwc_top = float(nfmb_df[vwc_top].iloc[-1]) - float(nfmb_df[vwc_top].iloc[0])
            dvwc_bot = float(nfmb_df[vwc_bot].iloc[-1]) - float(nfmb_df[vwc_bot].iloc[0])

            avg_dvwc = (dvwc_top + dvwc_bot) / 2.0
            dq       = avg_dvwc * th_dict[L] * 100.0   # cm

            q_out = q_in - dq

            # FIX-11: remove ET inflation from VWC change
            et_corr = et_correction_cm.get(L, 0.0)
            q_out  += et_corr

            drn_hgs.append(q_out)
            _dbg('  {:>5}  {:>8}  {:>8}  {:>10.6f}  {:>10.6f}  {:>10.6f}  {:>14.6f}'.format(
                L, top_sh, bot_sh, dvwc_top, dvwc_bot, et_corr, q_out))
            q_in = q_out

        # drn_hgs holds 10 values: [DRN_HGS(1) .. DRN_HGS(10)]

        # Accumulate area-weighted sum for aggregation cross-check
        if agg_drn is None:
            agg_drn = [v * poly_area_hgs for v in drn_hgs]
        else:
            for k in range(len(drn_hgs)):
                agg_drn[k] += drn_hgs[k] * poly_area_hgs

        # ── 4.  Write DRN_nodal{day}.inp to this node's DSSAT folder ─────────
        node_data_path = os.path.join(coupled_mod_dssat_dir,
                                      r'{}\data'.format(dssat_id))
        drn_path = os.path.join(node_data_path, 'DRN_nodal_{}.inp'.format(day))
        with open(drn_path, 'w') as fh:
            line = ''
            for val in drn_hgs:
                line += (f'{val:7.4f}' + '   ')
            # slots 11-12: irrigation / rain components of DRN_HGS(1) [cm]
            line += (f'{q_irrig:7.4f}' + '   ')
            line += (f'{q_surface:7.4f}' + '   ')
            for _ in range(7):   # pad to 19 total
                line += (' 0.0000' + '   ')
            fh.write(line)
        _dbg('  -> written: {}'.format(drn_path))

    # ── 5.  Aggregation cross-check diagnostic ───────────────────────────────
    if agg_drn is not None:
        total_area = sum(mapping['hncvdm'][n][1] for n in nodes_list)
        _dbg('[DRN_nodal2 day={}] Aggregation cross-check  '
              '(total_area={:.4f} m2)'.format(day, total_area))
        _dbg('  {:>8}  {:>20}  {:>20}'.format(
            'DRN_HGS#', 'sum(DRN_i*A_i) [cm*m2]', 'sum/total_area [cm]'))
        for k, v in enumerate(agg_drn):
            _dbg('  {:>8}  {:>20.6e}  {:>20.6f}'.format(k + 1, v, v / total_area))


def GenerateDSSATDailyDRNHGSVWCDiff(mapping, day, model_name,
                                    coupled_mod_hgs_dir, coupled_mod_dssat_dir,
                                    et_duration_h=1):
    """Generate daily DRN file from HGS fluid mass balance using a Vol-cascade approach.

    Replicates the cascade logic of GenerateDSSATDailyDRNFromOWVWC but derives
    per-layer storage changes from the Vol{i} columns of the area fluid_mass_balance
    file instead of observation-well VWC files.

    Physics
    -------
    For each DSSAT layer L (1..9), the corresponding HGS FMB element is (13-L).
    The net water storage change over the day for that element is read directly
    from the Vol{13-L} column (units: m³):

        delta_vol_L = Vol{13-L}(last row) - Vol{13-L}(first row)   [m³]
        dq_L        = delta_vol_L / area × 100                      [cm]

    A per-layer mass-balance cascade then reconstructs the drainage flux at each
    DSSAT layer boundary:

        DRN_HGS(1)   = surface inflow = integral(-QV-{13} × dt) × 100 / area   [cm]
        DRN_HGS(L+1) = DRN_HGS(L) - dq_L

    This is the water-balance identity: drainage out of the bottom of layer L
    equals drainage in from the top minus the net storage change of that layer.

    Why NOT QV+{i} + QV-{i}
    ------------------------
    In HGS area FMB:
      QV+{i}  = upward  flux at the UPPER face of element i  (sheet i+1)
      QV-{i}  = downward flux at the LOWER face of element i  (sheet i)

    Their sum is the combined vertical flux through BOTH faces of element i.
    That is NOT the net storage change dVol_i/dt of the element, because:
      - QV-{i+1} (inflow to element i from above) is reported under element i+1,
        not element i; it does not appear in QV+{i} or QV-{i}.
      - Adding QV+{i} (upward ET/capillary at the upper face) to QV-{i} mixes
        two physically separate signals and can over- or under-estimate drainage
        by an order of magnitude (the same error that FIX-7 corrected in the
        face-flux approach).
    The authoritative storage change is Vol{i}(end) - Vol{i}(start), read
    directly from the Vol column.

    Layer / sheet mapping (consistent with diagnose_flux_loop.py)
    -------------------------------------------------------------
      DSSAT layer L  <->  HGS FMB element (13-L)
      Surface inflow    :  QV-{13}   (top of DSSAT layer 1)
      Bottom of layer L :  Vol{13-L} (storage element for layer L)

    Parameters
    ----------
    mapping               : dict   mapping dictionary from ExposeMappingVariables
    day                   : int    simulation day index
    model_name            : str    HGS model prefix (e.g. 'lys_e')
    coupled_mod_hgs_dir   : str    path to HGS output directory
    coupled_mod_dssat_dir : str    path to DSSAT models root directory

    Writes
    ------
    {dssat_data_dir}/DRN_{day}.inp
        10 float values [cm/d], space-separated, padded to 19 with zeros:
          DRN_HGS(1)    = surface inflow (sheet 13 flux)
          DRN_HGS(2..10)= drainage at bottom of DSSAT layers 1..9

    ET bias correction (FIX-11)
    ---------------------------
    The Vol column of the area FMB includes the ET sink:
        d(Vol_L)/dt = Q_in - Q_out - ET_L
    so delta_vol — and hence dq — embeds the ET extraction, inflating DRN_HGS(L+1)
    by ET_L/area×100 cm.  To remove this bias, the nflux values applied to the bottom-
    boundary sheet of layer L (sheet 13-L) are read from {day}nflux.txt, summed over
    the 9 nodes of that sheet, converted to a daily depth [cm], and added directly to
    q_out_measured (negative nflux → reduces DRN → removes double-counting):

        True DRN = Raw DRN + Σ_{9 nodes} nflux_at_sheet(13-L) × (et_duration_h/24) / area × 100

    Correction is applied for day >= 1 only (no ET on day 0).  Requires that
    {day}nflux.txt was written by GenerateNodalFluxTimeValueTableDSSATET with the
    same et_duration_h value.

    Parameters
    ----------
    et_duration_h : float  — ET application window [hours]; must match the value used
                             when GenerateNodalFluxTimeValueTableDSSATET wrote the
                             nflux file.  Default = 1 (original 1-hour burst).
    """
    dm_area_shp_dict = mapping['dm_area_shp']
    zones_list       = list(dm_area_shp_dict.keys())
    dl_dict          = mapping['dlhl']
    ds_layers        = sorted(dl_dict.keys())           # [1, 2, ..., 9]
    hnsdb_dict       = mapping['hnsdb']
    top_sheet        = int(np.max(list(hnsdb_dict.keys())))  # = 13

    # ── Total model area ──────────────────────────────────────────────────────
    # The global fluid_mass_balance.1.dat always covers the ENTIRE model domain,
    # so all flux/volume normalisation must use the TOTAL area — regardless of
    # how many DSSAT zones (zones_list) are defined.  For coupled_v5 (1 zone,
    # 4.0 m²) and coupled_FSM (9 zones, 0.25+0.5+…+0.25 = 4.0 m²) this sum
    # equals 4.0 m² and DRN output is identical.
    total_area = sum(v[0] for v in dm_area_shp_dict.values())   # [m²]

    # ── FIX-11: area-weighted ET correction (computed once, applied to all zones)
    # The global FMB Vol columns embed ET from all zones.  The area-weighted
    # average over all DSSAT zones gives the correct per-unit-area ET in cm.
    # For uniform crop conditions (all zones identical) this equals any single
    # zone's ET; for heterogeneous cases it gives the spatially correct mean.
    et_correction_cm = {}   # {L: weighted-average ET [cm, negative]}
    if day >= 1:
        _hdrs   = ['day'] + [str(n) for n in range(1, 21)]
        et_sum  = {_L: 0.0 for _L in ds_layers}   # accumulate Σ(ET_L × A_i)
        for _id in zones_list:
            _zone_area = dm_area_shp_dict[_id][0]
            _dp        = os.path.join(coupled_mod_dssat_dir, str(_id), 'data')
            try:
                _rwu    = pd.read_csv(os.path.join(_dp, 'SWDELTXmm.txt'),
                                      names=_hdrs, sep=r'\s+')
                _uptake = pd.read_csv(os.path.join(_dp, 'SWDELTUmm.txt'),
                                      names=_hdrs, sep=r'\s+')
                for _L in ds_layers:
                    _rx = float(_rwu.loc[_rwu['day'] == day, str(_L)].values[0])
                    _ru = float(_uptake.loc[_uptake['day'] == day, str(_L)].values[0])
                    et_sum[_L] += (_rx + _ru) * _zone_area   # mm × m²
            except (FileNotFoundError, IndexError, KeyError, OSError) as _e:
                print('[DRN_fmb_vol day={}] WARNING: DSSAT ET files unavailable '
                      'for zone {} ({}) — FIX-11 skipped.'.format(day, _id, _e))
                et_sum = {}
                break
        for _L in ds_layers:
            if _L in et_sum:
                # Divide by total_area to get mm/d per m² → then /10 → cm/d
                et_correction_cm[_L] = et_sum[_L] / total_area / 10.0

    # ── 1.  Parse fluid_mass_balance file (global; always zone suffix = 1) ────
    fmb_path = os.path.join(
        coupled_mod_hgs_dir,
        model_name + '_day' + str(day) + 'o.fluid_mass_balance.1.dat')
    with open(fmb_path, 'r') as fh:
        lines = fh.readlines()
    vars_line = next(ln for ln in lines if ln.strip().startswith('VARIABLES='))
    fmb_vars  = [c.replace('"', '').strip()
                 for c in vars_line.strip().split('=', 1)[1].split(',')]
    data_start = next(i + 1 for i, ln in enumerate(lines) if 'Zone T=' in ln)
    fmb_df = pd.read_csv(
        fmb_path, skiprows=data_start, names=fmb_vars,
        sep=r'\s+', engine='python', header=None)
    fmb_df['dt'] = fmb_df['Time'].diff()
    fmb_df.loc[fmb_df.index[0], 'dt'] = fmb_df['Time'].iloc[0]

    # ── 2.  Surface inflow  DRN_HGS(1) ──────────────────────────────────────
    # QV-{top_sheet} < 0 for downward drainage (HGS Z+ convention).
    # Negate so that positive result means water entering the PM domain.
    # Units: m³/d × d × (100 cm/m) / m² = cm/d per unit area.
    q_surface = (
        fmb_df['QV-{:02d}'.format(top_sheet)] * -1.0
        * fmb_df['dt'] * 100.0 / total_area
    ).sum()

    # ── 3.  Per-layer mass-balance cascade ──────────────────────────────────
    drn_hgs = [q_surface]   # DRN_HGS(1); will grow to 10 values
    q_in    = q_surface

    _dbg('[DRN_fmb_vol day={}]  total_area={:.4f} m²  surface inflow = {:.6f} cm'.format(
        day, total_area, q_surface))
    _dbg('  {:>5}  {:>6}  {:>14}  {:>14}  {:>10}  {:>10}  {:>14}'.format(
        'L', 'hgs_el', 'Vol_start(m3)', 'Vol_end(m3)', 'dq(cm)', 'ET_corr(cm)', 'DRN_HGS(L+1)'))

    for L in ds_layers:
        # HGS FMB element for DSSAT layer L
        hgs_el  = top_sheet - L          # L=1 → 12, L=9 → 4
        vol_col = 'Vol{:02d}'.format(hgs_el)

        vol_start = float(fmb_df[vol_col].iloc[0])
        vol_end   = float(fmb_df[vol_col].iloc[-1])

        # Storage change of element hgs_el over the day [m³].
        # Positive = element gained water; negative = element drained.
        delta_vol = vol_end - vol_start

        # Convert volume change to equivalent water depth [cm]:
        #   dq = delta_vol / total_area × 100
        # (layer thickness cancels: delta_VWC × DLAYR_m × 100 = delta_vol/area × 100)
        dq    = delta_vol / total_area * 100.0

        # Mass-balance cascade:
        #   DRN_HGS(L+1) = DRN_HGS(L) - dq
        # If layer gained water (dq > 0): less leaves bottom than entered top.
        # If layer lost water  (dq < 0): more leaves bottom than entered top.
        q_out = q_in - dq

        # FIX-11: ET bias correction.
        # The Vol column embeds d(Vol)/dt = Q_in - Q_out - ET, so delta_vol
        # includes ET extraction → DRN is inflated by ET_L.  Adding the exact
        # area-weighted DSSAT ET (negative) removes the inflation precisely.
        et_corr = et_correction_cm.get(L, 0.0)   # cm, negative
        q_out  += et_corr

        drn_hgs.append(q_out)
        _dbg('  {:>5}  {:>6}  {:>14.6e}  {:>14.6e}  {:>10.6f}  {:>10.6f}  {:>14.6f}'.format(
            L, hgs_el, vol_start, vol_end, dq, et_corr, q_out))
        q_in = q_out

    # drn_hgs now holds 10 values: [DRN_HGS(1) .. DRN_HGS(10)]

    # ── 4.  Write DRN_{day}.inp to every DSSAT zone folder ──────────────────
    # All zones receive the same DRN values (computed from the global FMB).
    for id in zones_list:
        zone_mod_path = os.path.join(coupled_mod_dssat_dir, r'{}\data'.format(id))
        drn_path = os.path.join(zone_mod_path, 'DRN_{}.inp'.format(day))
        with open(drn_path, 'w') as fh:
            line = ''
            for val in drn_hgs:
                line += (f'{val:7.4f}' + '   ')
            for _ in range(9):   # pad to 19 total (Fortran reads only first 10)
                line += (' 0.0000' + '   ')
            fh.write(line)
        _dbg('  -> written: {}'.format(drn_path))


def GenerateDSSATDailyDRNFromOWVWC(mapping, day, model_name,
                                    coupled_mod_hgs_dir, coupled_mod_dssat_dir,
                                    et_duration_h=1):
    """Generate daily DRN_well file using VWC differences from per-layer observation well files.

    For each DSSAT zone the function:
      1. Reads the surface infiltration flux from the fluid mass balance file
         (QV- at the top PM/OLF interface sheet, same as GenerateDSSATDailyDRNHGSVWCDiff).
      2. For each DSSAT layer (1-9), reads the per-layer observation well file
         named 'ds_{id}_{layer}' and computes:
             delta_VWC = mean VWC (last timestep) - mean VWC (first timestep)
      3. Applies a layer-by-layer mass-balance cascade to reconstruct flux at
         each layer boundary:
             DRN_HGS(L+1) = DRN_HGS(L) - delta_VWC(L) * DLAYR_cm    [cm/d]
      4. Writes 10 values to DRN_well_{day}.inp in the DSSAT data directory.

    The output file has the same format as DRN_{day}.inp and can be compared
    against the FMB-integrated drainage as an independent VWC-budget estimate.

    ET bias correction (FIX-11)
    ---------------------------
    The OW VWC cascade uses delta_VWC = VWC_end - VWC_start over the full day.
    Because HGS applies ET as negative nodal sinks, delta_VWC includes the ET
    extraction, inflating dq for each layer.  DSSAT then subtracts ET a second
    time, causing double-counting.  The fix reads the archived {day}nflux.txt,
    sums the 9-node values for the bottom-boundary sheet of each DSSAT layer
    (sheet 13-L), converts to a daily cm depth, and adds this negative correction
    to q_out_measured to restore the true drainage signal:

        True DRN = Raw DRN + Σ_{9 nodes} nflux_at_sheet(13-L) × (et_duration_h/24) / area × 100

    Correction is applied for day >= 1 only.

    Parameters
    ----------
    mapping               : dict  — mapping dictionary from ExposeMappingVariables
    day                   : int   — simulation day
    model_name            : str   — HGS model base name (e.g. 'lys_e')
    coupled_mod_hgs_dir   : str   — path to HGS output directory
    coupled_mod_dssat_dir : str   — path to DSSAT models root directory
    et_duration_h         : float — ET application window [hours]; must match the
                                     value used to write {day}nflux.txt.  Default = 1.
    """
    # Layer thicknesses [m]
    th_dict = {1: 0.05, 2: 0.10, 3: 0.15, 4: 0.15, 5: 0.15,
               6: 0.15, 7: 0.15, 8: 0.30, 9: 0.30}
    VWC_COL = 3  # 0-based column index for VWC in OW output files

    dm_area_shp_dict = mapping['dm_area_shp']
    zones_list       = list(dm_area_shp_dict.keys())
    dl_dict          = mapping['dlhl']
    ds_layers        = sorted(dl_dict.keys())
    hnsdb_dict       = mapping['hnsdb']
    top_layer        = int(np.max(list(hnsdb_dict.keys())))

    N_OW_ROWS = 13  # nodes per ZONE block in the zone-level OW file (bottom→top)

    # ── inner helper: read one ZONE block → VWC array of length N_OW_ROWS ────────
    def _ow_zone_vwc(lines, zone_start):
        """Read N_OW_ROWS data rows after zone_start; return VWC (col 3) as array."""
        vals = []
        j = zone_start + 1
        while j < len(lines) and len(vals) < N_OW_ROWS:
            parts = lines[j].strip().split()
            if len(parts) > VWC_COL:
                try:
                    vals.append(float(parts[VWC_COL]))
                except ValueError:
                    pass
            j += 1
        return np.array(vals) if len(vals) == N_OW_ROWS else np.full(N_OW_ROWS, np.nan)

    for id in zones_list:
        area = dm_area_shp_dict[id][0]

        # FIX-11: exact per-layer ET correction (cm, negative = reduces DRN).
        # Using DSSAT source files directly is invariant of et_duration_h.
        et_correction_cm = {}
        if day >= 1:
            _hdrs = ['day'] + [str(n) for n in range(1, 21)]
            _dp = os.path.join(coupled_mod_dssat_dir, str(id), 'data')
            try:
                _rwu    = pd.read_csv(os.path.join(_dp, 'SWDELTXmm.txt'),
                                      names=_hdrs, sep=r'\s+')
                _uptake = pd.read_csv(os.path.join(_dp, 'SWDELTUmm.txt'),
                                      names=_hdrs, sep=r'\s+')
                for _L in ds_layers:
                    _rx = float(_rwu.loc[_rwu['day'] == day, str(_L)].values[0])
                    _ru = float(_uptake.loc[_uptake['day'] == day, str(_L)].values[0])
                    et_correction_cm[_L] = (_rx + _ru) / 10.0   # mm → cm, negative
            except (FileNotFoundError, IndexError, KeyError, OSError) as _e:
                print('[DRN_well day={} id={}] WARNING: DSSAT ET files '
                      'unavailable ({}) — FIX-11 skipped.'.format(day, id, _e))

        # ── 1. Surface flux from FMB: DRN_HGS(1) in cm/d ─────────────────────────
        fmb_path = os.path.join(
            coupled_mod_hgs_dir,
            model_name + '_day' + str(day) + 'o.fluid_mass_balance.{}.dat'.format(id))
        with open(fmb_path, 'r') as fh:
            for i, line in enumerate(fh.readlines()):
                if i == 1:
                    fmb_vars = [x.replace('"', '') for x in
                                line.strip().split('=', 1)[1].split(',')]
                elif 'Zone T=' in line:
                    start_line = i + 1
        fmb_df = pd.read_csv(fmb_path, skiprows=start_line, names=fmb_vars, sep=r'\s+')
        fmb_df['Time Inc'] = fmb_df['Time'].diff()
        fmb_df.loc[0, 'Time Inc'] = fmb_df['Time'].values[0]
        q_surface = (fmb_df['QV-{:02d}'.format(top_layer)] * -1.0 *
                     fmb_df['Time Inc'] * 100.0 / area).sum()   # cm/d

        # ── 2. Load zone-level OW file once; extract first/last ZONE blocks ───────
        # File: lys_e_day{day}o.observation_well_flow.{id}.dat
        # Each ZONE block has N_OW_ROWS rows ordered bottom-to-top.
        # Layer L: top-boundary node = row (13-L), bottom-boundary node = row (12-L)
        ow_path = os.path.join(
            coupled_mod_hgs_dir,
            model_name + '_day' + str(day) + 'o.observation_well_flow.{}.dat'.format(id))
        with open(ow_path, 'r') as fh:
            ow_lines = fh.readlines()
        zone_pos = [i for i, ln in enumerate(ow_lines) if 'ZONE T=' in ln.upper()]
        if len(zone_pos) < 1:
            print('[DRN_well day={} id={}] WARNING: no ZONE blocks in OW file'.format(day, id))
            continue
        vwc_arr_first = _ow_zone_vwc(ow_lines, zone_pos[0])
        vwc_arr_last  = _ow_zone_vwc(ow_lines, zone_pos[-1])

        # ── 3. Per-layer VWC delta → mass-balance cascade ─────────────────────────
        drn_hgs = [q_surface]   # DRN_HGS(1); grows to 10 values
        q_in = q_surface

        print('[DRN_well day={} id={}]'.format(day, id))
        print('  {:>5}  {:>10}  {:>10}  {:>12}  {:>10}  {:>12}'.format(
              'layer', 'VWC_start', 'VWC_end', 'dVWC*DLAYR', 'ET_corr(cm)', 'DRN_HGS(L+1)'))
        for layer in ds_layers:
            # Row indices (0-based, bottom-to-top order in ZONE block)
            top_row    = 13 - layer
            bottom_row = 12 - layer
            vwc_first = float(np.mean([vwc_arr_first[top_row], vwc_arr_first[bottom_row]]))
            vwc_last  = float(np.mean([vwc_arr_last[top_row],  vwc_arr_last[bottom_row]]))
            if np.isnan(vwc_first) or np.isnan(vwc_last):
                print('  {:>5}  WARNING: OW parse failed — delta_VWC = 0'.format(layer))
                dq = 0.0
            else:
                delta_vwc = vwc_last - vwc_first            # m³/m³
                dq        = delta_vwc * th_dict[layer] * 100.0  # cm/d
            q_out = q_in - dq                               # DRN_HGS(L+1) cm/d

            # FIX-11: ET bias correction.
            # The OW delta_VWC embeds the ET sink, inflating DRN.  Adding exact
            # DSSAT ET (negative) restores the true drainage signal:
            #   q_out_true = q_out_measured + ET_layer_cm  (ET_layer_cm < 0)
            et_corr = et_correction_cm.get(layer, 0.0)   # cm, negative
            q_out  += et_corr

            drn_hgs.append(q_out)
            print('  {:>5}  {:>10.6f}  {:>10.6f}  {:>12.6f}  {:>10.6f}  {:>12.6f}'.format(
                  layer,
                  vwc_first if not np.isnan(vwc_first) else 0.0,
                  vwc_last  if not np.isnan(vwc_last)  else 0.0,
                  dq, et_corr, q_out))
            q_in = q_out

        # drn_hgs: 10 values  [DRN_HGS(1) .. DRN_HGS(10)]
        # ── 3. Write DRN_well_{day}.inp ───────────────────────────────────────────
        zone_mod_path = os.path.join(coupled_mod_dssat_dir, r'{}\data'.format(id))
        drn_well_path = os.path.join(zone_mod_path, 'DRN_well_{}.inp'.format(day))
        with open(drn_well_path, 'w') as fh:
            line = ''
            for val in drn_hgs:
                line += (f"{val:7.4f}" + '   ')
            for _ in range(9):   # pad to 19 total (Fortran reads only first 10)
                line += (f" 0.0000" + '   ')
            fh.write(line)
        print('  -> written: {}'.format(drn_well_path))

def InitializeCheckFiles(mapping,coupled_mod_mapping_dir):
    """Make text files where we save out row lines

    Parameters:
    mapping (dict): mapping dictionary
    coupled_mod_mapping_dir (str): path to coupled model DSSAT subdirectory

    Returns:
    
    """
    # Get right dictionary
    dm_area_shp_dict = mapping['dm_area_shp']
    # Get list of Zones (combinations of nodal control volumes)/DSSAT Model ID's
    zones_list = list(dm_area_shp_dict.keys())
    # Get DSSAT layers dictionary
    dl_dict = mapping['dlhl']
    # Get list of DSSAT layers for iterating
    ds_layers = list(dl_dict.keys())
    ## Initialize HGS Flux Check File
    headers = ['day']
    # Create column headers
    for lay in ds_layers:
        headers.append('VolChangeIn_{:02d}'.format(lay))
        headers.append('VolChangeOut_{:02d}'.format(lay))
        headers.append('VolChangeOutET_{:02d}'.format(lay))
        headers.append('NetVolChange_{:02d}'.format(lay))
        headers.append('StorChange_{:02d}'.format(lay))
        headers.append('VolChange_{:02d}'.format(lay))
        headers.append('delVWC_f_{:02d}'.format(lay))
        headers.append('delVWC_v_{:02d}'.format(lay))
        headers.append('startVWC_{:02d}'.format(lay))
        headers.append('endVWC_{:02d}'.format(lay))
        headers.append('delVWC_{:02d}'.format(lay))
        headers.append('PctErrVWC_{:02d}'.format(lay))
    # Iterate through DSSAT ID's and make check files
    for id in zones_list:
        name = 'HGS_Flux_Chek_id' + str(id) + '.csv'
        path = os.path.join(coupled_mod_mapping_dir,name)
        with open(path, "w") as f:
            for header in headers:
                f.write(header + ',')
            f.write('\n')
                


def Check_HGS_NetFlux_vs_VWC_Change(mapping,day,model_name,coupled_mod_hgs_dir,coupled_mod_mapping_dir):
    """Compare calculated layer-by-layer daily net fluxes to layer-by-layer daily change in volumetric water content.

    Parameters:
    mapping (dict): mapping dictionary
    day (int): day of simulation
    model_name (str):
    coupled_mod_hgs_dir (str): path to coupled model HGS subdirectory
    coupled_mod_dssat_dir (str): path to coupled model DSSAT subdirectory
    coupled_mod_mapping_dir (str): path to coupled model mapping subdirectory

    Returns:
    
    """
    # Get right dictionary
    dm_area_shp_dict = mapping['dm_area_shp']
    
    # Get list of Zones (combinations of nodal control volumes)/DSSAT Model ID's
    zones_list = list(dm_area_shp_dict.keys())
    # Is it Day 0?
    if day == 0:
        start_t = 0
    else:
        start_t = 0.0416664
    # Get DSSAT layers dictionary
    dl_dict = mapping['dlhl']
    # Get list of DSSAT layers for iterating
    ds_layers = list(dl_dict.keys())
    # Grab layer thickness from mapping dictionary NEED TO UPDATE TO INCLUDE IN MAPPING
    th_dict = {1:0.05,
                2:0.10,
                3:0.15,
                4:0.15,
                5:0.15,
                6:0.15,
                7:0.15,
                8:0.30,
                9:0.30,
                10:0.5}
    

    # Iterate through zones
    for id in zones_list:
        # print('Flux Chek Zone {}'.format(id))
        ## Load FMB File
        # Get fluid mass balance file
        fmb_path = os.path.join(coupled_mod_hgs_dir,model_name+'_day'+str(day)+'o.fluid_mass_balance.{}.dat'.format(id))
        # Open file and grab area and variable list
        with open(fmb_path,'r') as file:
            for i,line in enumerate(file.readlines()):
                if i == 1: # make this Variable related to be flexible for changes
                    vars = [x.replace('"','') for x in line.strip().split('=')[1].split(',')]
                else:
                    if 'Zone T=' in line:
                        start_line = i+1
        # print('Getting FMB File')
        # Load whole table as df
        fmb_df = pd.read_csv(fmb_path, skiprows = start_line, names = vars, sep='\s+')
        # Get Time diff column to move to volume space
        fmb_df['Time Inc'] = fmb_df['Time'].diff()
        fmb_df.loc[0,'Time Inc'] = fmb_df['Time'].values[0]
        # Save this to excel for checking
        exc_path = os.path.join(coupled_mod_mapping_dir,'{}_FMB_day{}.xlsx'.format(id,day))
        fmb_df.to_excel(exc_path)


        ## Load OW File
        # print('Getting OW File')
        # Get fluid mass balance file
        ow_path = os.path.join(coupled_mod_hgs_dir,model_name+'_day'+str(day)+'o.observation_well_flow.{}.dat'.format(id))
        # Blank dictionary to store timesteps
        ow_dict = {}
        # Blank list for lines to store
        start_lines = []
        start_poss = []
        # Open file and grab area and variable list
        with open(ow_path,'r') as file:
            lines = file.readlines()
        for i,line in enumerate(lines):
            if i == 1: # make this Variable related to be flexible for changes
                vars = [x.replace('"','') for x in line.strip().split('=')[1].split(',')]
            else:
                if 'ZONE T=' in line:
                    start_lines.append(line)
                    start_poss.append(i)
        # Get # of nodes/lines in each entry
        rows = start_poss[1] - start_poss[0] - 1
        ## Iterate through start lines and get the two timesteps we need to perform the VWC comparison
        s = "{:.15E}".format(start_t)   # 15 decimals, uppercase E
        mantissa, exponent = s.split("E")
        formatted = "{}E{:+04d}".format(mantissa, int(exponent))
        start_t_check = 'ZONE T="{}", SOLUTIONTIME={}, I={:d}\n'.format(id,formatted,rows)
        end_t_check = 'ZONE T="{}", SOLUTIONTIME={:.14f}, I={:d}\n'.format(id,1.0,rows)
        for line,pos in zip(start_lines,start_poss):
            if start_t == 0:
                ow_dict['start'] = pd.read_csv(ow_path, skiprows = pos+1, names = vars, nrows = rows, sep='\s+')
            else:
                if line == start_t_check:
                    ow_dict['start'] = pd.read_csv(ow_path, skiprows = pos+1, names = vars, nrows = rows, sep='\s+')
            if line == end_t_check:
                ow_dict['end'] = pd.read_csv(ow_path, skiprows = pos+1, names = vars, nrows = rows, sep='\s+')
        
        
        ## Create dictionary with tracker values
        # print('Performing Chek')
        vals_list = []
        # Add Day
        vals_list.append(day)
        # Iterate through DSSAT layer id's
        for lay in ds_layers:
            ## Flux Info
            # Get HGS Equivalent layer
            hlay = dl_dict[lay]
            # Layer flux in
            fmb_df['FluxIn_{:02d}'.format(lay)] = -1*fmb_df['QV-{:02d}'.format(hlay+1)]
            # Layer Vol Change In
            fmb_df['VolChangeIn_{:02d}'.format(lay)] = -1*fmb_df['QV-{:02d}'.format(hlay+1)] * fmb_df['Time Inc']
            # Layer flux out
            fmb_df['FluxOut_{:02d}'.format(lay)] = fmb_df['QV-{:02d}'.format(hlay)]
            # Layer Vol Change Out
            fmb_df['VolChangeOut_{:02d}'.format(lay)] = fmb_df['QV-{:02d}'.format(hlay)] * fmb_df['Time Inc']
            # Layer ET Vol Change
            fmb_df['VolChangeOutET_{:02d}'.format(lay)] = fmb_df['ET{:02d}'.format(hlay)] * fmb_df['Time Inc']
            # Layer Net Flux
            fmb_df['NetFlux_{:02d}'.format(lay)] = fmb_df['QV-{:02d}'.format(hlay)] - fmb_df['QV-{:02d}'.format(hlay+1)]
            # Convert to Timestep Vols
            fmb_df['NetVolChange_{:02d}'.format(lay)] = fmb_df['NetFlux_{:02d}'.format(lay)] * fmb_df['Time Inc']
            # Storage Change Vols
            fmb_df['StorageChange_{:02d}'.format(lay)] = fmb_df['S{:02d}'.format(lay)] * fmb_df['Time Inc']
            # Volume Change Vols
            fmb_df['VolChange_{:02d}'.format(lay)] = fmb_df['Vol{:02d}'.format(lay)] * fmb_df['Time Inc']
            # Sum Vol In
            IVC = fmb_df.loc[fmb_df['Time'] > start_t,'VolChangeIn_{:02d}'.format(lay)].sum()
            vals_list.append(IVC)
            # Sum Vol Out
            OVC = fmb_df.loc[fmb_df['Time'] > start_t,'VolChangeOut_{:02d}'.format(lay)].sum()
            vals_list.append(OVC)
            # Sum Vol Out ET
            ETVC = fmb_df.loc[fmb_df['Time'] > start_t,'VolChangeOutET_{:02d}'.format(lay)].sum()
            vals_list.append(ETVC)
            # Sum volume change for layer
            NVC = fmb_df.loc[fmb_df['Time'] > start_t,'NetVolChange_{:02d}'.format(lay)].sum()
            vals_list.append(NVC)
            # Sum Storage Change For Layer
            SC = fmb_df.loc[fmb_df['Time'] > start_t,'StorageChange_{:02d}'.format(lay)].sum()
            vals_list.append(SC)
            # Sum Storage Change For Layer
            VC = fmb_df.loc[fmb_df['Time'] > start_t,'VolChange_{:02d}'.format(lay)].sum()
            vals_list.append(VC)
            # Convert to change in VWC according to net flux
            delVWC1 = NVC / (th_dict[lay]*dm_area_shp_dict[id][0])
            vals_list.append(delVWC1)
            # Convert to change in VWC according to volume change
            delVWC2 = VC / (th_dict[lay]*dm_area_shp_dict[id][0])
            vals_list.append(delVWC2)
            ## VWC Info
            # Get start VWC
            # Node above layer
            start_up_vwc = ow_dict['start'].iloc[(rows)-lay,:]['VWC']
            # Node below layer
            start_dn_vwc = ow_dict['start'].iloc[(rows)-(lay+1),:]['VWC']
            start_vwc = ((start_up_vwc * th_dict[lay]/2.) + (start_dn_vwc * th_dict[lay]/2.)) / (th_dict[lay])
            vals_list.append(start_vwc)
            # Get end VWC
            # Node above layer
            end_up_vwc = ow_dict['end'].iloc[(rows)-lay,:]['VWC']
            # Node below layer
            end_dn_vwc = ow_dict['end'].iloc[(rows)-(lay+1),:]['VWC']
            end_vwc = ((end_up_vwc * th_dict[lay]/2.) + (end_dn_vwc * th_dict[lay]/2.)) / (th_dict[lay])
            vals_list.append(end_vwc)
            # Get real delVWC
            delVWC2 = end_vwc - start_vwc
            vals_list.append(delVWC2)
            # Compare delVWC values
            pVWC = (delVWC2 - delVWC1)/delVWC2*100
            vals_list.append(pVWC)
        ## Write out to a file
        # print('Saving Chek Result')
        # Get Path
        file = 'HGS_Flux_Chek_id' + str(id) + '.csv'
        path = os.path.join(coupled_mod_mapping_dir,file)
        with open(path,'a') as f:
            for val in vals_list:
                f.write(f'{val:.10E}' + ',')
            f.write('\n')

        ## Make a plot and save
        ### Figure
        fig, ax = plt.subplots(1,1,figsize = (12,12))
        ax.plot(fmb_df['Time'],fmb_df['Precipitation'],'b--',label = 'Precipitation')
        ax.plot(fmb_df['Time'],fmb_df['QV-13'],'r-',label = 'QV-13')
        ax.plot(fmb_df['Time'],fmb_df['QV-12'],'k--',label = 'QV-12',zorder = 100)
        ax.grid()
        ax.set_xlabel('Days after start of simulation')
        ax.set_ylabel('Flux')
        # ax.set_ylim(-1,1)
        ax.legend()
        plt.savefig('Check_P_{}.png'.format(day),bbox_inches = 'tight')


def CheckDailyWB(day,model_name,coupled_mod_hgs_dir,coupled_mod_mapping_dir):
    """Plot Fluxes in daily WB file to make sure everything is looking okay. At the moment, check if OLF2PM = Rain.

    Parameters:
    day (int): day of simulation
    model_name (str):
    coupled_mod_hgs_dir (str): path to coupled model HGS subdirectory
    coupled_mod_dssat_dir (str): path to coupled model DSSAT subdirectory
    coupled_mod_mapping_dir (str): path to coupled model mapping subdirectory

    Returns:
    
    """
    # Path to water balance file
    wb_path = os.path.join(coupled_mod_hgs_dir,model_name+'_day'+str(day)+'o.water_balance.dat')
    ## Load Water balance file as df
    with open(wb_path,'r') as file_in:
        lines = file_in.readlines()
    names = lines[1][10:-1].split(',')
    names = [x[1:-1] for x in names]
    rain_name = [x for x in names if 'Rain' in x][0]
    vars = len(names)
    sk = (11 + 2 * vars)
    # Load File
    df = pd.read_csv(wb_path, sep='\s+', skiprows = sk, names = names)
    # print(df.columns)
    ## Make a nice little plot
    # Path to save
    out_path = os.path.join(coupled_mod_mapping_dir,'Day'+str(day)+'_WBChek.png')
    fig, ax = plt.subplots(figsize = (8,5))
    ax.plot(df['Time'],df[rain_name],color = 'xkcd:sky blue',label = 'Rain Flux')
    ax.plot(df['Time'],df['Olf2PM'],color = 'xkcd:brown',linestyle = '--',label = 'Infiltration Flux')
    ax.legend()
    ax.set_title('Day {}'.format(day))
    ax.set_ylabel('Rate (m3/day - Area: 4 m2)')
    ax.set_ylim(bottom = 0.0, top = 0.1)
    ax.set_xlim(0,1)
    ax.grid()
    plt.savefig(out_path);
    plt.close()


def EndOfRunSatChek(max_day,mapping,model_name,coupled_mod_hgs_dir,coupled_mod_dssat_dir,coupled_mod_mapping_dir):
    """Plot Saturation from OW File 

    Parameters:
    model_name (str):
    coupled_mod_hgs_dir (str): path to coupled model HGS subdirectory
    coupled_mod_dssat_dir (str): path to coupled model DSSAT subdirectory
    coupled_mod_mapping_dir (str): path to coupled model mapping subdirectory

    Returns:
    
    """
    ## Days list
    days = np.arange(0,max_day+1)

    ### Build HGS Time-Series
    ## Blank dictionary
    hgs_dict = {}
    # Get node sheet numbers
    ns_nums = mapping['hnsdb'].keys()
    # Iterate to create blank lists for both values
    for ns in ns_nums:
        hgs_dict[ns] = {}
        hgs_dict[ns]['EndET'] = []
        hgs_dict[ns]['EndDay'] = []
    # Iterate through Model Days
    for day in days:
        print('Plotting Day {}'.format(day))
        # Get obs well file
        ow_path = os.path.join(coupled_mod_hgs_dir,model_name+'_day'+str(day)+'o.observation_well_flow.1.dat')
        # Blank list for lines to store
        start_lines = []
        start_poss = []
        # Open file and grab area and variable list
        with open(ow_path,'r') as file:
            lines = file.readlines()
        for i,line in enumerate(lines):
            if i == 1: # make this Variable related to be flexible for changes
                vars = [x.replace('"','') for x in line.strip().split('=')[1].split(',')]
            else:
                if 'ZONE T=' in line:
                    start_lines.append(line)
                    start_poss.append(i)
        # Get # of nodes/lines in each entry
        rows = start_poss[1] - start_poss[0] - 1
        ## Iterate through start lines and get the two timesteps we need
        # Is it Day 0?
        if day == 0:
            start_t = 0
        else:
            start_t = 0.0416664
        s = "{:.15E}".format(start_t)   # 15 decimals, uppercase E
        mantissa, exponent = s.split("E")
        formatted = "{}E{:+04d}".format(mantissa, int(exponent))
        start_t_check = 'ZONE T="{}", SOLUTIONTIME={}, I={:d}\n'.format(1,formatted,rows)
        end_t_check = 'ZONE T="{}", SOLUTIONTIME={:.14f}, I={:d}\n'.format(1,1.0,rows)
        for line,pos in zip(start_lines,start_poss):
            # Get post-ET sat profile and store
            if start_t == 0:
                endet_df = pd.read_csv(ow_path, skiprows = pos+1, names = vars, nrows = rows, sep='\s+')
            else:
                if line == start_t_check:
                    endet_df = pd.read_csv(ow_path, skiprows = pos+1, names = vars, nrows = rows, sep='\s+')
            # Get end-of-day sat profile and store
            if line == end_t_check:
                endday_df = pd.read_csv(ow_path, skiprows = pos+1, names = vars, nrows = rows, sep='\s+')
        # Iterate through HGS NS and store in dictionary
        for ns in hgs_dict:
            # Get Vals
            hgs_dict[ns]['EndET'].append(endet_df.iloc[ns-1,2])
            hgs_dict[ns]['EndDay'].append(endday_df.iloc[ns-1,2])

    ### Build DSSAT Time-Series
    ## Blank dictionary
    dssat_dict = {}
    # Get layer numbers
    lay_nums = mapping['dlhl'].keys()
    for lay in lay_nums:
        dssat_dict[lay] = []
    # Read DSSAT File and store
    dssat_out_file = os.path.join(os.path.join(coupled_mod_dssat_dir,'1'),'SoilWater.OUT')
    ds_df = pd.read_csv(dssat_out_file,skiprows = 17,delim_whitespace = True)
    print(ds_df.columns)
    # Iterate through days
    for day in np.arange(1,max_day):
        # Iterate through layers
        for lay in lay_nums:
            dssat_dict[lay].append(ds_df.loc[ds_df['DAS'] == day,'SW{}D'.format(lay)]/ds_df.loc[ds_df['DAS'] == day,'SAT{}D'.format(lay)])

    ### Figure
    # Iterate through layers and plot layers with up- and down- nodes
    fig, axs = plt.subplots(9,1,figsize = (12,45))
    axs = axs[:len(lay_nums)]
    for ax,lay in zip(axs.flatten(),lay_nums):
        EndET_Days = np.arange(0,max_day+1)
        EndDay_Days = np.arange(1,max_day+2)
        DSSAT_Days = np.arange(1,max_day)
        uns = mapping['dlhnsud'][lay][0]
        dns = mapping['dlhnsud'][lay][1]
        ax.plot(EndET_Days,hgs_dict[uns]['EndET'],color = 'xkcd:crimson',marker = 'd',linestyle = '--',label = 'UNS EndET')
        ax.plot(EndDay_Days,hgs_dict[uns]['EndDay'],color = 'xkcd:crimson',marker = 's',linestyle = '-',label = 'UNS EndDay')
        ax.plot(EndET_Days,hgs_dict[dns]['EndET'],color = 'xkcd:navy blue',marker = 'd',linestyle = '--',label = 'DNS EndET')
        ax.plot(EndDay_Days,hgs_dict[dns]['EndDay'],color = 'xkcd:navy blue',marker = 's',linestyle = '-',label = 'DNS EndDay')
        ax.plot(DSSAT_Days,dssat_dict[lay],color = 'xkcd:dark green',marker = 'o',linestyle = ':',label = 'DSSAT Layer ')
        ax.grid()
        ax.set_xlabel('Days after start of simulation')
        ax.set_ylabel('Saturation')
        ax.set_ylim(-1,1)
        ax.legend()
        plt.savefig('Sat_Chek_Full_Run.png',bbox_inches = 'tight')

        