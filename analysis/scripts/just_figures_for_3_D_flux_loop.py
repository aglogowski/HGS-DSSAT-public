"""
just_figures_for_3_D_flux_loop.py
=================================
Lightweight FIGURE-ONLY companion to ``diagnose_flux_loop_3d.py``.

It reads the pre-computed CSV audit tables written by
``diagnose_flux_loop_3d.py`` and re-renders restyled figures.  No raw HGS or
DSSAT output is re-parsed — only the two CSV summaries are loaded, so the
script is fast and can be run repeatedly while tweaking figure styling.

Input CSVs (under <repo>/HGS-DSSAT/analysis/<OUT_DIR_NAME>/)
───────────────────────────────────────────────────────────
  flux_loop_audit_3d.csv            index ['hgs_day', 'layer', 'node']
  flux_loop_audit_3d_area_avg.csv   index ['hgs_day', 'layer']

Figures
───────
  fig_VWC_comparison.png   VWC/SW per DSSAT layer:
                             • DSSAT SW_end realisations (per node)
                             • HGS node bracket (min/max VWC across all nodes)
                             • HGS area-weighted average
                             • VWC residuals (right axis)
                           Differences vs the diagnose_flux_loop_3d.py version:
                             • HGS node bracket (min/max) REMOVED
                             • Tick numbers shown on all 3 axes of every panel,
                               spaced so nothing overlaps.

More figures will be added here over time.
"""

import os
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator
from scipy import stats as _sps


# =============================================================================
# CONFIGURATION  (kept consistent with diagnose_flux_loop_3d.py)
# =============================================================================

# HGS output-file prefix. Use 'FSM_e' for the coupled_FSM model.
MODEL_NAME = 'FSM_e'          # or 'lys_e_for_FSM'
# Model / analysis folders; an importing script (e.g. FSM_Visulize.py) can set
# them through the environment variables FSM_MODEL / FSM_OUT before the import.
MODEL_DIR_NAME = os.environ.get('FSM_MODEL', 'coupled_FSM')   # or 'coupled_FSM_1_D'
OUT_DIR_NAME   = os.environ.get('FSM_OUT', 'Coupled_FSM')     # or 'Coupled_1_D_9_area_restart'

# Practical-equivalence margin for the residual TOST test [cm³/cm³].
# ±0.01 cm³/cm³ is a representative soil-moisture sensor accuracy; a mean
# residual inside this band is treated as practically equivalent to zero.
EQUIV_MARGIN = 0.01

# Repo root: this file lives at <repo>/HGS-DSSAT/analysis/scripts/<file>.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.abspath(__file__)))))

BASE_DIR  = os.path.join(REPO_ROOT, 'HGS-DSSAT', 'model', MODEL_DIR_NAME)
HGS_DIR   = os.path.join(BASE_DIR, 'hgs')
OUT_DIR   = os.path.join(REPO_ROOT, 'HGS-DSSAT', 'analysis', OUT_DIR_NAME)

AUDIT_CSV    = os.path.join(OUT_DIR, 'flux_loop_audit_3d.csv')
AREA_AVG_CSV = os.path.join(OUT_DIR, 'flux_loop_audit_3d_area_avg.csv')
# Per-day ET totals (nflux vs WB nodal sink) + per-node nflux contributions.
ET_DAY_CSV       = os.path.join(OUT_DIR, 'et_day_summary_3d.csv')
NODE_CONTRIB_CSV = os.path.join(OUT_DIR, 'nflux_node_contrib_3d.csv')


# =============================================================================
# LOAD CSVs
# =============================================================================

def load_audit_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the per-node and area-weighted audit tables from CSV.

    Returns
    -------
    df      : pd.DataFrame  indexed by ['hgs_day', 'layer', 'node']
    df_avg  : pd.DataFrame  indexed by ['hgs_day', 'layer']
    """
    if not os.path.isfile(AUDIT_CSV):
        raise FileNotFoundError(
            f'Per-node audit CSV not found: {AUDIT_CSV}\n'
            f'Run diagnose_flux_loop_3d.py first to generate it.')
    if not os.path.isfile(AREA_AVG_CSV):
        raise FileNotFoundError(
            f'Area-avg audit CSV not found: {AREA_AVG_CSV}\n'
            f'Run diagnose_flux_loop_3d.py first to generate it.')

    df     = pd.read_csv(AUDIT_CSV, index_col=['hgs_day', 'layer', 'node'])
    df_avg = pd.read_csv(AREA_AVG_CSV, index_col=['hgs_day', 'layer'])
    return df, df_avg


# =============================================================================
# GEOMETRY  (derived from the CSV; layer thickness optionally from grok)
# =============================================================================

def _node_areas_from_csv(df: pd.DataFrame) -> dict:
    """{node: poly_area_m2} taken from the first record of each node."""
    areas: dict = {}
    if 'poly_area_m2' in df.columns:
        for n, grp in df.reset_index().groupby('node'):
            vals = grp['poly_area_m2'].dropna().values
            if len(vals):
                areas[int(n)] = float(vals[0])
    return areas


def _load_th_cm_from_grok(ds_layers: list) -> dict | None:
    """Read layer thicknesses [cm] from the grok 'proportional sublayering'
    block.  Returns None if the grok file cannot be read."""
    for gp in [os.path.join(HGS_DIR, MODEL_NAME + '_day0.grok'),
               os.path.join(HGS_DIR, MODEL_NAME + '.grok')]:
        if not os.path.isfile(gp):
            continue
        try:
            with open(gp) as fh:
                glines = fh.readlines()
        except OSError:
            continue
        ps = [i for i, ln in enumerate(glines)
              if 'proportional sublayering' in ln.lower()]
        if not ps:
            continue
        vals = []
        for ln in glines[ps[-1] + 1:]:
            s = ln.strip()
            if not s or s.startswith('!') or s.startswith('#'):
                continue
            if s.lower().startswith('end'):
                break
            try:
                vals.append(float(s))
            except ValueError:
                break
        thk = vals[1:]   # first value is the sublayer count
        if len(thk) >= len(ds_layers):
            return {L: thk[L - 1] * 100.0 for L in ds_layers}
    return None


# Load the audit tables once at import time.
DF, DF_AVG = load_audit_tables()

NODES      = sorted({int(n) for n in DF.index.get_level_values('node').unique()})
DS_LAYERS  = sorted({int(L) for L in DF.index.get_level_values('layer').unique()})
N_LAYERS   = len(DS_LAYERS)
NODE_AREAS = _node_areas_from_csv(DF)
TH_CM      = _load_th_cm_from_grok(DS_LAYERS)   # may be None


def _layer_label(L: int) -> str:
    """'L{L} (top–bot cm)' if thicknesses are known, else plain 'L{L}'."""
    if TH_CM is None:
        return f'L{L}'
    top_cm = round(sum(TH_CM[l] for l in DS_LAYERS[:DS_LAYERS.index(L)]), 0)
    bot_cm = round(top_cm + TH_CM[L], 0)
    return f'L{L}  ({int(top_cm)}–{int(bot_cm)} cm)'


def _node_label(n: int) -> str:
    if n in NODE_AREAS:
        return f'N{n} ({NODE_AREAS[n]:.2f} m²)'
    return f'N{n}'


# =============================================================================
# COLOUR PALETTE  — one discrete colour per node, shown as a discretized colorbar
# =============================================================================

# Base colormap the per-node colours are sampled from (ordered by node number).
NODE_CMAP = plt.colormaps.get_cmap('rainbow')


def _build_node_palette(nodes: list):
    """Give every node its own *discrete* colour and build a discretized
    colorbar (one solid band per node) keyed by node number.

    Instead of a smooth gradient, each node is assigned a single colour sampled
    at the centre of its band, so the colorbar shows ``len(nodes)`` distinct
    segments — the discretized equivalent of the original per-node legend.

    Returns
    -------
    colors  : {node: rgba}            discrete colour for each node
    markers : {node: marker}          kept ('o') for backward compatibility
    listed  : ListedColormap          one colour per node (band order = node order)
    norm    : BoundaryNorm            maps node *index* → its discrete band
    order   : list[int]               nodes sorted ascending (band order)
    """
    import matplotlib.colors as mcolors
    order = sorted(nodes)
    n = len(order)
    # sample one colour at the centre of each of the n equal bands
    color_list = [NODE_CMAP((i + 0.5) / n) for i in range(n)]
    colors  = {node: color_list[i] for i, node in enumerate(order)}
    markers = {node: 'o' for node in order}
    listed  = mcolors.ListedColormap(color_list)
    bounds  = np.arange(-0.5, n + 0.5, 1.0)          # discrete bins over index
    norm    = mcolors.BoundaryNorm(bounds, n)
    return colors, markers, listed, norm, order


(_NODE_COLORS, _NODE_MARKERS,
 _NODE_LISTED, _NODE_NORM, _NODES_SORTED) = _build_node_palette(NODES)


# =============================================================================
# SERIES HELPERS  (per-(day, layer) across nodes)
# =============================================================================

def _layer_series_node(df: pd.DataFrame, L: int, node: int,
                       col: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (days, values) for a given (layer, node, column)."""
    try:
        sub = df.xs((L, node), level=('layer', 'node'))
    except KeyError:
        return np.array([]), np.array([])
    if col not in sub.columns:
        return np.array([]), np.array([])
    days = np.sort(sub.index.values)
    vals = sub.loc[days, col].values.astype(float)
    return days, vals


def _layer_series_avg(df_avg: pd.DataFrame, L: int,
                      col: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (days, values) from the area-averaged table for (layer, col)."""
    try:
        sub = df_avg.xs(L, level='layer')
    except KeyError:
        return np.array([]), np.array([])
    if col not in sub.columns:
        return np.array([]), np.array([])
    days = np.sort(sub.index.values)
    vals = sub.loc[days, col].values.astype(float)
    return days, vals


# =============================================================================
# SHARED BOTTOM STRIP  (compact legend + node-number colorbar)
# =============================================================================

def _add_node_colorbar(fig, cax, label_fs: int):
    """Draw the discretized per-node colorbar (one band per node) into *cax*.

    The colorbar uses the discrete ListedColormap/BoundaryNorm so every node is
    a solid segment; tick labels show a readable subset of node numbers.
    Returns the Colorbar instance.
    """
    _sm = matplotlib.cm.ScalarMappable(norm=_NODE_NORM, cmap=_NODE_LISTED)
    _sm.set_array([])
    _cbar = fig.colorbar(_sm, cax=cax, orientation='horizontal',
                         spacing='uniform')
    _n = len(_NODES_SORTED)
    _step = max(1, int(np.ceil(_n / 12)))
    _idx = list(range(0, _n, _step))
    if (_n - 1) not in _idx:
        _idx.append(_n - 1)
    _cbar.set_ticks(_idx)
    _cbar.set_ticklabels([str(_NODES_SORTED[i]) for i in _idx])
    _cbar.set_label(
        f'DSSAT node number (1 – {max(NODES)}), discretized — one band per node',
        fontsize=label_fs)
    _cbar.ax.tick_params(labelsize=max(8, label_fs - 2))
    _cbar.outline.set_linewidth(0.5)
    return _cbar


def _draw_bottom_legend_and_colorbar(fig, legend_handles, legend_labels,
                                     legend_title: str) -> None:
    """Stack a compact style legend above a horizontal node-number colorbar at
    the bottom of *fig*, then pull the panels down so no empty space remains.

    Shared by fig_VWC_comparison and fig_VWC_residuals so both have an
    identical bottom strip.
    """
    _leg_fs = 12
    _fig_h  = fig.get_size_inches()[1]
    _cbar_y0 = 0.30 / _fig_h
    _cbar_h  = 0.30 / _fig_h
    _leg_y   = (0.30 + 0.30 + 0.18) / _fig_h   # just above the colorbar

    fig.subplots_adjust(left=0.05, right=0.965, top=0.94, bottom=0.30,
                        wspace=0.15, hspace=0.18)

    leg = fig.legend(legend_handles, legend_labels,
                     loc='lower center',
                     bbox_to_anchor=(0.5, _leg_y),
                     ncol=len(legend_handles),
                     fontsize=_leg_fs,
                     frameon=True, framealpha=0.92,
                     title=legend_title,
                     title_fontsize=_leg_fs)

    _cax = fig.add_axes([0.20, _cbar_y0, 0.60, _cbar_h])   # [left, bottom, w, h]
    _add_node_colorbar(fig, _cax, _leg_fs)

    fig.canvas.draw()
    _bb = leg.get_window_extent().transformed(fig.transFigure.inverted())
    # Leave room for the bottom-row x-axis labels ABOVE the legend box so the
    # centred legend does not cover the middle panel's "Simulation time" label.
    fig.subplots_adjust(bottom=_bb.y1 + 0.012 + 0.55 / _fig_h)


# =============================================================================
# RESIDUAL STATISTICS  (VWC_hgs_avg − SW_end_DSSAT)
# =============================================================================

def compute_residual_stats(df: pd.DataFrame,
                           resid_col: str = 'resid_VWC_OW_DSSAT',
                           obs_col: str = 'SW_end_DSSAT') -> pd.DataFrame:
    """Per-layer (and overall) statistics of the VWC residual.

    The residual is  r = VWC_hgs_avg − SW_end_DSSAT  [cm³/cm³].

    Sample size & independence (IMPORTANT)
    --------------------------------------
    The raw residual field has 132 nodes × ~100 days ≈ 13 000 values per layer,
    but those are NOT independent (strong day-to-day autocorrelation within a
    node, shared forcing across nodes on the same day).  Pooling them as if they
    were independent is *pseudoreplication*: it shrinks the SEM by ~√100 and
    makes every t-test/TOST hugely over-powered.

    The independent experimental unit here is the **node** (spatial replicate).
    So all *inferential* statistics (sem, 95 % CI, t-test, Cohen's d, TOST) are
    computed on the **per-node temporal-mean residual** → n = number of nodes
    (≈ 132).  The *descriptive* error magnitudes (rmse, mae, max_abs) are still
    taken over the full node×day pool, because they describe the typical error
    size, not a sampling distribution.  ``n`` is the inferential unit count;
    ``n_obs`` is the raw node×day count.

    Three complementary statistics are reported:

      1. One-sample t-test of H0: mean(r) = 0 (on node means).  Even at n≈132
         a small consistent bias can be "significant"; reported for completeness.

      2. Effect size  Cohen's d = mean / std (between-node).  Sample-size
         independent; |d| < 0.2 is conventionally a *negligible / small* effect.

      3. Equivalence test (TOST) against a practical margin EQUIV_MARGIN
         (default ±0.01 cm³/cm³, a typical soil-moisture sensor accuracy).  If
         the two one-sided tests both reject (p_tost < 0.05) the mean residual
         lies inside ±margin, i.e. it is *statistically equivalent to zero* —
         the proper way to demonstrate the error is practically insignificant.

    The final ``practically_negligible`` verdict is True when the residual is
    statistically equivalent to zero within ±EQUIV_MARGIN (TOST, p < 0.05).

    Returned columns (one row per layer + a final 'ALL' row):
      layer, layer_label, n, n_obs, mean, std, sem, rmse, mae, max_abs,
      mean_obs_VWC, rel_mean_pct, rel_rmse_pct, ci95_lo, ci95_hi,
      t_stat, p_value, cohens_d, equiv_margin, tost_p, equivalent_to_zero,
      practically_negligible
    """
    def _stats_for(unit_vals, raw_vals, obs, layer, label) -> dict:
        # unit_vals = per-node temporal-mean residuals (independent units)
        # raw_vals  = full node×day residual pool (descriptive magnitudes)
        u = unit_vals[np.isfinite(unit_vals)].astype(float)
        raw = raw_vals[np.isfinite(raw_vals)].astype(float)
        n = int(u.size)
        n_obs = int(raw.size)
        base = {'layer': layer, 'layer_label': label, 'n': n, 'n_obs': n_obs}
        if n < 2:
            base.update({k: np.nan for k in (
                'mean', 'std', 'sem', 'rmse', 'mae', 'max_abs',
                'mean_obs_VWC', 'rel_mean_pct', 'rel_rmse_pct',
                'ci95_lo', 'ci95_hi', 't_stat', 'p_value', 'cohens_d',
                'tost_p')})
            base.update({'equiv_margin': EQUIV_MARGIN,
                         'equivalent_to_zero': False,
                         'practically_negligible': False})
            return base

        # Inferential stats on the independent node-level units
        mean = float(np.mean(u))
        std  = float(np.std(u, ddof=1))            # between-node std
        sem  = std / np.sqrt(n)
        # Descriptive error magnitudes on the full node×day pool
        rmse = float(np.sqrt(np.mean(raw ** 2))) if n_obs else np.nan
        mae  = float(np.mean(np.abs(raw))) if n_obs else np.nan
        max_abs = float(np.max(np.abs(raw))) if n_obs else np.nan

        obs = obs[np.isfinite(obs)].astype(float)
        mean_obs = float(np.mean(obs)) if obs.size else np.nan
        rel_mean = 100.0 * mean / mean_obs if mean_obs else np.nan
        rel_rmse = 100.0 * rmse / mean_obs if mean_obs else np.nan

        # One-sample t-test (H0: mean = 0) on node means
        t_stat, p_value = _sps.ttest_1samp(u, 0.0)
        tcrit = _sps.t.ppf(0.975, df=n - 1)
        ci_lo = mean - tcrit * sem
        ci_hi = mean + tcrit * sem
        cohens_d = mean / std if std > 0 else np.nan

        # TOST equivalence test against ±EQUIV_MARGIN (α = 0.05)
        t_lo = (mean + EQUIV_MARGIN) / sem      # H0: mean ≤ −margin
        p_lo = _sps.t.sf(t_lo, df=n - 1)
        t_hi = (mean - EQUIV_MARGIN) / sem      # H0: mean ≥ +margin
        p_hi = _sps.t.cdf(t_hi, df=n - 1)
        tost_p = float(max(p_lo, p_hi))
        equivalent = bool(tost_p < 0.05)
        negligible = equivalent

        base.update({
            'mean': mean, 'std': std, 'sem': sem,
            'rmse': rmse, 'mae': mae, 'max_abs': max_abs,
            'mean_obs_VWC': mean_obs,
            'rel_mean_pct': rel_mean, 'rel_rmse_pct': rel_rmse,
            'ci95_lo': ci_lo, 'ci95_hi': ci_hi,
            't_stat': float(t_stat), 'p_value': float(p_value),
            'cohens_d': float(cohens_d) if np.isfinite(cohens_d) else np.nan,
            'equiv_margin': EQUIV_MARGIN, 'tost_p': tost_p,
            'equivalent_to_zero': equivalent,
            'practically_negligible': negligible})
        return base

    rows = []
    all_unit: list = []          # node means pooled over all layers
    all_raw: list = []           # full node×day pool over all layers
    all_obs: list = []
    per_node_all: dict = {}      # node -> list of residuals across all layers
    for L in DS_LAYERS:
        node_means, raw_vals, obs_vals = [], [], []
        for n in NODES:
            _d, _v = _layer_series_node(df, L, n, resid_col)
            if len(_v):
                vv = np.asarray(_v, dtype=float)
                vv = vv[np.isfinite(vv)]
                if vv.size:
                    node_means.append(float(np.mean(vv)))
                    raw_vals.extend(vv.tolist())
                    per_node_all.setdefault(n, []).extend(vv.tolist())
            _do, _vo = _layer_series_node(df, L, n, obs_col)
            if len(_vo):
                obs_vals.extend(_vo.tolist())
        unit_arr = np.asarray(node_means, dtype=float)
        raw_arr  = np.asarray(raw_vals, dtype=float)
        obs_arr  = np.asarray(obs_vals, dtype=float)
        all_raw.extend(raw_arr.tolist())
        all_obs.extend(obs_arr.tolist())
        rows.append(_stats_for(unit_arr, raw_arr, obs_arr, L, _layer_label(L)))

    # Pooled 'ALL' row: one mean residual per node (across all layers/days)
    all_unit = [float(np.mean(v)) for v in per_node_all.values() if len(v)]
    rows.append(_stats_for(np.asarray(all_unit, dtype=float),
                           np.asarray(all_raw, dtype=float),
                           np.asarray(all_obs, dtype=float),
                           'ALL', 'All layers (pooled)'))

    return pd.DataFrame(rows)


def _residual_series_per_layer(df: pd.DataFrame,
                               resid_col: str = 'resid_VWC_OW_DSSAT') -> dict:
    """Return {L: {'days': arr, 'mat': DataFrame(node→series)}} for residuals."""
    out: dict = {}
    for L in DS_LAYERS:
        cols = {}
        for n in NODES:
            d, v = _layer_series_node(df, L, n, resid_col)
            if len(d):
                cols[n] = pd.Series(v, index=d)
        if cols:
            mat = pd.DataFrame(cols)
            out[L] = {'days': mat.index.values, 'mat': mat}
    return out


# =============================================================================
# FIGURE — VWC residuals only (per layer) + statistical significance
# =============================================================================

def plot_vwc_residuals(df: pd.DataFrame, df_stats: pd.DataFrame) -> None:
    """One panel per DSSAT layer showing the VWC residual r = VWC_hgs − SW_DSSAT.

    Per panel:
      • Per-node residual time series (rainbow gradient, thin lines)
      • Mean residual ± 95 % confidence interval band (across nodes per day)
      • Zero reference line
      • Annotation with mean, RMSE, p-value and the significance verdict
    """
    res = _residual_series_per_layer(df)

    # Symmetric global y-limit so the zero line sits mid-panel everywhere.
    all_vals = []
    for L in res:
        all_vals.extend(res[L]['mat'].values.ravel().tolist())
    all_vals = np.asarray(all_vals, dtype=float)
    all_vals = all_vals[np.isfinite(all_vals)]
    _amax = (np.nanmax(np.abs(all_vals)) * 1.10) if all_vals.size else 0.01
    ylim = (-_amax, _amax)

    stats_by_layer = {row['layer']: row for _, row in df_stats.iterrows()}

    ncols = 3
    nrows = int(np.ceil(N_LAYERS / ncols))
    fig, axs = plt.subplots(nrows, ncols,
                            figsize=(7.6 * ncols, 5.6 * nrows),
                            sharex=False, sharey=False, squeeze=False)
    #fig.suptitle(
    #    'VWC residual  r = VWC$_{HGS}$ − SW$_{DSSAT}$  per DSSAT layer\n'
    #    f'(thin = per node;  red = mean ± 95 % CI;  '
    #    f'green band = ±{EQUIV_MARGIN:g} equivalence margin)',
    #    fontsize=12, y=0.995)

    legend_handles: list = []
    legend_labels:  list = []

    for li, L in enumerate(DS_LAYERS):
        row, col = divmod(li, ncols)
        ax = axs[row, col]
        ax.set_ylim(*ylim)

        ax.axhline(0.0, color='black', lw=1.0, ls='-', alpha=0.6, zorder=1)
        # Practical-equivalence band (±EQUIV_MARGIN) shaded for reference.
        ax.axhspan(-EQUIV_MARGIN, EQUIV_MARGIN, color='green',
                   alpha=0.06, zorder=0)
        ax.axhline(EQUIV_MARGIN, color='green', lw=0.7, ls='--', alpha=0.5)
        ax.axhline(-EQUIV_MARGIN, color='green', lw=0.7, ls='--', alpha=0.5)

        if L in res:
            days = res[L]['days']
            mat  = res[L]['mat']

            # per-node residual lines
            for n in mat.columns:
                ax.plot(days, mat[n].values,
                        color=_NODE_COLORS[n], lw=0.8, alpha=0.55)

            # mean ± 95 % CI across nodes at each day
            mean_t = mat.mean(axis=1).values
            std_t  = mat.std(axis=1, ddof=1).values
            n_t    = mat.count(axis=1).values.astype(float)
            with np.errstate(invalid='ignore', divide='ignore'):
                sem_t = std_t / np.sqrt(n_t)
                tcrit = np.where(n_t > 1,
                                 _sps.t.ppf(0.975, np.maximum(n_t - 1, 1)), 0.0)
                ci_t  = tcrit * sem_t
            p_band = ax.fill_between(days, mean_t - ci_t, mean_t + ci_t,
                                     color='red', alpha=0.20)
            line_mean, = ax.plot(days, mean_t, color='red', lw=2.0)
            if li == 0:
                legend_handles.extend([line_mean, p_band])
                legend_labels.extend(['Mean residual (across nodes)',
                                      '95 % CI of the mean'])

        # ── significance annotation ────────────────────────────────────────
        st = stats_by_layer.get(L)
        if st is not None and np.isfinite(st['mean']):
            if st['practically_negligible']:
                verdict = f'NEGLIGIBLE (equiv. to 0 within ±{EQUIV_MARGIN:g})'
                vcol = 'darkgreen'
            elif st['equivalent_to_zero']:
                verdict = 'equivalent to 0 (TOST), small bias'
                vcol = 'olive'
            else:
                verdict = f'bias > ±{EQUIV_MARGIN:g} margin'
                vcol = 'firebrick'
            txt = (f"mean = {st['mean']:+.2e}\n"
                   f"RMSE = {st['rmse']:.2e} ({st['rel_rmse_pct']:.1f}% of VWC)\n"
                   f"Cohen's d = {st['cohens_d']:.2f}\n"
                   f"TOST p = {st['tost_p']:.3f}  (±{EQUIV_MARGIN:g})\n"
                   f"{verdict}")
            _box = dict(boxstyle='round', facecolor='white',
                        edgecolor=vcol, alpha=0.88)
            ax.text(0.02, 0.97, txt, transform=ax.transAxes,
                    fontsize=7, va='top', ha='left', color=vcol, bbox=_box)

        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis='x', labelsize=7, labelbottom=True)
        ax.tick_params(axis='y', labelsize=7, labelleft=True)
        ax.ticklabel_format(axis='y', style='sci', scilimits=(-2, 2))
        ax.yaxis.get_offset_text().set_fontsize(6)

        ax.set_xlabel('Simulation time (Days)', fontsize=8)
        if col == 0:
            ax.set_ylabel('VWC residual  [-]', fontsize=8)

        ax.set_title(_layer_label(L), fontsize=9, fontweight='bold')
        ax.grid(True, alpha=0.25)

    for li in range(N_LAYERS, nrows * ncols):
        row, col = divmod(li, ncols)
        axs[row, col].axis('off')

    legend_handles.append(mlines.Line2D([0], [0], color='black', lw=1.0))
    legend_labels.append('Zero reference (r = 0)')

    _draw_bottom_legend_and_colorbar(
        fig, legend_handles, legend_labels,
        'per-node residual  |  mean ± 95% CI  |  zero line')

    out = os.path.join(OUT_DIR, 'fig_VWC_residuals.png')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved  {out}')


# =============================================================================
# FIGURE — VWC comparison (DSSAT realisations + HGS node bracket)
# =============================================================================

def plot_vwc_comparison(df: pd.DataFrame, df_avg: pd.DataFrame) -> None:
    """VWC/SW panel per DSSAT layer (residual-free).

    Per panel (single y-axis):
      • DSSAT SW_end per node (rainbow gradient lines)
      • HGS node bracket (min/max VWC_hgs_avg across all nodes, steelblue fill)
      • HGS area-weighted average (thick black line)

    Residuals are shown separately in ``fig_VWC_residuals.png``.
    """
    # ── global VWC limit ────────────────────────────────────────────────────
    all_vwc_left_vals: list = []
    for _L in DS_LAYERS:
        for _n in NODES:
            for _col in ('VWC_hgs_avg', 'SW_end_DSSAT'):
                _, _vc = _layer_series_node(df, _L, _n, _col)
                all_vwc_left_vals.extend(_vc[np.isfinite(_vc)].tolist())

    vwc_global_max = (max(all_vwc_left_vals) * 1.05) if all_vwc_left_vals else 0.5
    vwc_global_min = (min(all_vwc_left_vals) * 0.95) if all_vwc_left_vals else 0.0
    vwc_ylim = (vwc_global_min, vwc_global_max)

    # ── HGS node bracket data (min/max of VWC_hgs_avg across ALL nodes) ─────
    bracket_data: dict = {}   # {L: (days, vwc_min, vwc_max)}
    for _L in DS_LAYERS:
        _cols = {}
        for _n in NODES:
            _d, _v = _layer_series_node(df, _L, _n, 'VWC_hgs_avg')
            if len(_d):
                _cols[_n] = pd.Series(_v, index=_d)
        if _cols:
            _mat = pd.DataFrame(_cols)
            bracket_data[_L] = (_mat.index.values,
                                _mat.min(axis=1).values,
                                _mat.max(axis=1).values)

    # ── grid sized to the layer count ───────────────────────────────────────
    ncols = 3
    nrows = int(np.ceil(N_LAYERS / ncols))
    fig, axs = plt.subplots(nrows, ncols,
                            figsize=(7.6 * ncols, 5.6 * nrows),
                            sharex=False, sharey=False, squeeze=False)
    #fig.suptitle(
    #    'VWC/SW comparison: HGS node bracket (min/max across nodes) vs DSSAT SW realisations\n'
    #    '(solid = DSSAT SW_end per node;  black = HGS area-weighted avg)',
    #    fontsize=12, y=0.995)

    legend_handles: list = []
    legend_labels:  list = []

    for li, L in enumerate(DS_LAYERS):
        row, col = divmod(li, ncols)
        ax = axs[row, col]
        ax.set_ylim(*vwc_ylim)

        # ── HGS node bracket (min/max VWC_hgs_avg across all nodes) ─────────
        if L in bracket_data:
            _db, _vmin, _vmax = bracket_data[L]
            p_tb = ax.fill_between(_db, _vmin, _vmax, alpha=0.25,
                                   color='steelblue', label='_')
            if li == 0:
                legend_handles.append(p_tb)
                legend_labels.append('HGS node bracket (min/max across nodes)')

        # ── DSSAT SW_end realisations (solid lines per node) ───────────────
        for n in NODES:
            d_arr, sw_arr = _layer_series_node(df, L, n, 'SW_end_DSSAT')
            if len(d_arr) == 0:
                continue
            ax.plot(d_arr, sw_arr,
                    color=_NODE_COLORS[n], lw=1.0, alpha=0.75)

        # ── HGS area-weighted average ──────────────────────────────────────
        d_avg, v_avg = _layer_series_avg(df_avg, L, 'VWC_hgs_avg')
        if len(d_avg):
            line_avg, = ax.plot(d_avg, v_avg, color='black', lw=2.2, ls='-')
            if li == 0:
                legend_handles.append(line_avg)
                legend_labels.append('HGS area-weighted avg')

        # ── tick numbers on both axes of EVERY panel ───────────────────────
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis='x', labelsize=7, labelbottom=True)
        ax.tick_params(axis='y', labelsize=7, labelleft=True, colors='black')

        ax.set_xlabel('Simulation time (Days)', fontsize=8)
        if col == 0:
            ax.set_ylabel('VWC [-]', fontsize=8)

        ax.set_title(_layer_label(L), fontsize=9, fontweight='bold')
        ax.grid(True, alpha=0.25)

    # ── hide any unused panels ──────────────────────────────────────────────
    for li in range(N_LAYERS, nrows * ncols):
        row, col = divmod(li, ncols)
        axs[row, col].axis('off')

    # ── legend style indicator ──────────────────────────────────────────────
    legend_handles.append(mlines.Line2D([0], [0], color='gray', lw=1.5, ls='-'))
    legend_labels.append('DSSAT SW (per node)')

    _draw_bottom_legend_and_colorbar(fig, legend_handles, legend_labels,
                                     'HGS node bracket  |  area-avg  |  DSSAT SW')

    out = os.path.join(OUT_DIR, 'fig_VWC_comparison.png')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved  {out}')


# =============================================================================
# PLOT - VWC comparison (per-panel zoomed y-axis)
# =============================================================================

def plot_vwc_comparison_zoom(df: pd.DataFrame, df_avg: pd.DataFrame) -> None:
    """Same as plot_vwc_comparison but with per-panel (auto) y-limits.

    Each layer panel auto-scales its y-axis to the data actually plotted in
    that panel (DSSAT SW per node, HGS node bracket, HGS area-weighted avg),
    so every panel is zoomed as tightly as possible for maximum visibility.
    Saved as fig_VWC_comparison_zoom.png.
    """
    # ── HGS node bracket data (min/max of VWC_hgs_avg across ALL nodes) ─────
    bracket_data: dict = {}   # {L: (days, vwc_min, vwc_max)}
    for _L in DS_LAYERS:
        _cols = {}
        for _n in NODES:
            _d, _v = _layer_series_node(df, _L, _n, 'VWC_hgs_avg')
            if len(_d):
                _cols[_n] = pd.Series(_v, index=_d)
        if _cols:
            _mat = pd.DataFrame(_cols)
            bracket_data[_L] = (_mat.index.values,
                                _mat.min(axis=1).values,
                                _mat.max(axis=1).values)

    ncols = 3
    nrows = int(np.ceil(N_LAYERS / ncols))
    fig, axs = plt.subplots(nrows, ncols,
                            figsize=(7.6 * ncols, 5.6 * nrows),
                            sharex=False, sharey=False, squeeze=False)

    legend_handles: list = []
    legend_labels:  list = []

    for li, L in enumerate(DS_LAYERS):
        row, col = divmod(li, ncols)
        ax = axs[row, col]

        panel_vals: list = []

        # ── HGS node bracket (min/max VWC_hgs_avg across all nodes) ─────────
        if L in bracket_data:
            _db, _vmin, _vmax = bracket_data[L]
            p_tb = ax.fill_between(_db, _vmin, _vmax, alpha=0.25,
                                   color='steelblue', label='_')
            panel_vals.extend(_vmin[np.isfinite(_vmin)].tolist())
            panel_vals.extend(_vmax[np.isfinite(_vmax)].tolist())
            if li == 0:
                legend_handles.append(p_tb)
                legend_labels.append('HGS node bracket (min/max across nodes)')

        # ── DSSAT SW realisations (solid lines per node) ─────────────────
        for n in NODES:
            d_arr, sw_arr = _layer_series_node(df, L, n, 'SW_end_DSSAT')
            if len(d_arr) == 0:
                continue
            ax.plot(d_arr, sw_arr,
                    color=_NODE_COLORS[n], lw=1.0, alpha=0.75)
            panel_vals.extend(sw_arr[np.isfinite(sw_arr)].tolist())

        # ── HGS area-weighted average ───────────────────────────────
        d_avg, v_avg = _layer_series_avg(df_avg, L, 'VWC_hgs_avg')
        if len(d_avg):
            line_avg, = ax.plot(d_avg, v_avg, color='black', lw=2.2, ls='-')
            panel_vals.extend(v_avg[np.isfinite(v_avg)].tolist())
            if li == 0:
                legend_handles.append(line_avg)
                legend_labels.append('HGS area-weighted avg')

        # ── per-panel zoomed y-limits (tightest fit around this panel) ────
        if panel_vals:
            _lo = min(panel_vals)
            _hi = max(panel_vals)
            _pad = (_hi - _lo) * 0.05 if _hi > _lo else max(abs(_hi), 1e-6) * 0.05
            ax.set_ylim(_lo - _pad, _hi + _pad)

        # ── tick numbers on both axes of EVERY panel ───────────────────
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis='x', labelsize=7, labelbottom=True)
        ax.tick_params(axis='y', labelsize=7, labelleft=True, colors='black')

        ax.set_xlabel('Simulation time (Days)', fontsize=8)
        if col == 0:
            ax.set_ylabel('VWC [-]', fontsize=8)

        ax.set_title(_layer_label(L), fontsize=9, fontweight='bold')
        ax.grid(True, alpha=0.25)

    # ── hide any unused panels ───────────────────────────────────
    for li in range(N_LAYERS, nrows * ncols):
        row, col = divmod(li, ncols)
        axs[row, col].axis('off')

    # ── legend style indicator ──────────────────────────────────
    legend_handles.append(mlines.Line2D([0], [0], color='gray', lw=1.5, ls='-'))
    legend_labels.append('DSSAT SW (per node)')

    _draw_bottom_legend_and_colorbar(fig, legend_handles, legend_labels,
                                     'HGS node bracket  |  area-avg  |  DSSAT SW (zoomed y-axis)')

    out = os.path.join(OUT_DIR, 'fig_VWC_comparison_zoom.png')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved  {out}')


# =============================================================================
# PLOT — nflux applied vs WB nodal sink (zone-total ET verification)
# =============================================================================

def load_et_day_tables() -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Load the per-day ET summary and the per-node nflux contribution CSVs.

    Returns (df_sum, df_contrib).  df_contrib is None if the per-node CSV has
    not been generated yet (re-run diagnose_flux_loop_3d.py to create it).
    """
    df_sum = None
    df_contrib = None
    if os.path.isfile(ET_DAY_CSV):
        df_sum = pd.read_csv(ET_DAY_CSV)
    if os.path.isfile(NODE_CONTRIB_CSV):
        df_contrib = pd.read_csv(NODE_CONTRIB_CSV)
    return df_sum, df_contrib


def plot_nflux_vs_wb_nodal(df_sum: pd.DataFrame | None,
                           df_contrib: pd.DataFrame | None) -> None:
    """Zone-total ET verification figure (re-styled from diagnose_flux_loop_3d).

    Top panel — three grouped bars per day:
      • nflux total |ET|        (royalblue)
      • WB nodal total |ET|     (darkorange)
      • per-node stacked |ET|   (discretized node palette → bottom colorbar)
    Bottom panel — daily difference (nflux − WB_nodal).
    """
    if df_sum is None or df_sum.empty:
        print(f'  [nflux/WB] {ET_DAY_CSV} not found — skipping figure.')
        return

    days     = df_sum['hgs_day'].values.astype(float)
    nflux_mm = -df_sum['nflux_mm'].values          # negate → positive extraction
    wb_mm    = -df_sum['WB_nodal_mm'].values
    diff_mm  =  df_sum['diff_mm'].values

    fig = plt.figure(figsize=(16, 9))
    gs  = fig.add_gridspec(2, 1, height_ratios=[1.3, 0.7],
                           left=0.07, right=0.975, top=0.91, bottom=0.20,
                           hspace=0.32)
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1])
    #fig.suptitle(
    #    'Zone-total ET verification: nflux applied vs WB nodal sink rate'
    #    f'   ({len(NODES)} nodes)', fontsize=13, y=0.975)

    # ── ax0: three grouped bars per day ──────────────────────────────────────
    bw = 0.30
    ax0.bar(days - bw, nflux_mm, width=bw, color='royalblue',  alpha=0.85)
    ax0.bar(days,       wb_mm,   width=bw, color='darkorange', alpha=0.85)

    stacked_ok = False
    if df_contrib is not None and not df_contrib.empty:
        dc = df_contrib.set_index('hgs_day').reindex(df_sum['hgs_day'].values)
        bottom = np.zeros(len(days))
        for n in NODES:
            col = str(n)
            if col not in dc.columns:
                continue
            vals = np.nan_to_num(dc[col].values.astype(float))
            ax0.bar(days + bw, vals, bottom=bottom, width=bw,
                    color=_NODE_COLORS[n], alpha=0.9, linewidth=0)
            bottom += vals
        stacked_ok = True
    else:
        print('  [nflux/WB] nflux_node_contrib_3d.csv not found — '
              'per-node stacked bar omitted (re-run diagnose_flux_loop_3d.py).')

    ax0.axhline(0, color='k', lw=0.5, ls=':')
    ax0.set_ylabel('Total daily ET  [mm]', fontsize=11)
    ax0.set_xlabel('Simulation time (Days)', fontsize=10)
    ax0.set_title('A', fontsize=9, loc='left')
    ax0.grid(True, alpha=0.25, axis='y')
    ax0.tick_params(labelsize=9)

    # ── ax1: difference bars ─────────────────────────────────────────────────
    dcolors = ['steelblue' if v >= 0 else 'tomato' for v in diff_mm]
    ax1.bar(days, diff_mm, color=dcolors, alpha=0.85, width=0.7)
    ax1.axhline(0, color='k', lw=0.7, ls=':')
    ax1.set_ylabel('Difference [mm]', fontsize=11)
    ax1.set_xlabel('Simulation time (Days)', fontsize=11)
    ax1.set_title('B', fontsize=9, loc='left')
    ax1.grid(True, alpha=0.25, axis='y')
    ax1.tick_params(labelsize=9)
    rms = float(np.sqrt(np.nanmean(diff_mm ** 2)))
    ax1.text(0.98, 0.92, f'RMS = {rms:.4f} mm', transform=ax1.transAxes,
             fontsize=10, ha='right', va='top',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    # ── bottom strip: compact legend + discretized node colorbar ─────────────
    handles = [mpatches.Patch(color='royalblue',  label='nflux total [DSSAT ET]'),
               mpatches.Patch(color='darkorange', label='WB nodal [HGS ET]')]
    if stacked_ok:
        handles.append(mpatches.Patch(
            color='0.6', label='per-node stacked |ET| (colours below)'))
    fig.legend(handles=handles, loc='lower center',
               bbox_to_anchor=(0.5, 0.105), ncol=len(handles),
               fontsize=11, frameon=True, framealpha=0.92)
    cax = fig.add_axes([0.25, 0.05, 0.50, 0.022])
    _add_node_colorbar(fig, cax, 11)

    out = os.path.join(OUT_DIR, 'fig_nflux_vs_wb_nodal.png')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved  {out}')


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    print(f'Repo root        : {REPO_ROOT}')
    print(f'Output directory : {OUT_DIR}')
    print(f'Nodes            : {len(NODES)}   Layers: {N_LAYERS}')

    # ── residual statistics (one-sample t-test of mean = 0) ─────────────────
    print('\nComputing residual statistics ...')
    df_stats = compute_residual_stats(DF)
    stats_csv = os.path.join(OUT_DIR, 'residual_stats.csv')
    df_stats.to_csv(stats_csv, index=False)
    print(f'  Saved  {stats_csv}')
    with pd.option_context('display.float_format', lambda v: f'{v:.3e}'):
        print(df_stats[['layer_label', 'n', 'n_obs', 'mean', 'rmse',
                        'rel_rmse_pct', 'cohens_d', 'tost_p',
                        'equivalent_to_zero',
                        'practically_negligible']].to_string(index=False))

    print('\nGenerating figures ...')
    plot_vwc_comparison(DF, DF_AVG)
    plot_vwc_comparison_zoom(DF, DF_AVG)
    plot_vwc_residuals(DF, df_stats)
    df_et_sum, df_et_contrib = load_et_day_tables()
    plot_nflux_vs_wb_nodal(df_et_sum, df_et_contrib)
    print('Done.')


if __name__ == '__main__':
    main()
