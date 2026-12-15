"""
1_d_FSM_vis.py — figures for the 1-D lysimeter coupled with one DSSAT column
per surface node (Coupled_1D_9_areas_*: 9 nodal columns, one treatment).
Copy of FSM_Visulize.py with two figures adapted to this model, in which all
nodal columns are identical.  The model folder is set in the CONFIGURATION
block below (MODEL_DIR_NAME) or on the command line.

Figures (written to analysis/<OUT_DIR_NAME>/figures_v2/):
  fig_VWC_comparison_residuals.png  per layer: HGS vs coupled DSSAT soil water
                                    (means over the nodal columns, no range
                                    bands) and the stand-alone DSSAT run, with
                                    a residual strip (HGS − coupled DSSAT), the
                                    ±0.01 equivalence band and layer statistics
  fig_vwc_presentation.png         same VWC comparison, five columns on a
                                    wider 16:9 canvas
  fig_nflux_vs_wb_nodal.png         ET handed to HGS, stacked by nodal column
                                    (one colour per node id), vs ET removed by
                                    HGS; residuals below
  fig_growth_timeseries.png         crop growth: stand-alone vs coupled columns
  fig_evaluate_summary.png          end-of-season outcomes, stand-alone vs columns
  fig_spatial_yield.png             end-of-season outcomes mapped on the HGS
                                    control-volume polygons (only if
                                    coupled_3d_diagnostic_v3.csv exists)

Data pipeline
-------------
  * flux-loop tables via just_figures_for_3_D_flux_loop.load_audit_tables /
    load_et_day_tables (flux_loop_audit_3d*.csv, et_day_summary_3d.csv,
    nflux_node_contrib_3d.csv) and residual_stats.csv (or
    compute_residual_stats if the CSV is absent);
  * stand-alone DSSAT soil water via stand_alone_diagnostic.parse_dssat_soilwat
    (SoilWat.OUT of the stand-alone wheat run);
  * crop data via the existing readers of yield_cross_reference_3_d_diagnostic
    (read_plantgro / read_measured / read_evaluate / discover_nodes);
  * the spatial map merges two already-processed inputs — the mapping
    shapefile model_2d_cvs.shp and coupled_3d_diagnostic_v3.csv — exactly as
    spatial_yeild_analysis.py does (that script runs at import, so its merge
    is repeated here rather than imported).  It shows the same five variables
    as fig_evaluate_summary; grain number and harvest index are not in that
    CSV and come from the per-column Evaluate.OUT already read for the bars.
No raw HGS/DSSAT output parsing is written in this file.

Usage:  python 1_d_FSM_vis.py [MODEL_DIR_NAME] [OUT_DIR_NAME]
        (run diagnose_flux_loop_3d.py for the same model first: it writes the
        tables read here)
"""

from __future__ import annotations

import os
import sys
from textwrap import fill

# =============================================================================
# CONFIGURATION
# =============================================================================
# Coupled model folder under model/ ...
MODEL_DIR_NAME = 'Coupled_1D_9_areas_20261123'
# ... and the folder under analysis/ that holds its diagnostic tables
# (None = same name as the model folder).
OUT_DIR_NAME = None

# Command-line override:  python 1_d_FSM_vis.py <MODEL_DIR_NAME> [<OUT_DIR_NAME>]
if len(sys.argv) > 1 and sys.argv[1]:
    MODEL_DIR_NAME, OUT_DIR_NAME = sys.argv[1], None
if len(sys.argv) > 2 and sys.argv[2]:
    OUT_DIR_NAME = sys.argv[2]
OUT_DIR_NAME = OUT_DIR_NAME or MODEL_DIR_NAME
# just_figures_for_3_D_flux_loop loads its tables at import: the folders are
# handed over through the environment, so they must be set before that import.
os.environ['FSM_MODEL'] = MODEL_DIR_NAME
os.environ['FSM_OUT'] = OUT_DIR_NAME

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'corrected_scripts'))

import viz_style as V                                        # noqa: E402
import just_figures_for_3_D_flux_loop as J                   # noqa: E402
import yield_cross_reference_3_d_diagnostic as Y3            # noqa: E402
import stand_alone_diagnostic as SA                          # noqa: E402

# DSSAT column folders of the selected model (the module default is coupled_FSM)
Y3.COUPLED_BASE = Y3.REPO_ROOT / 'model' / MODEL_DIR_NAME / 'dssat'

OUT_DIR = os.path.join(J.OUT_DIR, 'figures_v2')
MODEL = J.MODEL_DIR_NAME
SOURCE = (f'Source: {MODEL} — flux_loop_audit_3d*.csv / et_day_summary_3d.csv / '
          f'coupled_3d_diagnostic_v3.csv in analysis/{J.OUT_DIR_NAME}; DSSAT '
          'PlantGro/Evaluate.OUT per column')
EQUIV = J.EQUIV_MARGIN


# =============================================================================
# helpers on the audit tables
# =============================================================================

def _node_matrix(df: pd.DataFrame, L: int, col: str):
    """(days, node×day matrix) for one layer/column over all nodes."""
    sub = df.xs(L, level='layer')[col].unstack('node').sort_index()
    return sub.index.to_numpy(float), sub.to_numpy(float).T


def _area_avg(df_avg: pd.DataFrame, L: int, col: str):
    sub = df_avg.xs(L, level='layer').sort_index()
    return sub.index.to_numpy(float), sub[col].to_numpy(float)


def _residual_stats(df: pd.DataFrame) -> pd.DataFrame:
    p = os.path.join(J.OUT_DIR, 'residual_stats.csv')
    if os.path.exists(p):
        return pd.read_csv(p)
    return J.compute_residual_stats(df)


def _top_sheet() -> int | None:
    """Highest porous-medium sheet, from the model's mapping file (the same
    'hnsdb' table diagnose_flux_loop_3d.py uses); None if it is unavailable."""
    import pickle
    p = os.path.join(J.BASE_DIR, 'mapping', 'mapping_pkl.p')
    try:
        with open(p, 'rb') as fh:
            return int(max(int(k) for k in pickle.load(fh)['hnsdb'].keys()))
    except (OSError, KeyError, ValueError, pickle.UnpicklingError):
        return None


def _layer_title(L: int, top_sheet: int | None) -> str:
    """'Layer 1 (Sheet 25–24) [0–5 cm]': layer L lies between HGS node sheets
    top_sheet + 1 − L and top_sheet − L."""
    dz = [J.TH_CM[k] for k in sorted(J.TH_CM)] if J.TH_CM else None
    sheets = (top_sheet + 1 - L, top_sheet - L) if top_sheet is not None else None
    return V.layer_title(L, sheets=sheets, dz_cm=dz)


# =============================================================================
# 1. Integrated VWC comparison + residuals (+ stand-alone DSSAT)
# =============================================================================

# Legend wording for this coupled-model figure only; other visualization
# scripts keep the viz_style defaults (V.LEG_*).
LEG_HGS_SWC = 'Soil water content in HGS half of HGS-DSSAT'
LEG_DSSAT_SWC = 'Soil water content in DSSAT half of HGS-DSSAT'
LEG_RESID = 'Coupled model residual'

def load_standalone_sw() -> pd.DataFrame | None:
    """Stand-alone DSSAT soil water per layer (SW1D … SW9D), indexed by DAS."""
    p = SA.DSSAT_DIR / 'SoilWat.OUT'
    if not p.exists():
        print(f'  [WARN] {p} missing - stand-alone soil water is not drawn')
        return None
    return SA.parse_dssat_soilwat(p).set_index('DAS')


def fig_vwc_comparison_residuals(df: pd.DataFrame, df_avg: pd.DataFrame,
                                 sa_sw: pd.DataFrame | None) -> None:
    layers = sorted(df.index.get_level_values('layer').unique())
    stats = _residual_stats(df)
    stats = stats[stats['layer'].astype(str) != 'ALL'].copy()
    stats['layer'] = stats['layer'].astype(int)
    stats = stats.set_index('layer')
    n_nodes = df.index.get_level_values('node').nunique()
    top_sheet = _top_sheet()

    fig, main_axes, res_axes, _ = V.layer_grid(len(layers), legend_rows_n=3,
                                               share_main_y=False)
    sa_drawn = False
    for ax, axr, L in zip(main_axes, res_axes, layers):
        d, S = _node_matrix(df, L, 'SW_end_DSSAT')
        _, _, s_mean = V.nan_env(S)
        da, h_avg = _area_avg(df_avg, L, 'VWC_hgs_avg')
        shown = [h_avg, s_mean]
        col = f'SW{L}D'
        if sa_sw is not None and col in sa_sw.columns:
            # stand-alone value of the DSSAT day that belongs to each HGS day
            # (dssat_das of the audit table), i.e. the same day as SW_end_DSSAT
            _, das = _area_avg(df_avg, L, 'dssat_das')
            sa = sa_sw[col].reindex(das.astype(int)).to_numpy(float)
            ax.plot(da, sa, color=V.C_BASELINE, lw=1.6)
            shown.append(sa)
            sa_drawn = True
        ax.plot(da, h_avg, color=V.HGS_SHADES[0], lw=1.8)
        ax.plot(d, s_mean, color=V.DSSAT_SHADES[0], lw=1.8, ls='--')
        lo = np.nanmin(np.concatenate(shown))
        hi = np.nanmax(np.concatenate(shown))
        pad = 0.06 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)                      # own y-limits (zoom)

        axr.axhspan(-EQUIV, EQUIV, color='#2e8b57', alpha=0.10, lw=0)
        dr, r_avg = _area_avg(df_avg, L, 'resid_VWC_OW_DSSAT')
        axr.plot(dr, r_avg, color='black', lw=1.1)
        axr.axhline(0, color='black', lw=0.5)
        if L in stats.index:
            st = stats.loc[L]
            verdict = 'within ±0.01' if bool(st.get('practically_negligible', False)) else 'exceeds ±0.01'
            axr.text(0.99, 0.05, f'RMSE {st["rmse"]:.4f} ({st["rel_rmse_pct"]:.1f} %), {verdict}',
                     transform=axr.transAxes, ha='right', va='bottom', color='#333333')
        ax.set_title(_layer_title(L, top_sheet), loc='left', fontweight='bold')
    rmax = float(np.nanmax(np.abs(df_avg['resid_VWC_OW_DSSAT'].to_numpy(float))))
    V.sym_axis(res_axes[0], max(rmax, 1.5 * EQUIV))          # shared by all strips

    dssat_handles = [Line2D([], [], color=V.DSSAT_SHADES[0], lw=1.8, ls='--')]
    dssat_labels = [f'{LEG_DSSAT_SWC}']
    if sa_drawn:
        dssat_handles.append(Line2D([], [], color=V.C_BASELINE, lw=1.6))
        dssat_labels.append('DSSAT stand-alone soil water content')
    V.legend_rows(fig, [
        ([Line2D([], [], color=V.HGS_SHADES[0], lw=1.8)],
         [f'{LEG_HGS_SWC}']),
        (dssat_handles, dssat_labels),
        ([Line2D([], [], color='black', lw=1.1), Patch(facecolor='#2e8b57', alpha=0.2)],
         [LEG_RESID, f'±{EQUIV} equivalence margin']),
    ], x=0.06)
    ok = [int(L) for L in stats.index if bool(stats.loc[L, 'practically_negligible'])]
    out = [int(L) for L in stats.index if L not in ok]
    lead = (f'Soil water in HGS and coupled DSSAT per layer, means over the {n_nodes} identical '
            'nodal columns (y-axes zoomed per layer; residual strips share one scale)'
            + (', with the stand-alone DSSAT run for reference.  ' if sa_drawn else '.  ')
            + (f'Layers {", ".join(map(str, out))} exceed the ±{EQUIV} margin; ' if out else '')
            + (f'layers {", ".join(map(str, ok))} are statistically equivalent to zero '
               'residual (TOST).' if ok else 'no layer is within the margin.'))
    V.finish(fig, f'{MODEL} — soil water per layer: HGS ↔ coupled DSSAT ({n_nodes} nodal '
             'columns) and stand-alone DSSAT', lead,
             os.path.join(OUT_DIR, 'fig_VWC_comparison_residuals.png'), SOURCE)


def fig_vwc_presentation(df: pd.DataFrame, df_avg: pd.DataFrame,
                         sa_sw: pd.DataFrame | None) -> None:
    layers = sorted(df.index.get_level_values('layer').unique())
    stats = _residual_stats(df)
    stats = stats[stats['layer'].astype(str) != 'ALL'].copy()
    stats['layer'] = stats['layer'].astype(int)
    stats = stats.set_index('layer')
    n_nodes = df.index.get_level_values('node').nunique()
    top_sheet = _top_sheet()

    fig, main_axes, res_axes, _ = V.layer_grid(len(layers), ncols=5,
                                               legend_rows_n=3,
                                               share_main_y=False)
    fig.set_size_inches(25.6, 14.4)
    sa_drawn = False
    for ax, axr, L in zip(main_axes, res_axes, layers):
        d, S = _node_matrix(df, L, 'SW_end_DSSAT')
        _, _, s_mean = V.nan_env(S)
        da, h_avg = _area_avg(df_avg, L, 'VWC_hgs_avg')
        shown = [h_avg, s_mean]
        col = f'SW{L}D'
        if sa_sw is not None and col in sa_sw.columns:
            # Match the stand-alone DSSAT day to the audit table's DSSAT day.
            _, das = _area_avg(df_avg, L, 'dssat_das')
            sa = sa_sw[col].reindex(das.astype(int)).to_numpy(float)
            ax.plot(da, sa, color=V.C_BASELINE, lw=1.6)
            shown.append(sa)
            sa_drawn = True
        ax.plot(da, h_avg, color=V.HGS_SHADES[0], lw=1.8)
        ax.plot(d, s_mean, color=V.DSSAT_SHADES[0], lw=1.8, ls='--')
        lo = np.nanmin(np.concatenate(shown))
        hi = np.nanmax(np.concatenate(shown))
        pad = 0.06 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)

        axr.axhspan(-EQUIV, EQUIV, color='#2e8b57', alpha=0.10, lw=0)
        dr, r_avg = _area_avg(df_avg, L, 'resid_VWC_OW_DSSAT')
        axr.plot(dr, r_avg, color='black', lw=1.1)
        axr.axhline(0, color='black', lw=0.5)
        if L in stats.index:
            st = stats.loc[L]
            verdict = 'within ±0.01' if bool(st.get('practically_negligible', False)) else 'exceeds ±0.01'
            axr.text(0.99, 0.05, f'RMSE {st["rmse"]:.4f} ({st["rel_rmse_pct"]:.1f} %), {verdict}',
                     transform=axr.transAxes, ha='right', va='bottom', color='#333333')
        ax.set_title(_layer_title(L, top_sheet), loc='left', fontweight='bold')
    rmax = float(np.nanmax(np.abs(df_avg['resid_VWC_OW_DSSAT'].to_numpy(float))))
    V.sym_axis(res_axes[0], max(rmax, 1.5 * EQUIV))

    dssat_handles = [Line2D([], [], color=V.DSSAT_SHADES[0], lw=1.8, ls='--')]
    dssat_labels = [f'{LEG_DSSAT_SWC}']
    if sa_drawn:
        dssat_handles.append(Line2D([], [], color=V.C_BASELINE, lw=1.6))
        dssat_labels.append('DSSAT stand-alone soil water content')
    outer = main_axes[0].get_subplotspec().get_topmost_subplotspec().get_gridspec()
    legend_ax = fig.add_subplot(outer[-1])
    legend_ax.set_axis_off()
    legend_ax.legend(
        [Line2D([], [], color=V.HGS_SHADES[0], lw=1.8), *dssat_handles,
         Line2D([], [], color='black', lw=1.1),
         Patch(facecolor='#2e8b57', alpha=0.2)],
        [fill(label, width=32) for label in
         [LEG_HGS_SWC, *dssat_labels, LEG_RESID, f'±{EQUIV} equivalence margin']],
        loc='center left', ncol=1, frameon=False, borderaxespad=0,
        labelspacing=1.2)
    ok = [int(L) for L in stats.index if bool(stats.loc[L, 'practically_negligible'])]
    out = [int(L) for L in stats.index if L not in ok]
    lead = (f'Soil water in HGS and coupled DSSAT per layer, means over the {n_nodes} identical '
            'nodal columns (y-axes zoomed per layer; residual strips share one scale)'
            + (', with the stand-alone DSSAT run for reference.  ' if sa_drawn else '.  ')
            + (f'Layers {", ".join(map(str, out))} exceed the ±{EQUIV} margin; ' if out else '')
            + (f'layers {", ".join(map(str, ok))} are statistically equivalent to zero '
               'residual (TOST).' if ok else 'no layer is within the margin.'))
    V.finish(fig, f'{MODEL} — soil water per layer: HGS ↔ coupled DSSAT ({n_nodes} nodal '
             'columns) and stand-alone DSSAT', lead,
             os.path.join(OUT_DIR, 'fig_vwc_presentation.png'), SOURCE)


# =============================================================================
# 2. nflux vs WB nodal (ET stacked by nodal column)
# =============================================================================

def _node_colors(n: int) -> list:
    """One qualitative colour per nodal column (categories, not ordered data)."""
    return [plt.get_cmap('tab10')(i) for i in range(n)]


def fig_nflux_vs_wb(df_sum: pd.DataFrame, df_contrib: pd.DataFrame | None) -> None:
    df_sum = df_sum.set_index('hgs_day') if 'hgs_day' in df_sum.columns else df_sum
    days = df_sum.index.values.astype(float)
    nflux = -df_sum['nflux_mm'].values
    wb = -df_sum['WB_nodal_mm'].values
    diff = df_sum['diff_mm'].values
    rms = float(np.sqrt(np.nanmean(diff ** 2)))
    mx = float(np.nanmax(np.abs(diff)))

    # per-node contributions to the field total [mm d-1]; they must add up to nflux
    cols, mat = [], None
    if df_contrib is not None:
        c = df_contrib.set_index('hgs_day') if 'hgs_day' in df_contrib.columns else df_contrib
        cols = sorted(c.columns, key=lambda s: int(s))
        mat = c[cols].reindex(df_sum.index).to_numpy(float)          # day × node
        gap = float(np.nanmax(np.abs(np.nansum(mat, axis=1) - nflux)))
        if len(cols) > 10 or gap > 1e-6 * max(1.0, float(np.nanmax(nflux))):
            print(f'  [WARN] nodal contributions not usable ({len(cols)} nodes, sum differs '
                  f'from the total by {gap:.2e} mm) - total bars drawn instead')
            mat = None
    else:
        print('  [WARN] nflux_node_contrib_3d.csv missing - total bars drawn instead')

    W = 12.0
    _, fig_h, gs_kw = V.stack_layout(W, [3.4, 1.7], legend_rows_n=2, row_gap_in=0.50,
                                     head_in=0.40)
    fig, (axA, axB) = plt.subplots(2, 1, figsize=(W, fig_h), sharex=True,
                                   gridspec_kw=dict(left=0.10, right=0.98, **gs_kw))

    tick = Line2D([], [], color='black', lw=0, marker='_', ms=9, mew=1.4)
    key = None                                    # colour key of the nodal columns
    if mat is not None:
        colors = _node_colors(len(cols))
        base = np.zeros(len(days))
        for j in range(len(cols)):
            v = np.nan_to_num(mat[:, j])
            axA.bar(days, v, width=0.8, bottom=base, color=colors[j], linewidth=0)
            base += v
        heading = 'DSSAT ET applied to HGS nodal columns, node id:'
        et_row = ([Line2D([], [], lw=0)], [heading])
        key = ([Patch(facecolor=cl) for cl in colors], list(cols), heading)
        share = np.nansum(mat, axis=0) / np.nansum(mat)
        how = (f'stacked bars, one colour per nodal column; the columns contribute '
               f'{100 * share.min():.1f}–{100 * share.max():.1f} % of the seasonal total')
    else:
        axA.bar(days, nflux, width=0.8, color=V.C_DSSAT, alpha=0.85)
        et_row = ([Patch(facecolor=V.C_DSSAT, alpha=0.85)],
                  ['DSSAT ET applied to HGS (nflux, total)'])
        how = 'bars'
    axA.plot(days, wb, color='black', lw=0, marker='_', ms=7, mew=1.2)
    axA.set_ylabel('Daily ET  [mm d$^{-1}$]')
    axA.set_ylim(bottom=0)
    axA.grid(axis='x', visible=False)
    V.panel_letter(axA, 'A')
    V.legend_rows(fig, [([tick], ['HGS ET removed (nodal water balance)']), et_row], x=0.10)
    if key is not None:
        # compact colour key on the second legend row, right of its heading
        fs = plt.rcParams['legend.fontsize']
        x_key = 0.10 + ((1.8 + 0.8) * fs / 72.0 + V.text_len_in(key[2], fs) + 0.15) / W
        fig.legend(key[0], key[1], loc='upper left', ncol=len(key[0]), frameon=False,
                   bbox_to_anchor=(x_key, 1 - (0.2 + 1.75 * fs / 72.0) / fig_h),
                   borderaxespad=0.0, borderpad=0.0, columnspacing=0.9,
                   handlelength=1.2, handletextpad=0.4)

    axB.bar(days, diff * 1e5, width=0.8,
            color=np.where(diff >= 0, V.C_HGS, '#c0392b'), alpha=0.85)
    axB.axhline(0, color='black', lw=0.6)
    V.zero_axis(axB, diff * 1e5)
    axB.set_ylabel('Residuals\n[10$^{-5}$ mm]')
    axB.set_xlabel(V.X_TIME)
    axB.set_title(f'RMS = {rms:.2e} mm   max |Δ| = {mx:.2e} mm', loc='right')
    axB.grid(axis='x', visible=False)
    V.panel_letter(axB, 'B')
    fig.align_ylabels([axA, axB])
    lead = (f'The daily ET sink written for HGS ({how}) is reproduced by the HGS nodal water '
            f'balance (ticks) to RMS {rms:.1e} mm (B).')
    V.finish(fig, f'{MODEL} — ET hand-off DSSAT → HGS by nodal column', lead,
             os.path.join(OUT_DIR, 'fig_nflux_vs_wb_nodal.png'), SOURCE)


# =============================================================================
# 3./4. Crop figures (stand-alone vs 132 coupled columns)
# =============================================================================

GROWTH_SHORT = {'LAID': 'Leaf area index', 'CWAD': 'Above-ground biomass',
                'T#AD': 'Tiller number'}
EVAL_SHORT = {'HWAMS': 'Grain yield', 'H#AMS': 'Grain number', 'HIAMS': 'Harvest index',
              'VN%MS': 'Vegetative N', 'HINMS': 'N harvest index'}


def load_crop_data() -> dict | None:
    nodes = Y3.discover_nodes(Y3.COUPLED_BASE)
    if not nodes:
        print('  [WARN] no coupled node folders with PlantGro/Evaluate.OUT')
        return None
    sa = Y3.read_plantgro(Y3.STANDALONE_DIR / 'PlantGro.OUT')
    meas = Y3.read_measured(Y3.MEASURED_FILE, trno=1)
    doy_to_das = sa.dropna(subset=['DOY', 'DAS']).set_index('DOY')['DAS']
    meas['DAS'] = meas['DOY'].map(doy_to_das)
    node_growth = {p.name: Y3.read_plantgro(p / 'PlantGro.OUT') for p in nodes}
    node_eval = {p.name: Y3.read_evaluate(p / 'Evaluate.OUT') for p in nodes}
    eval_sa = Y3.read_evaluate(Y3.STANDALONE_DIR / 'Evaluate.OUT')
    return dict(sa=sa, meas=meas, node_growth=node_growth, node_eval=node_eval,
                eval_sa=eval_sa, n=len(nodes))


def fig_growth(C: dict) -> None:
    abbrevs = list(Y3.GROWTH_VARS)
    W = 10.0
    _, fig_h, gs_kw = V.stack_layout(W, [2.6] * len(abbrevs), row_gap_in=0.55,
                                     bottom_in=0.70)
    fig, axes = plt.subplots(len(abbrevs), 1, figsize=(W, fig_h), sharex=True,
                             gridspec_kw=dict(left=0.11, right=0.86, **gs_kw))
    xmax, finals = 0.0, {}
    for ax, letter, abbr in zip(axes, V.PANEL_LETTERS, abbrevs):
        sa = C['sa']
        mat = Y3.build_growth_matrix(C['node_growth'], abbr)
        ax.plot(sa['DAS'], sa[abbr], color=V.C_BASELINE, lw=1.8)
        xmax = max(xmax, float(sa['DAS'].max()))
        if not mat.empty:
            das = mat.index.to_numpy(float)
            mean, lo, hi = mat.mean(axis=1), mat.min(axis=1), mat.max(axis=1)
            ax.fill_between(das, lo, hi, color=V.C_DSSAT, alpha=0.18, lw=0)
            ax.plot(das, mean, color=V.C_DSSAT, lw=1.8, ls='--')
            xmax = max(xmax, float(das.max()))
            if abbr == 'CWAD':
                finals['coupled'] = float(mean.iloc[-1])
        if abbr in C['meas'].columns:
            m = C['meas'].dropna(subset=['DAS', abbr])
            ax.plot(m['DAS'], m[abbr], 'o', color=V.C_MEASURED, ms=5.5, mfc='white', mew=1.3)
        if abbr == 'CWAD':
            finals['stand-alone'] = float(sa.dropna(subset=[abbr])[abbr].iloc[-1])
            cwad_ax = ax
        ax.set_ylabel(f'{abbr}  [{Y3.GROWTH_UNITS[abbr]}]')
        ax.set_title(GROWTH_SHORT.get(abbr, abbr), loc='left')
        ax.set_ylim(bottom=0)
        V.panel_letter(ax, letter)
    axes[-1].set_xlabel(V.X_TIME)
    axes[-1].set_xlim(right=xmax + 1)
    ann_w = V.end_labels(cwad_ax, xmax, [
        (f'{lab}: {finals[lab]:.0f}', finals[lab], col)
        for lab, col in (('stand-alone', V.C_BASELINE), ('coupled', V.C_DSSAT))])
    fig.subplots_adjust(right=1 - (ann_w + 0.25) / W)       # room for the end labels
    fig.align_ylabels(axes)
    V.legend_rows(fig, [([Line2D([], [], color=V.C_BASELINE, lw=1.8),
                          Line2D([], [], color=V.C_DSSAT, lw=1.8, ls='--'),
                          Patch(facecolor=V.C_DSSAT, alpha=0.25),
                          Line2D([], [], color=V.C_MEASURED, marker='o', mfc='white', ls='none')],
                         ['Stand-alone DSSAT', f'Coupled mean over {C["n"]} columns',
                          'Coupled min…max over columns', 'Measured'])], x=0.11)
    ratio = 100 * finals['coupled'] / finals['stand-alone']
    lead = (f'Crop growth of the {C["n"]} coupled columns (dashed mean, shaded range) vs the '
            f'stand-alone run (solid): final biomass reaches {ratio:.0f} % of stand-alone, with '
            'a narrow spread between columns.')
    V.finish(fig, f'{MODEL} — crop growth, coupled columns vs stand-alone DSSAT', lead,
             os.path.join(OUT_DIR, 'fig_growth_timeseries.png'), SOURCE)


def fig_evaluate(C: dict) -> None:
    abbrevs = list(Y3.EVAL_VARS)
    cats = list(V.EVAL_COLORS)
    width = 0.8 / len(cats)
    W = 15.0
    fs0 = V.print_fs(W)
    foot = 'Abbreviations:  ' + V.wrap_items(
        [f'{a} = {Y3.EVAL_VARS[a]}' for a in abbrevs], fs0,
        0.93 * W - V.text_len_in('Abbreviations:  ', fs0))
    bottom_in = 0.60 + (foot.count('\n') + 1) * 1.3 * fs0 / 72 + 0.25
    _, fig_h, gs_kw = V.stack_layout(W, [3.4], bottom_in=bottom_in, head_in=0.50)
    fig, axes = plt.subplots(1, len(abbrevs), figsize=(W, fig_h),
                             gridspec_kw=dict(left=0.06, right=0.99, wspace=0.60,
                                              top=gs_kw['top'], bottom=gs_kw['bottom']))
    ratio = {}
    for ax, letter, abbr in zip(axes, V.PANEL_LETTERS, abbrevs):
        st = Y3.eval_stats(C['node_eval'], abbr)
        sa_val = C['eval_sa'].get(abbr, np.nan)
        vals = [sa_val, st['mean'], st['max'], st['min']]
        dec = Y3.EVAL_DECIMALS.get(abbr, 3)
        top = 0.0
        for ci, (v, c) in enumerate(zip(vals, V.EVAL_COLORS.values())):
            if pd.isna(v):
                continue
            xp = (ci - (len(cats) - 1) / 2) * width
            ax.bar(xp, v, width, color=c, edgecolor='white', linewidth=0.6)
            ax.annotate(f'{v:.{dec}f}', xy=(xp, v), xytext=(0, 2), textcoords='offset points',
                        ha='center', va='bottom', rotation=90, color='#333333')
            top = max(top, v)
        if np.isfinite(sa_val) and sa_val > 0 and np.isfinite(st['mean']):
            ratio[abbr] = 100 * st['mean'] / sa_val
        ax.set_ylim(0, top * 1.4 if top > 0 else 1)
        ax.set_xticks([0])
        ax.set_xticklabels([f'{C["n"]} coupled columns\nvs stand-alone'])
        ax.set_ylabel(f'{abbr}  [{Y3.EVAL_UNITS[abbr]}]')
        ax.set_title(EVAL_SHORT.get(abbr, abbr))
        ax.grid(axis='x', visible=False)
        V.panel_letter(ax, letter)
    V.legend_rows(fig, [([Patch(facecolor=c) for c in V.EVAL_COLORS.values()],
                         [f'{k} DSSAT' if k == 'Stand-alone' else f'{k} over columns'
                          for k in V.EVAL_COLORS])], x=0.06)
    fig.text(0.06, 0.15 / fig_h, foot, ha='left', va='bottom', color='#555555')
    lead = ('End-of-season outcomes: coupled mean grain yield is '
            f'{ratio.get("HWAMS", np.nan):.0f} % of the stand-alone value, harvest index '
            f'{ratio.get("HIAMS", np.nan):.0f} %; the min–max bars show the spread between columns.')
    V.finish(fig, f'{MODEL} — end-of-season outcomes, coupled columns vs stand-alone', lead,
             os.path.join(OUT_DIR, 'fig_evaluate_summary.png'), SOURCE)


# =============================================================================
# 5. Spatial map of end-of-season outcomes (polygon mesh)
# =============================================================================

MAP_VARS = [  # (column, short title, unit) - same five variables as fig_evaluate_summary
    # columns of coupled_3d_diagnostic_v3.csv, or an Evaluate.OUT abbreviation
    # (taken per DSSAT column from the Evaluate.OUT read for the bar figure)
    ('Yield at harvest maturity [kg dm/ha]', 'Grain yield', 'kg dm ha$^{-1}$'),
    ('H#AMS', 'Grain number', 'no m$^{-2}$'),
    ('HIAMS', 'Harvest index', '–'),
    ('Vegetative N at maturity [%]', 'Vegetative N', '%'),
    ('N harvest index at maturity', 'N harvest index', '–'),
]


def load_spatial(node_eval: dict | None = None) -> 'gpd.GeoDataFrame | None':
    import geopandas as gpd
    shp = os.path.join(J.BASE_DIR, 'mapping', 'model_2d_cvs.shp')
    csv = os.path.join(J.OUT_DIR, 'coupled_3d_diagnostic_v3.csv')
    if not (os.path.exists(shp) and os.path.exists(csv)):
        print(f'  [WARN] spatial inputs missing ({shp}, {csv})')
        return None
    g = gpd.read_file(shp)
    d = pd.read_csv(csv)
    g['dssat_id'] = g['dssat_id'].astype(str).str.strip()
    d['dssat_id'] = d['dssat_id'].astype(str).str.strip()
    merged = g.merge(d, on='dssat_id', how='inner')
    # end-of-season variables that are not in the CSV: per-column Evaluate.OUT
    for col, _, _ in MAP_VARS:
        if col not in merged.columns and node_eval:
            merged[col] = pd.to_numeric(
                merged['dssat_id'].map(lambda z: (node_eval.get(z) or {}).get(col)),
                errors='coerce')
    return merged


def _fmt(v: float) -> str:
    return f'{v:,.0f}' if abs(v) >= 100 else f'{v:.3g}'


# First panel letter of fig_spatial_yield: the maps are joined below a
# separately made figure that holds panels A and B.
SPATIAL_FIRST_LETTER = 'C'


def fig_spatial(merged) -> None:
    # Five maps in one row at 7 pt: the colour bars lie under the maps and the
    # y-axis is shared, so each map can use the full width of its column.
    from matplotlib.ticker import MaxNLocator, MultipleLocator
    W = 15.0
    fs = V.use_print_style(W)
    line = 1.25 * fs / 72.0                              # one text line [in]
    n = len(MAP_VARS)
    left_in, right_in, gap_in = 0.80, 0.15, 0.22
    panel_w = (W - left_in - right_in - (n - 1) * gap_in) / n
    x0, y0, x1, y1 = merged.total_bounds
    pad = 0.03 * max(x1 - x0, y1 - y0)
    xlim, ylim = (x0 - pad, x1 + pad), (y0 - pad, y1 + pad)
    map_h = panel_w * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])        # equal aspect
    top_in = 0.15 + 2 * line + 0.10                      # two title lines
    axis_in = 2.4 * line                                 # tick labels + axis label
    cbar_h = 0.14
    note_in = 1.5 * line                                 # footnote defining CV
    fig_h = top_in + map_h + axis_in + cbar_h + axis_in + 0.10 + note_in
    fig = plt.figure(figsize=(W, fig_h))
    area_ha = merged['Poly_Area_m2'].sum() / 1e4
    letters = V.PANEL_LETTERS[V.PANEL_LETTERS.index(SPATIAL_FIRST_LETTER):]
    for i, (letter, (col, title, unit)) in enumerate(zip(letters, MAP_VARS)):
        left = (left_in + i * (panel_w + gap_in)) / W
        ax = fig.add_axes([left, 1 - (top_in + map_h) / fig_h, panel_w / W, map_h / fig_h])
        cax = fig.add_axes([left, 1 - (top_in + map_h + axis_in + cbar_h) / fig_h,
                            panel_w / W, cbar_h / fig_h])
        merged.plot(column=col, ax=ax, cmap='viridis', edgecolor='white', linewidth=0.3)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect('equal')
        ax.set_title(f'{letter}   {title}', loc='left', fontweight='bold',
                     pad=line * 72.0 + 5)
        ax.text(0.0, 1.02, f'mean {_fmt(merged[col].mean())}, '
                f'CV {100 * merged[col].std() / merged[col].mean():.1f} %',
                transform=ax.transAxes, ha='left', va='bottom')
        ax.set_xlabel('x [m]')
        ax.xaxis.set_major_locator(MultipleLocator(50))
        if i == 0:
            ax.set_ylabel('y [m]')
        else:
            ax.tick_params(labelleft=False)
        ax.grid(False)
        cb = fig.colorbar(ax.collections[0], cax=cax, orientation='horizontal')
        # a few round ticks, none so close to an end that its label would
        # stick out of the bar into the neighbouring panel
        vmin, vmax = cb.vmin, cb.vmax
        ticks = [t for t in MaxNLocator(nbins=3).tick_values(vmin, vmax)
                 if 0.08 <= (t - vmin) / (vmax - vmin) <= 0.92]
        if len(ticks) >= 2:
            cb.set_ticks(ticks)
        cb.set_label(unit)
    fig.text(left_in / W, 0.10 / fig_h,
             f'CV = coefficient of variation: standard deviation over the {len(merged)} '
             'DSSAT columns divided by their mean, in %.',
             ha='left', va='bottom', color='#555555')
    yld = merged['Yield at harvest maturity [kg dm/ha]']
    unif = [c for c in ('Anthesis day', 'Physiological maturity day')
            if c in merged.columns and merged[c].nunique() == 1]
    lead = (f'End-of-season DSSAT outcomes on the {len(merged)} HGS control volumes '
            f'({area_ha:.2f} ha): grain yield varies only {yld.min():.0f}–{yld.max():.0f} '
            f'kg ha$^{{-1}}$ across the field, lowest along the downslope row (y = 0)'
            + ('; ' + ' and '.join(unif).lower() + ' are identical in every column.' if unif else '.'))
    V.finish(fig, f'{MODEL} — spatial pattern of end-of-season outcomes', lead,
             os.path.join(OUT_DIR, 'fig_spatial_yield.png'), SOURCE)


# =============================================================================
def main() -> None:
    V.apply_style()
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f'1_d_FSM_vis -> {OUT_DIR}')
    try:
        df, df_avg = J.load_audit_tables()
        fig_vwc_comparison_residuals(df, df_avg, load_standalone_sw())
        fig_vwc_presentation(df, df_avg, load_standalone_sw())
    except FileNotFoundError as e:
        print(f'  [WARN] audit tables missing - run diagnose_flux_loop_3d.py first: {e}')
    df_sum, df_contrib = J.load_et_day_tables()
    if df_sum is not None:
        fig_nflux_vs_wb(df_sum, df_contrib)
    else:
        print('  [WARN] et_day_summary_3d.csv missing - skipping fig_nflux_vs_wb_nodal')
    C = None
    try:
        C = load_crop_data()
        if C is not None:
            fig_growth(C)
            fig_evaluate(C)
    except Exception as e:                                       # pragma: no cover
        print(f'  [WARN] crop figures failed: {e}')
    merged = load_spatial(C['node_eval'] if C else None)
    if merged is not None and len(merged):
        missing = [c for c, _, _ in MAP_VARS if c not in merged.columns or merged[c].isna().all()]
        if missing:
            print(f'  [WARN] no data for {missing} - skipping fig_spatial_yield')
        else:
            fig_spatial(merged)


if __name__ == '__main__':
    main()
