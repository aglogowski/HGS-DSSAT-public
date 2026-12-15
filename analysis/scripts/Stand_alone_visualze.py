"""
Stand_alone_visualze.py — redesigned figures for the STAND-ALONE water-balance
comparison (HGS lysimeter run vs stand-alone DSSAT wheat).

Figures (written to analysis/Stand_alone_diagnostic/figures_v2/):
  fig_et_daily_cumulative.png   Task 2 + Task 5 merged: daily (left) and
                                cumulative (right) ET / transpiration /
                                evaporation, HGS vs DSSAT
  task4_vwc_layers.png          Task 4 refined: per-layer VWC, HGS node-pair
                                mean vs DSSAT layer, with residual strip
  fig_vwc_presentation.png      Same comparison, five columns on a 16:9 canvas

Data pipeline
-------------
No parsing code is written here.  All raw files are read by the existing
loaders of corrected_scripts/stand_alone_diagnostic.py (imported, unchanged):
  parse_hgs_sat_prof1, parse_hgs_water_balance, parse_dssat_soilwat,
  parse_dssat_et, hgs_et_components_daily, hgs_all_nodes_daily, LAYER_MAP.
Paths (HGS_DIR, DSSAT_DIR, HGS_AREA_M2) are taken from that module; the HGS
run file prefix is HGS_PREFIX below (keep in sync with the diagnostic's main()).
ET curves and totals retain each model's full period, as in the diagnostic
water-balance table; the HGS run may extend beyond DSSAT's last day.
The ET figure uses Calibri sized for approximately 9 pt or larger at 170 mm
print width; its panel-D totals table and A-C tick labels are 7 pt at that width.

Usage:  python Stand_alone_visualze.py
"""

from __future__ import annotations

import os
import sys
from textwrap import fill

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.textpath import TextPath
from matplotlib.ticker import MultipleLocator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'corrected_scripts'))

import viz_style as V                           # noqa: E402
import stand_alone_diagnostic as SA             # noqa: E402

OUT_DIR = os.path.join(str(SA.OUTPUT_DIR), 'figures_v2')
# HGS run prefix in SA.HGS_DIR; must match the files read by
# analysis/scripts/stand_alone_diagnostic.py (water-balance table).
HGS_PREFIX = 'lys_e_5_lo'
SOURCE = (f'Source: stand-alone HGS lysimeter ({HGS_PREFIX} water balance / observation '
          'well) and stand-alone DSSAT wheat (ET.OUT, SoilWat.OUT); '
          'loaders: stand_alone_diagnostic.py')

PRINT_STYLE = {
    'font.family': 'Calibri',
    'font.size': 21,
    'axes.titlesize': 22,
    'axes.labelsize': 21,
    'xtick.labelsize': 21,
    'ytick.labelsize': 21,
    'legend.fontsize': 21,
}

PRINT_WIDTH_MM = 170.0      # width at which the figures are placed on an A4 page
SUMMARY_PT = 7.0            # totals table in panel D, points at print width
TICK_DAILY_PT = 7.0         # x/y tick labels of the daily panels A-C
SUMMARY_BBOX = [0.02, 0.79, 0.50, 0.19]   # axes fraction: x0, y0, width, height


def print_pt(fig, pt: float) -> float:
    """Figure font size that renders as `pt` points at PRINT_WIDTH_MM."""
    return pt * fig.get_figwidth() / (PRINT_WIDTH_MM / 25.4)


# VWC figure: Calibri, every text element 7 pt at print width.  Panel heights
# are set in inches so that both y-axis titles fit beside their own panel at
# that size; the figure height follows from them.
VWC_WIDTH_IN = 15.0
VWC_PT = 7.0
_VWC_FS = VWC_PT * VWC_WIDTH_IN / (PRINT_WIDTH_MM / 25.4)
VWC_STYLE = {
    'font.family': 'Calibri',
    'font.size': _VWC_FS,
    'axes.titlesize': _VWC_FS,
    'axes.labelsize': _VWC_FS,
    'xtick.labelsize': _VWC_FS,
    'ytick.labelsize': _VWC_FS,
    'legend.fontsize': _VWC_FS,
}
VWC_YLABEL = 'Soil water content  [–]'
VWC_RES_YLABEL = 'Residuals  [–]'
VWC_RES_TICK = 0.2          # residual axis ticks at -0.2, 0, 0.2
VWC_RES_LIM = 0.22          # limits just beyond the ticks: L1 peaks at 0.21
VWC_MAIN_H_IN = 2.05        # minimum height of a soil-water panel
VWC_STRIP_H_IN = 1.25       # minimum height of a residual strip
VWC_INNER_GAP_IN = 0.22     # between a panel and its strip
VWC_ROW_GAP_IN = 1.05       # between rows (x ticks + next title)
VWC_TOP_IN = 1.20           # legend + first row of titles
VWC_BOTTOM_IN = 0.80        # x ticks + x label


def _label_len_in(text: str) -> float:
    """Length [in] of a y-axis title in the VWC figure's font and size."""
    path = TextPath((0, 0), text, size=_VWC_FS,
                    prop=FontProperties(family=VWC_STYLE['font.family']))
    return path.get_extents().width / 72.0


def vwc_panel_title(layer: int, sheet_a: int, sheet_b: int) -> str:
    """'Layer 3 (Sheet 11–10) [15–30 cm]' from the standard 9-layer profile."""
    top = int(sum(V.DSSAT_DZ_CM[:layer - 1]))
    bot = int(sum(V.DSSAT_DZ_CM[:layer]))
    return f'Layer {layer} (Sheet {sheet_a}–{sheet_b}) [{top}–{bot} cm]'


# =============================================================================
# DATA (existing loaders only)
# =============================================================================

def load_data() -> dict:
    hgs = SA.HGS_DIR
    dss = SA.DSSAT_DIR
    times, vwc, z = SA.parse_hgs_sat_prof1(
        hgs / f'{HGS_PREFIX}.observation_well_flow.sat_prof1.dat')
    df_wb = SA.parse_hgs_water_balance(hgs / f'{HGS_PREFIX}.water_balance.dat')
    hgs_et = SA.hgs_et_components_daily(df_wb, SA.HGS_AREA_M2)
    hgs_nodes = SA.hgs_all_nodes_daily(times, vwc)
    dssat_sw = SA.parse_dssat_soilwat(dss / 'SoilWat.OUT')
    dssat_et = SA.parse_dssat_et(dss / 'ET.OUT')
    return dict(hgs_et=hgs_et, hgs_nodes=hgs_nodes, dssat_sw=dssat_sw,
                dssat_et=dssat_et)


# =============================================================================
# 1. Daily + cumulative ET components (Task 2 + Task 5)
# =============================================================================

COMPONENTS = [  # (label, HGS column, DSSAT daily col, DSSAT cumulative col, colour)
    ('Total ET', 'tot_et_mm', 'ETAD', 'ETAC', V.C_ET),
    ('Transpiration', 'transpiration_mm', 'EPAD', 'EPAC', V.C_TRANSP),
    ('Soil evaporation', 'evaporation_mm', 'ESAD', 'ESAC', V.C_EVAP),
]


def fig_et_daily_cumulative(D: dict) -> None:
    hgs = D['hgs_et']
    dss = D['dssat_et'].set_index('DAS')

    # left: one daily panel per component (shared x and y); right: one tall
    # cumulative panel spanning all three rows
    fig = plt.figure(figsize=(14, 8.5))
    gs = gridspec.GridSpec(len(COMPONENTS), 2, figure=fig, width_ratios=[1, 1.1],
                           hspace=0.32, wspace=0.18,
                           left=0.085, right=0.985, top=0.82, bottom=0.11)
    ax_daily = []
    for i in range(len(COMPONENTS)):
        ax_daily.append(fig.add_subplot(
            gs[i, 0], sharex=ax_daily[0] if ax_daily else None,
            sharey=ax_daily[0] if ax_daily else None))
    axc = fig.add_subplot(gs[:, 1])

    totals, lag = {}, {}
    for ax, letter, (label, hcol, dcol, ccol, col) in zip(ax_daily, V.PANEL_LETTERS, COMPONENTS):
        ax.plot(hgs.index, hgs[hcol], color=col, lw=1.4)
        ax.plot(dss.index, dss[dcol], color=col, lw=1.2, ls='--', alpha=0.9)
        ax.set_title(f'{letter}   {label}', loc='left', fontweight='bold')
        ax.grid(axis='x', visible=False)
        h_cum = hgs[hcol].cumsum()
        d_cum = dss[ccol]
        axc.plot(hgs.index, h_cum, color=col, lw=1.8)
        axc.plot(dss.index, d_cum, color=col, lw=1.8, ls='--')
        totals[label] = (float(h_cum.iloc[-1]), float(d_cum.iloc[-1]))
        # timing: day at which each model reaches half of its season total
        half_h = hgs.index[np.searchsorted(h_cum.to_numpy(), 0.5 * h_cum.iloc[-1])]
        half_d = dss.index[np.searchsorted(d_cum.to_numpy(), 0.5 * d_cum.iloc[-1])]
        lag[label] = (int(half_h), int(half_d))
    ax_daily[0].set_ylim(bottom=0)
    ax_daily[0].yaxis.set_major_locator(MultipleLocator(1))   # shared by A-C
    for ax in ax_daily:
        ax.tick_params(axis='both', labelsize=print_pt(fig, TICK_DAILY_PT))
    # one quantity + unit label for the three stacked daily panels
    ax_daily[len(ax_daily) // 2].set_ylabel('Daily flux  [mm d$^{-1}$]')
    for ax in ax_daily[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)
    ax_daily[-1].set_xlabel('Simulation time  [days]')

    # compact totals table in the empty upper-left corner (curves are low there)
    table = axc.table(
        cellText=[[lab, f'{h:.2f}', f'{d:.2f}'] for lab, (h, d) in totals.items()],
        colLabels=['Totals [mm]', 'HGS', 'DSSAT'],
        colWidths=[0.50, 0.24, 0.26], cellLoc='right',
        bbox=SUMMARY_BBOX)
    table.auto_set_font_size(False)
    table.set_fontsize(print_pt(fig, SUMMARY_PT))
    for (row, column), cell in table.get_celld().items():
        cell.set_linewidth(0)
        cell.set_facecolor('none')
        cell.PAD = 0.03
        if column == 0:
            cell.get_text().set_ha('left')
        if row == 0:
            cell.get_text().set_fontweight('bold')
    axc.set_xlabel('Simulation time  [days]')
    axc.set_ylabel('Cumulative ET components  [mm]')
    # zero baseline; top = data maximum rounded up to the next 50 mm
    peak = max(max(pair) for pair in totals.values())
    axc.set_ylim(0, 50.0 * np.ceil(peak / 50.0))
    axc.set_title(f'{V.PANEL_LETTERS[len(COMPONENTS)]}   Cumulative', loc='left',
                  fontweight='bold')

    h_comp = [Line2D([], [], color=c, lw=3) for *_, c in COMPONENTS]
    l_comp = [lab for lab, *_ in COMPONENTS]
    h_mod = [Line2D([], [], color=V.C_NEUTRAL, lw=1.6),
             Line2D([], [], color=V.C_NEUTRAL, lw=1.6, ls='--')]
    l_mod = ['HGS (solid)', 'DSSAT (dashed)']   # same order as the totals table
    # matplotlib fills legends column by column: interleave so that row 1 holds
    # the three components and row 2 the two models
    order = [(h_comp[0], l_comp[0]), (h_mod[0], l_mod[0]),
             (h_comp[1], l_comp[1]), (h_mod[1], l_mod[1]),
             (h_comp[2], l_comp[2])]
    fig.legend([h for h, _ in order], [l for _, l in order], loc='upper left',
               bbox_to_anchor=(0.06, 0.995), ncol=3, frameon=False)

    et_h, et_d = totals['Total ET']
    th, td = lag['Transpiration']
    lead = (f'Full-run ET totals are {et_h:.2f} vs {et_d:.2f} mm '
            f'({100 * (et_h / et_d - 1):+.2f} %); '
            f'but the timing of transpiration differs: HGS reaches half of its seasonal '
            f'transpiration on day {th}, DSSAT only on day {td} (D), because HGS transpires '
            'from the start while DSSAT\'s canopy develops first (B).')
    V.finish(fig, 'Stand-alone HGS vs DSSAT — evapotranspiration and its components',
             lead, os.path.join(OUT_DIR, 'fig_et_daily_cumulative.png'), SOURCE)


# =============================================================================
# 2. Per-layer VWC (Task 4 refined)
# =============================================================================

def fig_vwc_layers(D: dict) -> None:
    nodes = D['hgs_nodes']
    dss = D['dssat_sw'].set_index('DAS').replace(-99, np.nan)
    das = nodes.index.intersection(dss.index)

    ncols = 3
    nrows = int(np.ceil(len(SA.LAYER_MAP) / ncols))
    # each panel is at least as tall as its y-axis title (same font and size)
    main_h = max(VWC_MAIN_H_IN, 1.05 * _label_len_in(VWC_YLABEL))
    strip_h = max(VWC_STRIP_H_IN, 1.05 * _label_len_in(VWC_RES_YLABEL))
    cell_h = main_h + VWC_INNER_GAP_IN + strip_h
    fig_h = (VWC_TOP_IN + VWC_BOTTOM_IN + nrows * cell_h
             + (nrows - 1) * VWC_ROW_GAP_IN)
    fig = plt.figure(figsize=(VWC_WIDTH_IN, fig_h))
    outer = gridspec.GridSpec(nrows, ncols, figure=fig,
                              hspace=VWC_ROW_GAP_IN / cell_h, wspace=0.18,
                              left=0.06, right=0.985,
                              top=1 - VWC_TOP_IN / fig_h, bottom=VWC_BOTTOM_IN / fig_h)
    main_axes, res_axes = [], []
    stats = {}
    for li, (dcol, ia, ib, _) in enumerate(SA.LAYER_MAP):
        inner = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=outer[li], height_ratios=[main_h, strip_h],
            hspace=VWC_INNER_GAP_IN / ((main_h + strip_h) / 2))
        ax = fig.add_subplot(inner[0], sharex=main_axes[0] if main_axes else None,
                             sharey=main_axes[0] if main_axes else None)
        axr = fig.add_subplot(inner[1], sharex=ax,
                              sharey=res_axes[0] if res_axes else None)
        main_axes.append(ax)
        res_axes.append(axr)

        h = ((nodes.loc[das, ia] + nodes.loc[das, ib]) / 2.0).to_numpy(float)
        d = dss.loc[das, dcol].to_numpy(float)
        ax.plot(das, h, color=V.C_HGS, lw=1.7)
        ax.plot(das, d, color=V.C_DSSAT, lw=1.7, ls='--')
        r = h - d
        #axr.fill_between(das, 0, r, color=V.C_BAND, alpha=0.7, lw=0)
        axr.plot(das, r, color='black', lw=0.9)
        axr.axhline(0, color='black', lw=0.5)
        stats[li + 1] = V.rmse(h, d)

        ax.set_title(vwc_panel_title(li + 1, ia + 1, ib + 1),
                     loc='left', fontweight='bold')
        ax.grid(axis='x', visible=False)
        plt.setp(ax.get_xticklabels(), visible=False)
        if li % ncols == 0:
            ax.set_ylabel(VWC_YLABEL)
            axr.set_ylabel(VWC_RES_YLABEL)
        if li >= len(SA.LAYER_MAP) - ncols:
            axr.set_xlabel('Simulation time  [days]')

    res_axes[0].set_ylim(-VWC_RES_LIM, VWC_RES_LIM)          # shared by all strips
    res_axes[0].yaxis.set_major_locator(MultipleLocator(VWC_RES_TICK))
    fig.align_ylabels(main_axes[::ncols] + res_axes[::ncols])

    fig.legend([Line2D([], [], color=V.C_HGS, lw=1.8),
                Line2D([], [], color=V.C_DSSAT, lw=1.8, ls='--'),
                Line2D([], [], color='black', lw=0.9)],
               ['HGS mean soil water content of the two bounding sheets',
                'DSSAT soil water content',
                'Model residuals'],
               loc='upper left', bbox_to_anchor=(0.06, 1 - 0.2 / fig_h), ncol=3,
               frameon=False)
    worst = sorted(stats, key=stats.get, reverse=True)[:3]
    lead = ('Independent (uncoupled) runs: both models start from the same profile and '
            'drift apart most in the top layers — RMSE '
            + ', '.join(f'L{L} {stats[L]:.3f}' for L in worst)
            + ' — while the layers below 45 cm stay within a few hundredths.')
    V.finish(fig, 'Stand-alone HGS vs DSSAT — soil water per layer', lead,
             os.path.join(OUT_DIR, 'task4_vwc_layers.png'), SOURCE)


def fig_vwc_presentation(D: dict) -> None:
    nodes = D['hgs_nodes']
    dss = D['dssat_sw'].set_index('DAS').replace(-99, np.nan)
    das = nodes.index.intersection(dss.index)

    ncols = 5
    nrows = int(np.ceil(len(SA.LAYER_MAP) / ncols))
    main_h = max(VWC_MAIN_H_IN, 1.05 * _label_len_in(VWC_YLABEL))
    strip_h = max(VWC_STRIP_H_IN, 1.05 * _label_len_in(VWC_RES_YLABEL))
    cell_h = main_h + VWC_INNER_GAP_IN + strip_h
    fig_w = 25.6
    fig_h = fig_w * 9 / 16
    fig = plt.figure(figsize=(fig_w, fig_h))
    outer = gridspec.GridSpec(nrows, ncols, figure=fig,
                              hspace=VWC_ROW_GAP_IN / cell_h, wspace=0.18,
                              left=0.06, right=0.985,
                              top=1 - VWC_TOP_IN / fig_h, bottom=VWC_BOTTOM_IN / fig_h)
    main_axes, res_axes = [], []
    stats = {}
    for li, (dcol, ia, ib, _) in enumerate(SA.LAYER_MAP):
        inner = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=outer[li], height_ratios=[main_h, strip_h],
            hspace=VWC_INNER_GAP_IN / ((main_h + strip_h) / 2))
        ax = fig.add_subplot(inner[0], sharex=main_axes[0] if main_axes else None,
                             sharey=main_axes[0] if main_axes else None)
        axr = fig.add_subplot(inner[1], sharex=ax,
                              sharey=res_axes[0] if res_axes else None)
        main_axes.append(ax)
        res_axes.append(axr)

        h = ((nodes.loc[das, ia] + nodes.loc[das, ib]) / 2.0).to_numpy(float)
        d = dss.loc[das, dcol].to_numpy(float)
        ax.plot(das, h, color=V.C_HGS, lw=1.7)
        ax.plot(das, d, color=V.C_DSSAT, lw=1.7, ls='--')
        r = h - d
        #axr.fill_between(das, 0, r, color=V.C_BAND, alpha=0.7, lw=0)
        axr.plot(das, r, color='black', lw=0.9)
        axr.axhline(0, color='black', lw=0.5)
        stats[li + 1] = V.rmse(h, d)

        ax.set_title(vwc_panel_title(li + 1, ia + 1, ib + 1),
                     loc='left', fontweight='bold')
        ax.grid(axis='x', visible=False)
        plt.setp(ax.get_xticklabels(), visible=False)
        if li % ncols == 0:
            ax.set_ylabel(VWC_YLABEL)
            axr.set_ylabel(VWC_RES_YLABEL)
        if li >= len(SA.LAYER_MAP) - ncols:
            axr.set_xlabel('Simulation time  [days]')

    res_axes[0].set_ylim(-VWC_RES_LIM, VWC_RES_LIM)
    res_axes[0].yaxis.set_major_locator(MultipleLocator(VWC_RES_TICK))
    fig.align_ylabels(main_axes[::ncols] + res_axes[::ncols])

    legend_ax = fig.add_subplot(outer[-1])
    legend_ax.set_axis_off()
    legend_ax.legend(
        [Line2D([], [], color=V.C_HGS, lw=1.8),
         Line2D([], [], color=V.C_DSSAT, lw=1.8, ls='--'),
         Line2D([], [], color='black', lw=0.9)],
        [fill(label, width=32) for label in
         ['HGS mean soil water content of the two bounding sheets',
          'DSSAT soil water content', 'Model residuals']],
        loc='center left', ncol=1, frameon=False, borderaxespad=0,
        labelspacing=1.2)
    worst = sorted(stats, key=stats.get, reverse=True)[:3]
    lead = ('Independent (uncoupled) runs: both models start from the same profile and '
            'drift apart most in the top layers — RMSE '
            + ', '.join(f'L{L} {stats[L]:.3f}' for L in worst)
            + ' — while the layers below 45 cm stay within a few hundredths.')
    V.finish(fig, 'Stand-alone HGS vs DSSAT — soil water per layer', lead,
             os.path.join(OUT_DIR, 'fig_vwc_presentation.png'), SOURCE)


# =============================================================================
def main() -> None:
    V.apply_style()
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f'Stand_alone_visualze -> {OUT_DIR}')
    D = load_data()
    with plt.rc_context(PRINT_STYLE):      # print typography: ET figure only
        fig_et_daily_cumulative(D)
    with plt.rc_context(VWC_STYLE):
        fig_vwc_layers(D)
        fig_vwc_presentation(D)


if __name__ == '__main__':
    main()
