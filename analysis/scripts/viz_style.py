"""
viz_style.py — shared styling for the redesigned HGS-DSSAT figure scripts
(FSM_N_Visulize.py, Stand_alone_visualze.py, 1d_flow_yeield_visualize.py,
FSM_Visulize.py).

Rules applied (analysis/scripts/Visualize This/rulesets/master_ruleset.md):
  * title + one-sentence lead-in with the main observation on every figure
  * axes labelled with quantity and unit; zero baseline for bars
  * one compact legend per figure; encodings explained once
  * shared scales across comparable panels unless stated in the lead-in
  * qualitative hues only for categories (model, treatment), sequential
    colormaps for ordered data, diverging for signed differences
  * source note on the graphic
"""

from __future__ import annotations

import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402

# ── palette (identical to FSM_N_Visulize.py) ───────────────────────────────
C_HGS = '#2b6ca3'        # HGS (blue family)
C_DSSAT = '#d1495b'      # DSSAT (red family)
C_BASELINE = '#8c8c8c'   # stand-alone / reference run (neutral grey)
C_MEASURED = '#222222'
C_NEUTRAL = '#555555'
C_BAND = '#bdbdbd'
C_RAIN = '#5b9bd5'
C_IRRIG = '#e9a63a'
# ET components (colour = component, line style = model)
C_ET = '#333333'
C_TRANSP = '#2e8b57'
C_EVAP = '#c8742a'
# end-of-season bar categories
EVAL_COLORS = {'Stand-alone': C_BASELINE, 'Coupled mean': C_DSSAT,
               'Coupled max': '#f0a35e', 'Coupled min': '#5aa469'}
# node-shade ramps for per-group means
HGS_SHADES = ['#08519c', '#4292c6', '#9ecae1', '#deebf7']
DSSAT_SHADES = ['#a50f15', '#ef6548', '#fdbb84', '#fee8c8']

PANEL_LETTERS = 'ABCDEFGHIJKL'

# DSSAT soil layers of the lysimeter / FSM profiles (thickness, cm)
DSSAT_DZ_CM = [5, 10, 15, 15, 15, 15, 15, 30, 30]


def layer_label(L: int) -> str:
    """'L3  (15–30 cm)' from the standard 9-layer profile."""
    top = int(sum(DSSAT_DZ_CM[:L - 1]))
    bot = int(sum(DSSAT_DZ_CM[:L]))
    return f'L{L}  ({top}–{bot} cm)'


def apply_style() -> None:
    plt.rcParams.update({
        'font.size': 9,
        'axes.titlesize': 10,
        'axes.labelsize': 9,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 8,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.25,
        'grid.linestyle': ':',
        'figure.dpi': 100,
    })


# ── print typography and shared wording ────────────────────────────────────
# Agreed on the stand-alone figures and applied to every figure script:
# Calibri, all text 7 pt once the figure is placed at 170 mm width.
FONT_FAMILY = 'Calibri'
PRINT_WIDTH_MM = 170.0
PRINT_PT = 7.0

X_TIME = 'Simulation time  [days]'
Y_SWC = 'Soil water content  [–]'
Y_RESID = 'Residuals  [–]'
LEG_HGS_SWC = 'HGS mean soil water content of the two bounding sheets'
LEG_DSSAT_SWC = 'DSSAT soil water content'
LEG_RESID = 'Model residuals'


def print_fs(width_in: float, pt: float = PRINT_PT) -> float:
    """Font size [figure pt] that prints as `pt` points at PRINT_WIDTH_MM."""
    return pt * width_in / (PRINT_WIDTH_MM / 25.4)


def use_print_style(width_in: float, pt: float = PRINT_PT) -> float:
    """Set Calibri at `pt` print points for a figure `width_in` inches wide.

    Call before creating the figure.  Returns the font size in figure points.
    """
    fs = print_fs(width_in, pt)
    plt.rcParams.update({
        'font.family': FONT_FAMILY,
        'mathtext.fontset': 'custom',
        'mathtext.rm': FONT_FAMILY,
        'mathtext.it': f'{FONT_FAMILY}:italic',
        'mathtext.bf': f'{FONT_FAMILY}:bold',
        'font.size': fs,
        'axes.titlesize': fs,
        'axes.labelsize': fs,
        'xtick.labelsize': fs,
        'ytick.labelsize': fs,
        'legend.fontsize': fs,
        'legend.title_fontsize': fs,
    })
    return fs


def text_len_in(text: str, fs: float, bold: bool = False) -> float:
    """Length [in] of the longest line of `text` at `fs` figure points."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    prop = FontProperties(family=FONT_FAMILY, weight='bold' if bold else 'normal')
    plain = text.replace('$', '').replace('^{', '').replace('_{', '').replace('}', '')
    return max(TextPath((0, 0), ln, size=fs, prop=prop).get_extents().width
               for ln in plain.split('\n')) / 72.0


def layer_title(L: int, sheets: tuple | None = None, dz_cm=None) -> str:
    """'Layer 3 (Sheet 11–10) [15–30 cm]'; the sheet part is omitted if unknown."""
    dz = list(dz_cm) if dz_cm is not None else DSSAT_DZ_CM
    top, bot = int(round(sum(dz[:L - 1]))), int(round(sum(dz[:L])))
    sheet = f' (Sheet {sheets[0]}–{sheets[1]})' if sheets else ''
    return f'Layer {L}{sheet} [{top}–{bot} cm]'


def sym_axis(ax, max_abs: float) -> None:
    """Symmetric y-axis with ticks at -t, 0, t (t = round value near max_abs)
    and limits just beyond the ticks so that no data are cut."""
    from matplotlib.ticker import MultipleLocator
    max_abs = float(max_abs) if np.isfinite(max_abs) and max_abs > 0 else 1.0
    exp = 10.0 ** np.floor(np.log10(max_abs))
    t = next(m * exp for m in (1, 2, 5, 10) if m * exp >= 0.9 * max_abs)
    lim = max(1.1 * t, 1.05 * max_abs)
    ax.set_ylim(-lim, lim)
    ax.yaxis.set_major_locator(MultipleLocator(t))


def zero_axis(ax, values) -> None:
    """y-axis from 0 up to the largest value (a few round ticks).  If any value
    is negative the axis stays symmetric about zero so that nothing is cut."""
    from matplotlib.ticker import MaxNLocator
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return
    if v.min() < 0:
        sym_axis(ax, np.abs(v).max())
        return
    ax.set_ylim(0, 1.08 * v.max() if v.max() > 0 else 1.0)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10], min_n_ticks=3))


def legend_rows(fig, rows: list, x: float, top_in: float = 0.2, **kw) -> float:
    """Figure legend laid out row by row: `rows` is a list of
    (handles, labels) pairs, one legend row each.  Returns the distance [in]
    from the figure top to the bottom of the last row."""
    fs = plt.rcParams['legend.fontsize']
    pitch = 1.75 * fs / 72.0
    fig_h = fig.get_figheight()
    for i, (handles, labels) in enumerate(rows):
        fig.legend(handles, labels, loc='upper left', ncol=len(handles), frameon=False,
                   bbox_to_anchor=(x, 1 - (top_in + i * pitch) / fig_h),
                   borderaxespad=0.0, borderpad=0.0, columnspacing=1.6,
                   handlelength=1.8, **kw)
    return top_in + len(rows) * pitch


def wrap_items(items: list, fs: float, max_in: float, sep: str = '   |   ') -> str:
    """Join `items` with `sep`, breaking lines so none exceeds `max_in` inches."""
    lines, cur = [], ''
    for it in items:
        cand = it if not cur else cur + sep + it
        if cur and text_len_in(cand, fs) > max_in:
            lines.append(cur)
            cur = it
        else:
            cur = cand
    return '\n'.join(lines + [cur])


def end_labels(ax, x: float, items: list) -> float:
    """Direct labels at the right end of curves: `items` = [(text, y, colour)].
    Labels closer than one line are pushed apart.  Returns the widest label [in]."""
    fig = ax.figure
    ax.get_xlim(), ax.get_ylim()                       # make pending autoscale final
    fs = plt.rcParams['font.size']
    gap_px = 1.25 * fs * fig.dpi / 72.0
    order = sorted(items, key=lambda it: it[1])
    y_px = [ax.transData.transform((x, it[1]))[1] for it in order]
    pos = list(y_px)
    for i in range(1, len(pos)):                       # push upwards where too close
        pos[i] = max(pos[i], pos[i - 1] + gap_px)
    shift = (sum(pos) - sum(y_px)) / len(pos)          # keep the group centred
    width = 0.0
    for (text, y, colour), p0, p in zip(order, y_px, pos):
        ax.annotate(text, xy=(x, y), xytext=(5, (p - shift - p0) * 72.0 / fig.dpi),
                    textcoords='offset points', ha='left', va='center',
                    color=colour, annotation_clip=False)
        width = max(width, text_len_in(text, fs))
    return width


def stack_layout(width_in: float, row_h_in: list, legend_rows_n: int = 1,
                 row_gap_in: float = 0.35, bottom_in: float = 0.80,
                 head_in: float = 0.45):
    """Inch-based vertical layout for stacked panels under a figure legend.

    Sets the print style and returns (fs, fig_height_in, gridspec kwargs with
    height_ratios / hspace / top / bottom).  `head_in` is the space between
    the legend and the first panel (panel titles / letters).
    """
    fs = use_print_style(width_in)
    top_in = 0.2 + legend_rows_n * 1.75 * fs / 72.0 + head_in
    fig_h = top_in + bottom_in + sum(row_h_in) + (len(row_h_in) - 1) * row_gap_in
    gs_kw = dict(height_ratios=list(row_h_in),
                 hspace=row_gap_in / (sum(row_h_in) / len(row_h_in)),
                 top=1 - top_in / fig_h, bottom=bottom_in / fig_h)
    return fs, fig_h, gs_kw


def layer_grid(n_panels: int, width_in: float = 15.0, ncols: int = 3,
               legend_rows_n: int = 1, share_main_y: bool = True,
               main_label: str = Y_SWC, strip_label: str = Y_RESID,
               left: float = 0.06, right: float = 0.985, wspace: float = 0.18):
    """Grid of (panel + residual strip) cells used by all per-layer figures.

    Panel heights are set in inches so that each y-axis title fits beside its
    own panel at the print font size; the figure height follows from them.
    Returns (fig, main_axes, res_axes, fs).
    """
    from matplotlib import gridspec
    fs = use_print_style(width_in)
    nrows = int(np.ceil(n_panels / ncols))
    main_h = max(2.05, 1.05 * text_len_in(main_label, fs))
    strip_h = max(1.25, 1.05 * text_len_in(strip_label, fs))
    inner_gap, row_gap, bottom_in = 0.22, 1.05, 0.80
    top_in = 0.2 + legend_rows_n * 1.75 * fs / 72.0 + 0.62     # legend + titles
    cell_h = main_h + inner_gap + strip_h
    fig_h = top_in + bottom_in + nrows * cell_h + (nrows - 1) * row_gap
    fig = plt.figure(figsize=(width_in, fig_h))
    outer = gridspec.GridSpec(nrows, ncols, figure=fig, hspace=row_gap / cell_h,
                              wspace=wspace, left=left, right=right,
                              top=1 - top_in / fig_h, bottom=bottom_in / fig_h)
    main_axes, res_axes = [], []
    for i in range(n_panels):
        inner = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=outer[i], height_ratios=[main_h, strip_h],
            hspace=inner_gap / ((main_h + strip_h) / 2))
        ax = fig.add_subplot(
            inner[0], sharex=main_axes[0] if main_axes else None,
            sharey=main_axes[0] if (main_axes and share_main_y) else None)
        axr = fig.add_subplot(inner[1], sharex=ax,
                              sharey=res_axes[0] if res_axes else None)
        ax.grid(axis='x', visible=False)
        plt.setp(ax.get_xticklabels(), visible=False)
        if i % ncols == 0:
            ax.set_ylabel(main_label)
            axr.set_ylabel(strip_label)
        if i >= n_panels - ncols:
            axr.set_xlabel(X_TIME)
        main_axes.append(ax)
        res_axes.append(axr)
    fig.align_ylabels(main_axes[::ncols] + res_axes[::ncols])
    return fig, main_axes, res_axes, fs


def finish(fig, title: str, lead_in: str, out_path: str, source: str) -> str:
    """Title + lead-in (top-left), source note (bottom-right), save, close."""
    # fig.suptitle(title, x=0.01, y=0.995, ha='left', va='top',
    #              fontsize=12, fontweight='bold')
    # fig.text(0.01, 0.962, lead_in, ha='left', va='top', fontsize=9.5,
    #          color='#333333', wrap=True)
    # fig.text(0.99, 0.005, source, ha='right', va='bottom', fontsize=6.5,
    #          color='#777777')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f'  wrote {out_path}')
    return out_path


def panel_letter(ax, letter: str) -> None:
    ax.text(-0.02, 1.04, letter, transform=ax.transAxes,
            fontweight='bold', ha='right', va='bottom')


def nan_env(M: np.ndarray):
    """(min, max, mean) over axis 0 ignoring NaN, without RuntimeWarnings."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        return np.nanmin(M, 0), np.nanmax(M, 0), np.nanmean(M, 0)


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    return float(np.sqrt(np.mean(d ** 2))) if d.size else float('nan')
