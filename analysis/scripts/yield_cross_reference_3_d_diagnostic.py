"""Yield 3-D cross-reference diagnostic: stand-alone vs multi-node coupled DSSAT.

Extends ``yield_cross_reference_diagnostic.py`` to the 3-D coupled HGS-DSSAT run
(``model/coupled_FSM/dssat``), where every numbered sub-folder is a separate HGS
node running its own DSSAT instance. Instead of comparing two single models, this
script compares the STAND-ALONE run + field measurements against the STATISTICS
(mean / max / min) computed across all coupled DSSAT nodes.

Figure 1 (growth time series, 3 panels A/B/C, lines + measured points):
    Panel A: LAID  - Leaf area index
    Panel B: CWAD  - Tops weight (kg [dm]/ha)
    Panel C: T#AD  - Tiller number (no/m2)
  Stand-alone = single simulated line; Measured = field points (TRNO 1).
  Coupled     = MEAN line across all nodes, with a shaded MIN..MAX band.

Figure 2 (end-of-season summary, 1 row of 5 bar panels A..E from Evaluate.OUT):
    Panel A: HWAMS - Yield at harvest maturity (kg [dm]/ha)
    Panel B: H#AMS - Number at maturity (no/m2)
    Panel C: HIAMS - Harvest index at maturity
    Panel D: VN%MS - Vegetative N at maturity (%)
    Panel E: HINMS - Nitrogen harvest index at maturity (-)
  Each panel: Stand-alone bar + coupled MEAN / MAX / MIN bars across all nodes.
  Below the legend: which node(s) produce the MAX and MIN of each variable.

Both figures use the short DSSAT abbreviations on the plot and carry a legend box
mapping every abbreviation to its full name.

Portable: locates the repo root (dir named HGS-DSSAT) and resolves all paths
relative to it, so any clone runs without editing hard-coded paths.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Portable repo-root detection
# --------------------------------------------------------------------------- #
def _find_repo_root(marker: str = "HGS-DSSAT") -> Path:
    candidates = []
    try:
        candidates.append(Path(__file__).resolve())
    except NameError:
        pass
    candidates.append(Path.cwd().resolve())
    for start in candidates:
        for parent in [start, *start.parents]:
            if parent.name == marker:
                return parent
    return Path.cwd().resolve()


REPO_ROOT = _find_repo_root()
STANDALONE_DIR = REPO_ROOT / "model" / "DSSAT" / "Vanilla" / "wheat"
COUPLED_BASE = REPO_ROOT / "model" / "coupled_FSM" / "dssat"
MEASURED_FILE = STANDALONE_DIR / "SWSW7501.WHT"
OUTPUT_DIR = REPO_ROOT / "analysis" / "Yield_cross_reference_3D"

# Variable abbreviation -> full name -------------------------------------------------- #
GROWTH_VARS = {
    "LAID": "Leaf area index",
    "CWAD": "Tops weight (kg [dm]/ha)",
    "T#AD": "Tiller number (no/m2)",
}
# Units for the growth-variable y-axis labels.
GROWTH_UNITS = {
    "LAID": "-",
    "CWAD": "kg ha$^{-1}$",
    "T#AD": "no m$^{-2}$",
}
EVAL_VARS = {
    "HWAMS": "Yield at harvest maturity (kg [dm]/ha)",
    "H#AMS": "Number at maturity (no/m2)",
    "HIAMS": "Harvest index at maturity",
    "VN%MS": "Vegetative N at maturity (%)",
    "HINMS": "Nitrogen harvest index at maturity (-)",
}

# Bar-label display precision (decimal places) per Evaluate.OUT variable, so all
# four bars of a panel share the same format. 0 -> rounded to natural number.
EVAL_DECIMALS = {
    "HWAMS": 0,
    "H#AMS": 0,
    "HIAMS": 3,
    "VN%MS": 3,
    "HINMS": 3,
}
# Units for the evaluate-summary y-axis labels.
EVAL_UNITS = {
    "HWAMS": "kg ha$^{-1}$",
    "H#AMS": "no m$^{-2}$",
    "HIAMS": "-",
    "VN%MS": "%",
    "HINMS": "-",
}

PANEL_LETTERS = ["A", "B", "C", "D", "E", "F"]

# Series styling --------------------------------------------------------------------- #
C_STANDALONE = "#1f77b4"  # blue
C_MEAN = "#d62728"        # red   (coupled mean)
C_MAX = "#ff7f0e"         # orange (coupled max)
C_MIN = "#2ca02c"         # green  (coupled min)
C_BAND = "#d62728"        # red shaded min..max band
C_MEASURED = "#000000"    # black


# --------------------------------------------------------------------------- #
# Parsers
# --------------------------------------------------------------------------- #
def _read_table(path: Path, header_token: str) -> pd.DataFrame:
    """Parse a DSSAT '@'-headed whitespace table into a numeric-where-possible df."""
    with open(path, "r", errors="replace") as fh:
        lines = fh.readlines()

    hidx = None
    for i, line in enumerate(lines):
        if line.lstrip().startswith(header_token):
            hidx = i
            break
    if hidx is None:
        raise ValueError(f"Header '{header_token}' not found in {path}")

    header = lines[hidx].lstrip()[1:].split()  # drop leading '@'
    rows = []
    for line in lines[hidx + 1:]:
        s = line.strip()
        if not s:
            continue
        if s[0] in "@*$!":
            break
        parts = s.split()
        if len(parts) < len(header):
            continue
        rows.append(parts[: len(header)])

    df = pd.DataFrame(rows, columns=header)
    return df.apply(pd.to_numeric, errors="coerce")


def read_plantgro(path: Path) -> pd.DataFrame:
    """Daily growth output (PlantGro.OUT)."""
    return _read_table(path, "@YEAR")


def read_measured(path: Path, trno: int = 1) -> pd.DataFrame:
    """Field measurements (SWSW7501.WHT). DATE is YYDOY -> add YEAR/DOY columns."""
    df = _read_table(path, "@TRNO")
    df = df[df["TRNO"] == trno].copy()
    date = df["DATE"].astype(int)
    df["YEAR"] = 1900 + date // 1000
    df["DOY"] = date % 1000
    return df.reset_index(drop=True)


def read_evaluate(path: Path) -> dict:
    """End-of-season evaluation (Evaluate.OUT) -> {column: value} for first run."""
    df = _read_table(path, "@RUN")
    if df.empty:
        raise ValueError(f"No data rows in {path}")
    return df.iloc[0].to_dict()


# --------------------------------------------------------------------------- #
# Node discovery & statistics
# --------------------------------------------------------------------------- #
def discover_nodes(base: Path) -> list:
    """Numbered sub-folders (HGS nodes) that contain the required DSSAT outputs."""
    nodes = [p for p in base.iterdir()
             if p.is_dir() and p.name.isdigit()
             and (p / "PlantGro.OUT").exists()
             and (p / "Evaluate.OUT").exists()]
    return sorted(nodes, key=lambda p: int(p.name))


def build_growth_matrix(node_growth: dict, abbr: str) -> pd.DataFrame:
    """DataFrame indexed by DAS, one column per node, for a single growth variable."""
    cols = {}
    for name, df in node_growth.items():
        d = df.dropna(subset=["DAS", abbr])
        cols[name] = d.set_index("DAS")[abbr]
    return pd.DataFrame(cols).sort_index()


def eval_stats(node_eval: dict, abbr: str) -> dict:
    """Across-node mean/max/min for one Evaluate.OUT variable + extremum node lists."""
    vals = {name: d.get(abbr, np.nan) for name, d in node_eval.items()}
    s = pd.Series(vals).dropna()
    if s.empty:
        return dict(mean=np.nan, max=np.nan, min=np.nan,
                    max_nodes=[], min_nodes=[])
    vmax, vmin = s.max(), s.min()
    max_nodes = sorted((n for n in s.index if np.isclose(s[n], vmax)), key=int)
    min_nodes = sorted((n for n in s.index if np.isclose(s[n], vmin)), key=int)
    return dict(mean=s.mean(), max=vmax, min=vmin,
                max_nodes=max_nodes, min_nodes=min_nodes)


# --------------------------------------------------------------------------- #
# Figure 1: growth time series with across-node mean + min..max band
# --------------------------------------------------------------------------- #
def _annotate_final_values(ax, entries):
    """Place a labeled box of final values on the LEFT side of the panel.

    ``entries`` is a list of (label, value, color). Each row shows the
    description and its end-of-season value in the series colour.
    """
    if not entries:
        return
    x0 = 0.02              # axes-fraction x of the box
    y0 = 0.90              # axes-fraction y of the header row
    dy = 0.072             # vertical spacing between rows
    ax.text(x0, y0, "Final CWAD values:", transform=ax.transAxes,
            va="top", ha="left", fontsize=9, fontweight="bold",
            color="#222222",
            bbox=dict(boxstyle="round", fc="#f5f5f5", ec="#999999", alpha=0.9))
    for i, (label, value, color) in enumerate(entries, start=1):
        ax.text(x0, y0 - i * dy, f"{label}: {value:.0f}",
                transform=ax.transAxes, va="top", ha="left",
                fontsize=9, fontweight="bold", color=color)


def plot_growth_timeseries(sa: pd.DataFrame, meas: pd.DataFrame,
                           node_growth: dict, out_path: Path) -> None:
    abbrevs = list(GROWTH_VARS.keys())
    fig, axes = plt.subplots(len(abbrevs), 1, figsize=(10, 11), sharex=True)

    das_values = [sa["DAS"].to_numpy(dtype=float),
                  meas["DAS"].to_numpy(dtype=float)]

    for ax, letter, abbr in zip(axes, PANEL_LETTERS, abbrevs):
        mat = build_growth_matrix(node_growth, abbr)
        das = mat.index.to_numpy(dtype=float)
        mean = mat.mean(axis=1).to_numpy()
        vmin = mat.min(axis=1).to_numpy()
        vmax = mat.max(axis=1).to_numpy()
        das_values.append(das)

        ax.plot(sa["DAS"], sa[abbr], "-", color=C_STANDALONE, lw=1.8,
                label="Stand-alone DSSAT")
        ax.fill_between(das, vmin, vmax, color=C_BAND, alpha=0.18,
                        label="Min and max across coupled DSSAT nodes")
        ax.plot(das, mean, "--", color=C_MEAN, lw=1.8,
                label="Coupled DSSAT mean")
        ax.plot(meas["DAS"], meas[abbr], "o", color=C_MEASURED, ms=6,
                mfc="white", mew=1.4, label="Measured (field points)")

        if abbr == "CWAD":
            entries = []
            d_sa = sa.dropna(subset=["DAS", abbr])
            if not d_sa.empty:
                entries.append(("Stand-alone DSSAT", d_sa[abbr].iloc[-1],
                                C_STANDALONE))
            if len(das):
                entries.append(("Coupled DSSAT max", vmax[-1], C_MAX))
                entries.append(("Coupled DSSAT mean", mean[-1], C_MEAN))
                entries.append(("Coupled DSSAT min", vmin[-1], C_MIN))
            d_m = meas.dropna(subset=["DAS", abbr])
            if not d_m.empty:
                entries.append(("Measured (field points)", d_m[abbr].iloc[-1],
                                C_MEASURED))
            _annotate_final_values(ax, entries)

        ax.set_ylabel(f"{abbr} [{GROWTH_UNITS[abbr]}]", fontsize=11,
                      fontweight="bold")
        ax.set_title(f"Panel {letter}", loc="left",
                     fontsize=11, fontweight="bold")
        ax.grid(True, ls=":", alpha=0.5)

    axes[0].legend(loc="upper left", fontsize=9, framealpha=0.9)
    axes[-1].set_xlabel("Simulation time (Days)", fontsize=11)

    # Extend x-axis 5 days past the last DAS so end-of-line labels have room.
    das_max = float(np.nanmax(np.concatenate(das_values)))
    axes[-1].set_xlim(right=das_max + 1)

    fig.text(0.5, 0.015,
             "Abbreviations:   " + "    |    ".join(
                 f"{a} = {GROWTH_VARS[a]}" for a in abbrevs),
             ha="center", va="bottom", fontsize=9,
             bbox=dict(boxstyle="round", fc="#f5f5f5", ec="#999999"))

    n_nodes = len(node_growth)
    #fig.suptitle("Stand-alone vs coupled DSSAT-node statistics vs "
    #             f"measurements (SWSW7501, {n_nodes} nodes)",
    #             fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 0.95, 0.97])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {out_path.name}")


# --------------------------------------------------------------------------- #
# Figure 2: end-of-season summary bars (stand-alone + node mean/max/min)
# --------------------------------------------------------------------------- #
def _fmt_nodes(nodes: list) -> str:
    return ", ".join(nodes) if nodes else "n/a"


def plot_evaluate_bars(eval_sa: dict, node_eval: dict, out_path: Path) -> None:
    abbrevs = list(EVAL_VARS.keys())
    fig, axes = plt.subplots(1, len(abbrevs), figsize=(16, 7))

    bar_labels = ["Stand-alone", "Mean", "Max", "Min"]
    bar_colors = [C_STANDALONE, C_MEAN, C_MAX, C_MIN]

    info_lines = []
    for ax, letter, abbr in zip(axes, PANEL_LETTERS, abbrevs):
        st = eval_stats(node_eval, abbr)
        vals = [eval_sa.get(abbr, np.nan), st["mean"], st["max"], st["min"]]

        bars = ax.bar(bar_labels, vals, color=bar_colors,
                      edgecolor="black", width=0.7)
        vmax = np.nanmax(vals) if np.isfinite(np.nanmax(vals)) else 1.0
        if vmax > 0:
            ax.set_ylim(top=vmax * 1.18)
        decimals = EVAL_DECIMALS.get(abbr, 3)
        for rect, v in zip(bars, vals):
            if pd.notna(v):
                ax.annotate(f"{v:.{decimals}f}",
                            xy=(rect.get_x() + rect.get_width() / 2,
                                rect.get_height()),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8)
        ax.set_ylabel(f"{abbr} [{EVAL_UNITS[abbr]}]", fontsize=10,
                      fontweight="bold")
        ax.set_title(f"Panel {letter}", fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", ls=":", alpha=0.5)
        ax.tick_params(axis="x", labelsize=8, rotation=20)

        info_lines.append(
            f"{abbr}:  max -> node {_fmt_nodes(st['max_nodes'])} "
            f"({st['max']:g})   |   min -> node {_fmt_nodes(st['min_nodes'])} "
            f"({st['min']:g})")

    # Shared color legend (bar meaning) - horizontal, centred above the panels.
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, ec="black")
               for c in bar_colors]
    fig.legend(handles,
               ["Stand-alone DSSAT", "Coupled DSSAT mean", "Coupled DSSAT max",
                "Coupled DSSAT min"],
               loc="upper center", bbox_to_anchor=(0.5, 0.95),
               ncol=4, fontsize=10, framealpha=0.9)

    # Abbreviation legend box
    fig.text(0.5, 0.235,
             "Abbreviations:   " + "    |    ".join(
                 f"{a} = {EVAL_VARS[a]}" for a in abbrevs),
             ha="center", va="bottom", fontsize=8.5,
             bbox=dict(boxstyle="round", fc="#f5f5f5", ec="#999999"))

    # Node attribution for each variable, below the abbreviation box
    fig.text(0.5, 0.02,
             "Extremum nodes (across all coupled DSSAT nodes):\n"
             + "\n".join(info_lines),
             ha="center", va="bottom", fontsize=8,
             bbox=dict(boxstyle="round", fc="#eef5ff", ec="#88aacc"))

    n_nodes = len(node_eval)
    #fig.suptitle("End-of-season summary: stand-alone vs Coupled DSSAT -node statistics "
    #             f"(SWSW7501, {n_nodes} nodes)",
    #             fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.30, 1, 0.90])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {out_path.name}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    print(f"Repo root  : {REPO_ROOT}")
    print(f"Stand-alone: {STANDALONE_DIR}")
    print(f"Coupled base: {COUPLED_BASE}")
    print(f"Output dir : {OUTPUT_DIR}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    nodes = discover_nodes(COUPLED_BASE)
    if not nodes:
        raise SystemExit(f"No node folders with DSSAT outputs in {COUPLED_BASE}")
    print(f"Found {len(nodes)} coupled DSSAT nodes "
          f"({nodes[0].name}..{nodes[-1].name})")

    sa_growth = read_plantgro(STANDALONE_DIR / "PlantGro.OUT")
    measured = read_measured(MEASURED_FILE, trno=1)
    # Measured file has only DATE (YYDOY); map its DOY -> DAS via the simulation.
    doy_to_das = sa_growth.dropna(subset=["DOY", "DAS"]).set_index("DOY")["DAS"]
    measured["DAS"] = measured["DOY"].map(doy_to_das)

    print("Reading node outputs...")
    node_growth = {p.name: read_plantgro(p / "PlantGro.OUT") for p in nodes}
    node_eval = {p.name: read_evaluate(p / "Evaluate.OUT") for p in nodes}

    eval_sa = read_evaluate(STANDALONE_DIR / "Evaluate.OUT")

    print("Generating figures...")
    plot_growth_timeseries(sa_growth, measured, node_growth,
                           OUTPUT_DIR / "fig_growth_timeseries.png")
    plot_evaluate_bars(eval_sa, node_eval,
                       OUTPUT_DIR / "fig_evaluate_summary.png")
    print("Done.")


if __name__ == "__main__":
    main()
