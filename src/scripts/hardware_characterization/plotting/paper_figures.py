## paper_figures.py
#
# Regenerates the characterization figures of the RADMA journal paper straight from the measured data,
# with the annotations that used to be added by hand (Inkscape) done in code:
#
#   MOTIVATION_pretrained_benchmarks.pdf  pretrained models: latency / energy / top-1 accuracy
#   MOTIVATION_pretrained_metrics.pdf     pretrained models: correct inferences per s / per J
#   MOTIVATION_punchline.pdf              "champion" pretrained models, time- vs energy-limited
#   EVAL_custom_grouped.pdf               36 custom models grouped by width multiplier
#   EVAL_custom_metric.pdf                36 custom models ranked by correct inferences (full text width)
#   BLOCK.pdf                             model-selection space (which model maximizes correct inferences)
#   EVAL_memory_cliff.pdf                 latency / energy vs compiled model size, on-chip memory limit
#
# Data: data/compiled_characterization.json (latency, energy, top-1 per model; same file the orbit
# simulations use) and the deployed compiled models in data/models/coral_target (file sizes, 1 MB = 1e6 B).
#
#   python paper_figures.py                       # all figures -> results/plots/paper_figures/
#   python paper_figures.py --only BLOCK EVAL_memory_cliff --png

import os
os.environ.setdefault('SOURCE_DATE_EPOCH', '0')  # reproducible PDF metadata

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT_DIR = Path(__file__).resolve().parents[4]
DATA_JSON = ROOT_DIR / 'data/compiled_characterization.json'
MODEL_DIR = ROOT_DIR / 'data/models/coral_target'
OUT_DIR = ROOT_DIR / 'results/plots/paper_figures'

SERIF = {"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
         "mathtext.fontset": "stix"}
EDGE = '#333333'


def fmt_int(v):
    """Single rounding rule for every integer value label (Figs. pretrained_metrics and punchline agree)."""
    return f"{v:.0f}"


def _despine(ax):
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def _save(fig, out_dir, name, png=False, dpi=None):
    path = Path(out_dir) / f"{name}.pdf"
    fig.savefig(path, format='pdf', bbox_inches='tight', **({'dpi': dpi} if dpi else {}))
    if png:
        fig.savefig(path.with_suffix('.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"[PLOT] {path}")
    return path


# ---------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------

PRETRAINED_EXCLUDE = {"MobileNet V1 (TF_ver_2.0)", "MobileNet V2 (TF_ver_2.0)", "Inception V2"}
PRETRAINED_LABEL = {
    "MobileNet V1 (0.25)": "α = 0.25", "MobileNet V1 (0.50)": "α = 0.50",
    "MobileNet V1 (.75)": "α = 0.75", "MobileNet V1 (1.0)": "α = 1.00",
    "EfficientNet-EdgeTpu (S)": "EfficientNet-S", "EfficientNet-EdgeTpu (M)": "EfficientNet-M",
}


def load_pretrained(json_path=DATA_JSON):
    data = json.loads(Path(json_path).read_text())
    rows = [d for d in data if d.get("Source") == "PreTrained" and d["Model name"] not in PRETRAINED_EXCLUDE]
    rows.sort(key=lambda d: d["Measured Inference Time (ms)"])
    for d in rows:
        acc = d["Top-1 Accuracy"] / 100.0
        d["label"] = PRETRAINED_LABEL.get(d["Model name"], d["Model name"])
        d["mbv1"] = d["Model name"].startswith("MobileNet V1")
        d["correct_inf_sec"] = 1000.0 / d["Measured Inference Time (ms)"] * acc
        d["correct_inf_joule"] = 1000.0 / d["Energy per Inference (mJ)"] * acc
    return rows


def load_custom(json_path=DATA_JSON, model_dir=MODEL_DIR):
    data = json.loads(Path(json_path).read_text())
    rows = []
    for d in data:
        if d.get("Source") != "Custom":
            continue
        m = re.match(r"Grid A([\d.]+) D(\d+)", d["Model name"])
        alpha, depth = float(m.group(1)), int(m.group(2))
        tfl = Path(model_dir) / f"Grid_A{alpha}_D{depth:02d}_quant_edgetpu.tflite"
        rows.append({
            "Model name": d["Model name"], "Alpha": alpha, "Depth": depth,
            "Top-1 Accuracy": d["Top-1 Accuracy"],
            "Measured Inference Time (ms)": d["Measured Inference Time (ms)"],
            "Energy per Inference (mJ)": d["Energy per Inference (mJ)"],
            "Compiled size (MB)": tfl.stat().st_size / 1e6 if tfl.exists() else np.nan,
        })
    df = pd.DataFrame(rows).sort_values(["Alpha", "Depth"]).reset_index(drop=True)
    acc = df["Top-1 Accuracy"] / 100.0
    df["Inf_per_Sec"] = 1000.0 / df["Measured Inference Time (ms)"]
    df["Inf_per_Joule"] = 1000.0 / df["Energy per Inference (mJ)"]
    df["Correct_Inf_per_Sec"] = df["Inf_per_Sec"] * acc
    df["Correct_Inf_per_Joule"] = df["Inf_per_Joule"] * acc
    return df


def model_label(alpha, depth, sep=" "):
    return f"α={alpha:.2f}{sep}D={depth}"


def memory_limit_bounds(df, jump=1.8):
    """
    (largest compiled size that stays fast, smallest compiled size that steps up). A model 'steps up' when
    its latency exceeds `jump` x the latency trend of the on-chip models of its own width family.
    """
    fast, slow = [], []
    for _, g in df.groupby("Alpha"):
        g = g.sort_values("Depth")
        base = g["Measured Inference Time (ms)"].iloc[0]
        for _, r in g.iterrows():
            # on-chip latency grows < 1 ms per depth step; a spill multiplies it
            (slow if r["Measured Inference Time (ms)"] > jump * base else fast).append(r["Compiled size (MB)"])
    return max(fast), min(slow)


# ---------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------

def bracket_under_labels(fig, ax, idxs, text, fontsize, pad_pt=5.0, tick_pt=4.0, lw=1.6, right_inset=0.35):
    """
    Horizontal bracket (ends turned up) under the rotated x tick labels idxs, with `text` centered below it.
    The right end stops `right_inset` tick spacings short of the last tick so it clears the next label.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    labels = ax.get_xticklabels()
    bbs = [labels[i].get_window_extent(r) for i in idxs]
    spacing = ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0]
    x0 = min(b.x0 for b in bbs)
    x1 = max(ax.transData.transform((i, 0))[0] for i in idxs) - right_inset * spacing
    y = min(b.y0 for b in bbs) - pad_pt * fig.dpi / 72.0
    dy = tick_pt * fig.dpi / 72.0
    inv = fig.transFigure.inverted()
    pts = inv.transform([(x0, y + dy), (x0 + dy, y), (x1 - dy, y), (x1, y + dy)])
    fig.add_artist(Line2D(pts[:, 0], pts[:, 1], color='black', lw=lw, transform=fig.transFigure,
                          solid_capstyle='butt', solid_joinstyle='miter'))
    xc, yt = inv.transform(((x0 + x1) / 2, y - 2.0 * fig.dpi / 72.0))
    fig.text(xc, yt, text, ha='center', va='top', fontsize=fontsize)


# ---------------------------------------------------------------------------------------------------------
# Fig. 2 / Fig. 3: pretrained models
# ---------------------------------------------------------------------------------------------------------

def _pretrained_bars(rows, panels, filename, out_dir, png):
    plt.rcParams.update(SERIF)
    labels = [d["label"] for d in rows]
    x = np.arange(len(rows))
    colors = plt.get_cmap('magma_r')(np.linspace(0.2, 0.8, len(rows)))
    fig, axes = plt.subplots(nrows=len(panels), ncols=1, sharex=True, figsize=(7, 6))
    for ax, (vals, title, ylabel, ylim_top) in zip(axes, panels):
        ax.bar(x, vals, color=colors, edgecolor=EDGE, linewidth=0.8)
        ax.set_title(title, fontsize=14, fontweight='bold', pad=10)
        ax.set_ylabel(ylabel, fontsize=13)
        ax.tick_params(axis="y", labelsize=12)
        _despine(ax)
        ax.set_ylim(0, ylim_top if ylim_top else max(vals) * 1.35)
        for j, v in enumerate(vals):
            ax.text(x[j], v * 1.05, fmt_int(v), ha='center', va='bottom', fontsize=12)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=12)
    plt.tight_layout()
    bracket_under_labels(fig, axes[-1], [i for i, d in enumerate(rows) if d["mbv1"]], "MobileNet V1", 12)
    return _save(fig, out_dir, filename, png)


def fig_pretrained_benchmarks(out_dir, png=False):
    rows = load_pretrained()
    panels = [([d["Measured Inference Time (ms)"] for d in rows], "Edge TPU Time per Inference", "Latency (ms)", None),
              ([d["Energy per Inference (mJ)"] for d in rows], "Edge TPU Energy per Inference", "Energy (mJ)", None),
              ([d["Top-1 Accuracy"] for d in rows], "Edge TPU Classification Accuracy (Top-1)", "Percent (%)", 115)]
    return _pretrained_bars(rows, panels, "MOTIVATION_pretrained_benchmarks", out_dir, png)


def fig_pretrained_metrics(out_dir, png=False):
    rows = load_pretrained()
    panels = [([d["correct_inf_sec"] for d in rows], "Average Correct Inferences per Second", "Inferences/s", None),
              ([d["correct_inf_joule"] for d in rows], "Average Correct Inferences per Joule", "Inferences/J", None)]
    return _pretrained_bars(rows, panels, "MOTIVATION_pretrained_metrics", out_dir, png)


# ---------------------------------------------------------------------------------------------------------
# Fig. 5: punchline (same data, same metric and same rounding as Fig. 3)
# ---------------------------------------------------------------------------------------------------------

def fig_punchline(out_dir, png=False):
    plt.rcParams.update(SERIF)
    rows = load_pretrained()
    champions = {
        "Fastest": min(rows, key=lambda d: d["Measured Inference Time (ms)"]),
        "Least Energy": min(rows, key=lambda d: d["Energy per Inference (mJ)"]),
        "Most Accurate": max(rows, key=lambda d: d["Top-1 Accuracy"]),
        "Max Corr. Inf/s": max(rows, key=lambda d: d["correct_inf_sec"]),
        "Max Corr. Inf/J": max(rows, key=lambda d: d["correct_inf_joule"]),
    }
    colors = plt.get_cmap('magma_r')(np.linspace(0.2, 0.8, 5))
    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(3.5, 4.0), gridspec_kw={'hspace': 1.6})
    for ax, key, title, ylabel in ((axes[0], "correct_inf_sec", "Time-Limited Scenario", "Correct Inferences\n(per Second)"),
                                   (axes[1], "correct_inf_joule", "Energy-Limited Scenario", "Correct Inferences\n(per Joule)")):
        pairs = sorted(((role, m) for role, m in champions.items()), key=lambda p: p[1][key])
        vals = [m[key] for _, m in pairs]
        x = np.arange(len(pairs))
        ax.bar(x, vals, color=colors, edgecolor=EDGE, linewidth=0.8)
        ax.set_title(title, fontsize=10, pad=6)
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.tick_params(axis='y', labelsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{role}\n{m['label']}" for role, m in pairs], rotation=35, ha="right",
                           rotation_mode="anchor", fontsize=8)
        _despine(ax)
        ax.set_ylim(0, max(vals) * 1.3)
        for j, v in enumerate(vals):
            ax.text(j, v + max(vals) * 0.02, fmt_int(v), ha='center', va='bottom', fontsize=8, fontweight='bold')
        ax._pairs = pairs
    for ax in axes:
        bracket_under_labels(fig, ax, [i for i, (_, m) in enumerate(ax._pairs) if m["mbv1"]], "MobileNet V1", 8,
                             lw=1.3, pad_pt=3.0, right_inset=0.0)
    return _save(fig, out_dir, "MOTIVATION_punchline", png)


# ---------------------------------------------------------------------------------------------------------
# Fig. 10: custom models grouped by alpha
# ---------------------------------------------------------------------------------------------------------

def fig_custom_grouped(out_dir, png=False):
    plt.rcParams.update(SERIF)
    df = load_custom()
    alphas = sorted(df['Alpha'].unique())
    depths = sorted(df['Depth'].unique())
    x = np.arange(len(alphas))
    width = 0.9 / len(depths)
    colors = plt.get_cmap('magma_r')(np.linspace(0.2, 0.8, len(depths)))
    lo_fast, hi_slow = memory_limit_bounds(df)

    fig, axes = plt.subplots(nrows=3, ncols=1, sharex=True, figsize=(3.4, 4.1), gridspec_kw={'hspace': 0.42})

    def offset(i):
        return (i - len(depths) / 2) * width + width / 2

    def value(col, a, d):
        return df[(df.Alpha == a) & (df.Depth == d)][col].item()

    def group_row(ax, col, title, ylabel, ylim):
        for i, d in enumerate(depths):
            ax.bar(x + offset(i), [value(col, a, d) for a in alphas], width, color=colors[i],
                   edgecolor=EDGE, linewidth=0.4, label=f"Depth {d}")
        for j, a in enumerate(alphas):
            g = df[df.Alpha == a][col]
            ax.text(x[j], g.max() + 0.03 * ylim, f"{fmt_int(g.min())}–{fmt_int(g.max())}", ha='center',
                    va='bottom', fontsize=7, zorder=5,
                    bbox=dict(boxstyle='square,pad=0.05', fc='white', ec='none'))
        ax.set_title(title, fontsize=9.5, pad=3)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.tick_params(axis='y', labelsize=8)
        ax.set_ylim(0, ylim)
        _despine(ax)

    group_row(axes[0], "Measured Inference Time (ms)", "Edge TPU Time per Inference", "Latency (ms)", 290)
    axes[0].legend(loc='upper left', bbox_to_anchor=(0.0, 1.06), ncol=3, fontsize=6.5, frameon=False,
                   handlelength=1.2, columnspacing=0.8, handletextpad=0.4, borderaxespad=0.1)
    group_row(axes[1], "Energy per Inference (mJ)", "Edge TPU Energy per Inference", "Energy (mJ)", 240)
    group_row(axes[2], "Top-1 Accuracy", "Classification Accuracy (Top-1)", "Accuracy\n(%)", 110)

    # callout: the step is where the compiled model no longer fits in on-chip memory
    ax = axes[1]
    a125, a150 = alphas.index(1.25), alphas.index(1.5)
    targets = [(x[a125] + offset(depths.index(10)), value("Energy per Inference (mJ)", 1.25, 10)),
               (x[a150] + offset(depths.index(4)), value("Energy per Inference (mJ)", 1.5, 4))]
    txt = (f"Step: compiled model exceeds the\n~8 MB on-chip memory (between\n"
           f"{lo_fast:.2f} MB and {hi_slow:.2f} MB)")
    tx, ty = -0.45, 228
    t = ax.text(tx, ty, txt, fontsize=6.5, va='top', ha='left', linespacing=1.15,
                bbox=dict(boxstyle='square,pad=0.3', fc='#e6e6e6', ec='#3b0f70', lw=0.8))
    fig.canvas.draw()
    bb = t.get_bbox_patch().get_window_extent(fig.canvas.get_renderer())
    sx, sy = ax.transData.inverted().transform((bb.x1 - 0.12 * bb.width, bb.y0))   # bottom edge of the box
    for (bx, by) in targets:
        ax.annotate('', xy=(bx, by + 3), xytext=(sx, sy), arrowprops=dict(arrowstyle='-|>', color='#3b0f70',
                    lw=0.8, mutation_scale=7, shrinkA=0, shrinkB=0))

    axes[2].set_xticks(x)
    axes[2].set_xticklabels([f"{a:g}" if a not in (1.0,) else "1.0" for a in alphas], fontsize=8.5)
    axes[2].set_xlabel(r"Width Multiplier ($\alpha$)", fontsize=9.5)
    return _save(fig, out_dir, "EVAL_custom_grouped", png)


# ---------------------------------------------------------------------------------------------------------
# Fig. 11: ranked total vs correct inferences, full text width
# ---------------------------------------------------------------------------------------------------------

def fig_custom_metric(out_dir, png=False):
    plt.rcParams.update(SERIF)
    df = load_custom()
    alphas = sorted(df['Alpha'].unique())
    acolor = dict(zip(alphas, plt.get_cmap('magma_r')(np.linspace(0.2, 0.85, len(alphas)))))

    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(6.5, 4.6), gridspec_kw={'hspace': 0.9})
    fig.subplots_adjust(left=0.085, right=0.985)
    for ax, total_col, correct_col, title, ylabel in (
            (axes[0], "Inf_per_Sec", "Correct_Inf_per_Sec", "Total and Correct Inferences per Second",
             "Inferences per second"),
            (axes[1], "Inf_per_Joule", "Correct_Inf_per_Joule", "Total and Correct Inferences per Joule",
             "Inferences per joule")):
        s = df.sort_values(correct_col, ascending=True).reset_index(drop=True)
        x = np.arange(len(s))
        c = [acolor[a] for a in s.Alpha]
        ax.bar(x, s[correct_col], color=c, edgecolor=EDGE, linewidth=0.5, width=0.78)
        ax.bar(x, s[total_col] - s[correct_col], bottom=s[correct_col], color=c, alpha=0.3,
               edgecolor=EDGE, linewidth=0.5, width=0.78)
        ax.set_title(title, fontsize=10, pad=4)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.tick_params(axis='y', labelsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"α={a:g}, D={d}" for a, d in zip(s.Alpha, s.Depth)], rotation=90, fontsize=7.5)
        ax.tick_params(axis='x', length=2, pad=2)
        ax.set_xlim(-0.7, len(s) - 0.3)
        ax.set_ylim(0, s[total_col].max() * 1.08)
        ax.yaxis.grid(True, color='#dddddd', linewidth=0.5)
        ax.set_axisbelow(True)
        _despine(ax)
    handles = [Patch(facecolor=acolor[a], edgecolor=EDGE, linewidth=0.5, label=f"α={a:.2f}") for a in alphas]
    handles += [Patch(facecolor='#555555', edgecolor=EDGE, linewidth=0.5, label="Correct (opaque)"),
                Patch(facecolor='#555555', alpha=0.3, edgecolor=EDGE, linewidth=0.5, label="Incorrect (translucent)")]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.535, 0.93), ncol=8, fontsize=7.5,
               frameon=False, handlelength=1.0, columnspacing=0.6, handletextpad=0.35, borderaxespad=0.0)
    return _save(fig, out_dir, "EVAL_custom_metric", png)


# ---------------------------------------------------------------------------------------------------------
# Fig. 12: selection space ("the block")
# ---------------------------------------------------------------------------------------------------------

def selection_surface(df, resolution=300, margin=1.05):
    """Expected-correct-maximizing model over (demand inf/s, required inf/J) as in Eq. (select)."""
    max_s = df["Inf_per_Sec"].max() * margin
    max_j = df["Inf_per_Joule"].max() * margin
    X, Y = np.meshgrid(np.linspace(1e-3, max_s, resolution), np.linspace(1e-3, max_j, resolution))
    inf_s = df["Inf_per_Sec"].to_numpy()[:, None, None]
    inf_j = df["Inf_per_Joule"].to_numpy()[:, None, None]
    acc = df["Top-1 Accuracy"].to_numpy()[:, None, None] / 100.0
    usable = np.minimum(inf_s, np.minimum((X / Y) * inf_j, X))   # time, energy (budget X/Y J per s), demand
    correct = usable * acc
    best = np.argmax(correct, axis=0)
    Z = correct.max(axis=0) / X * 100.0
    return X, Y, Z, best, max_s, max_j


def non_dominated(df):
    a, t, e = (df[c].to_numpy() for c in ("Top-1 Accuracy", "Measured Inference Time (ms)", "Energy per Inference (mJ)"))
    keep = []
    for i in range(len(df)):
        dom = (a >= a[i]) & (t <= t[i]) & (e <= e[i]) & ((a > a[i]) | (t < t[i]) | (e < e[i]))
        if not dom.any():
            keep.append(i)
    return keep


def fig_block(out_dir, png=False, resolution=300, req_s=60.0, req_j=60.0):
    from mpl_toolkits.mplot3d import proj3d
    plt.rcParams.update(SERIF)
    df = load_custom()
    X, Y, Z, best, max_s, max_j = selection_surface(df, resolution)
    winners = sorted(np.unique(best), key=lambda i: (df.Alpha[i], df.Depth[i]))
    # spread magma over the selected models only (not all 36) so neighbouring selections stay distinguishable
    model_colors = np.zeros((len(df), 4))
    model_colors[winners] = plt.get_cmap("magma")(np.linspace(0.1, 0.9, len(winners)))
    color_grid = model_colors[best]
    nd = non_dominated(df)
    print(f"[BLOCK] axes: 0..{max_s:.1f} inf/s, 0..{max_j:.1f} inf/J")
    print(f"[BLOCK] selected somewhere ({len(winners)}): {[df['Model name'][i] for i in winners]}")
    print(f"[BLOCK] non-dominated ({len(nd)}): {[df['Model name'][i] for i in nd]}")
    print(f"[BLOCK] non-dominated but never selected: {[df['Model name'][i] for i in nd if i not in winners]}")

    X_pad, Y_pad = np.pad(X, 1, mode='edge'), np.pad(Y, 1, mode='edge')
    Z_pad = np.pad(Z, 1, mode='constant', constant_values=0.0)
    C_pad = np.pad(color_grid, ((1, 1), (1, 1), (0, 0)), mode='edge')

    fig = plt.figure(figsize=(7.2, 2.75))
    lab = dict(fontsize=7.5, labelpad=-3)

    def render(ax, elev, azim, hide=None, title="", pad=0.0):
        ax.computed_zorder = False
        # rasterized (at 400 dpi): thousands of vector faces show white seams in some PDF viewers
        ax.plot_surface(X_pad, Y_pad, Z_pad, facecolors=C_pad, edgecolor='none', linewidth=0,
                        antialiased=False, rcount=70, ccount=70, shade=False, zorder=1, rasterized=True)
        # a little room below 0 keeps the side views' z tick labels off the surface walls
        ax.set_xlim(-pad * max_s, max_s)
        ax.set_ylim(-pad * max_j, max_j)
        ax.set_zlim(0, 100)
        ax.set_xlabel("Inferences / s" if hide != 'x' else "", **lab)
        ax.set_ylabel("Inferences / J" if hide != 'y' else "", **lab)
        ax.set_zlabel("Correctly processed (%)" if hide != 'z' else "", **lab)
        if hide:
            getattr(ax, f"set_{hide}ticks")([])
            getattr(ax, f"{hide}axis").line.set_visible(False)   # the hidden axis points at the viewer
        ax.grid(False)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax.tick_params(axis='both', which='major', labelsize=6, pad=-2)
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(title, fontsize=8.5, pad=0, y=1.0)
        try:
            ax.set_box_aspect(None, zoom=1.0)
        except TypeError:
            pass

    axs = [fig.add_subplot(1, 4, k, projection='3d') for k in (1, 2, 3, 4)]
    render(axs[0], 90, -90, 'z', "Model Resource\nRequirements", pad=0.06)
    render(axs[1], 0, -90, 'y', "Correct Inferences vs.\nTime Requirement", pad=0.06)
    render(axs[2], 0, 180, 'x', "Correct Inferences vs.\nEnergy Requirement", pad=0.06)
    axs[2].set_ylim(max_j, -0.06 * max_j)   # seen from the x = 0 side; flip so inferences/J increases to the right
    render(axs[3], 35, 230, None, "Dividing Models by\nResource Constraints")
    axs[3].set_zlabel("")       # same z axis as the two side views; its label would collide with panel 3

    # right panel: constraint planes at req_s and req_j, feasible quadrant outlined in green
    ax = axs[3]
    xs, ys = X[0], Y[:, 0]
    i_s, i_j = np.searchsorted(xs, req_s), np.searchsorted(ys, req_j)
    # constraint planes, drawn only above the surface so they do not wash out its colors
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    plane_s = [(xs[i_s], y, z) for y, z in zip(ys, Z[:, i_s])] + [(xs[i_s], ys[-1], 100.0), (xs[i_s], ys[0], 100.0)]
    plane_j = [(x, ys[i_j], z) for x, z in zip(xs, Z[i_j, :])] + [(xs[-1], ys[i_j], 100.0), (xs[0], ys[i_j], 100.0)]
    ax.add_collection3d(Poly3DCollection([plane_s, plane_j], facecolor='#606060', alpha=0.35, edgecolor='none',
                                         zorder=2))

    def edge(path):
        px, py, pz = zip(*path)
        return np.array(px), np.array(py), np.array(pz) + 0.5

    red_paths = [[(xs[i], ys[0], Z[0, i]) for i in range(len(xs))],            # y = 0
                 [(xs[0], ys[j], Z[j, 0]) for j in range(len(ys))],            # x = 0
                 [(xs[i], ys[-1], Z[-1, i]) for i in range(i_s + 1)],          # y = max, x < req_s
                 [(xs[-1], ys[j], Z[j, -1]) for j in range(i_j + 1)]]          # x = max, y < req_j
    green_paths = [[(xs[i], ys[-1], Z[-1, i]) for i in range(i_s, len(xs))],
                   [(xs[-1], ys[j], Z[j, -1]) for j in range(i_j, len(ys))],
                   [(xs[i_s], ys[j], Z[j, i_s]) for j in range(i_j, len(ys))],
                   [(xs[i], ys[i_j], Z[i_j, i]) for i in range(i_s, len(xs))]]
    for p in red_paths:
        ax.plot(*edge(p), color='red', lw=0.9, zorder=3)
    for p in green_paths:
        ax.plot(*edge(p), color='#00b000', lw=1.1, zorder=4)

    def proj(px, py, pz):
        x2, y2, _ = proj3d.proj_transform(px, py, pz, ax.get_proj())
        return x2, y2

    ax.annotate("Infeasible\nregion", xy=proj(0.25 * max_s, max_j, Z[-1, len(xs) // 4]), xytext=(-0.02, 0.92),
                textcoords='axes fraction', fontsize=7, ha='left', va='top',
                arrowprops=dict(arrowstyle='-|>', color='red', lw=0.8, mutation_scale=6))
    ax.annotate("Feasible\nregion", xy=proj(0.85 * max_s, max_j, Z[-1, int(len(xs) * 0.85)]), xytext=(0.86, 0.86),
                textcoords='axes fraction', fontsize=7, ha='left', va='top',
                arrowprops=dict(arrowstyle='-|>', color='#00b000', lw=0.8, mutation_scale=6))

    plt.subplots_adjust(wspace=0.02, bottom=0.2, top=0.86, left=0.0, right=1.0)
    handles = [Patch(color=model_colors[i], label=f"α = {df.Alpha[i]:.2f}, D = {df.Depth[i]}") for i in winners]
    fig.legend(handles=handles, loc='lower center', ncol=6, bbox_to_anchor=(0.5, -0.06), fontsize=7,
               title="Models selected for maximal correct inferences at each constraint combination",
               title_fontsize=7.5, handlelength=1.5, columnspacing=1.0, handletextpad=0.4)
    return _save(fig, out_dir, "BLOCK", png, dpi=400)


# ---------------------------------------------------------------------------------------------------------
# Fig. 13: latency / energy vs compiled size, on-chip memory limit
# ---------------------------------------------------------------------------------------------------------

def fig_memory_cliff(out_dir, png=False):
    plt.rcParams.update(SERIF)
    df = load_custom()
    lo, hi = memory_limit_bounds(df)
    print(f"[MEMORY] largest model without the step: {lo:.3f} MB; smallest model with it: {hi:.3f} MB")
    for _, r in df[(df["Compiled size (MB)"] >= lo - 1.0) & (df["Compiled size (MB)"] <= hi + 0.5)] \
            .sort_values("Compiled size (MB)").iterrows():
        print(f"         {r['Model name']:16s} {r['Compiled size (MB)']:6.3f} MB  "
              f"{r['Measured Inference Time (ms)']:6.1f} ms  {r['Energy per Inference (mJ)']:6.1f} mJ")

    alphas = sorted(df.Alpha.unique())
    colors = plt.get_cmap('magma_r')(np.linspace(0.2, 0.95, len(alphas)))
    markers = ['o', 's', '^', 'D', 'v', 'P']
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(3.4, 3.4), gridspec_kw={'hspace': 0.12})
    for ax, col, ylabel in ((axes[0], "Measured Inference Time (ms)", "Latency (ms)"),
                            (axes[1], "Energy per Inference (mJ)", "Energy (mJ)")):
        ax.axvspan(lo, hi, facecolor='#4a90c2', alpha=0.35, edgecolor='none', zorder=0)
        for a, c, mk in zip(alphas, colors, markers):
            g = df[df.Alpha == a].sort_values("Compiled size (MB)")
            ax.plot(g["Compiled size (MB)"], g[col], color=c, lw=1.0, marker=mk, ms=3.6, mec='#333333', mew=0.4,
                    label=f"α={a}", zorder=3)
        ax.set_yscale('log')
        ax.set_ylabel(ylabel, fontsize=9)
        ax.tick_params(axis='both', labelsize=8)
        ax.grid(True, which='both', color='#e5e5e5', linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].legend(loc='upper left', ncol=2, fontsize=7, frameon=False, handlelength=2.0, columnspacing=1.0)
    axes[1].text(lo - 0.15, 75, f"On-chip\nmemory limit\n({lo:.2f}–{hi:.2f} MB)", fontsize=7, va='center',
                 ha='right', color='#1f5a85')
    axes[1].xaxis.set_major_locator(plt.MultipleLocator(2))
    axes[1].set_xlabel("Compiled Edge TPU model size (MB)", fontsize=9)
    axes[1].set_xlim(0, df["Compiled size (MB)"].max() * 1.05)
    return _save(fig, out_dir, "EVAL_memory_cliff", png)


def fig_switch_cost_lr(out_dir, png=False, name="SWITCH_cost_vs_size_lr"):
    """Switch time / energy vs compiled size, side by side (rebuilt from model_switching_results.json)."""
    plt.rcParams.update(SERIF)
    sw = json.loads((ROOT_DIR / 'model_switching_results.json').read_text())
    df = load_custom().set_index(["Alpha", "Depth"])
    rows = []
    for ak, deps in sw.items():
        for dk, v in deps.items():
            a, d = int(ak[1:]) / 100.0, int(dk.split('_')[1])
            rows.append({"Alpha": a, "size": df.loc[(a, d), "Compiled size (MB)"],
                         "time": v["switching_time_s"], "energy": v["energy_J"]})
    d = pd.DataFrame(rows)
    alphas = sorted(d.Alpha.unique())
    colors = plt.get_cmap('magma_r')(np.linspace(0.2, 0.95, len(alphas)))
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.4), gridspec_kw={'wspace': 0.3})
    xs = np.linspace(0, d["size"].max() * 1.05, 2)
    for ax, col, ylabel, unit, tag in ((axes[0], "time", "Switch time (s)", "s", "(a)"),
                                       (axes[1], "energy", "Switch energy (J)", "J", "(b)")):
        m, b = np.polyfit(d["size"], d[col], 1)
        r2 = 1 - ((d[col] - (m * d["size"] + b)) ** 2).sum() / ((d[col] - d[col].mean()) ** 2).sum()
        print(f"[SWITCH] {col}: slope={m:.4f} {unit}/MB intercept={b:.4f} {unit} R2={r2:.4f} "
              f"range={d[col].min():.2f}-{d[col].max():.2f}")
        ax.plot(xs, m * xs + b, ls='--', color='#777777', lw=1.0, zorder=1,
                label=f"Fit: {m:.3f} {unit}/MB, $R^2$={r2:.4f}")
        for a, c in zip(alphas, colors):
            g = d[d.Alpha == a]
            ax.scatter(g["size"], g[col], s=14, color=c, edgecolor=EDGE, linewidth=0.4, zorder=3,
                       label=(f"α={a:g}" if a % 1 else f"α={a:.1f}") if col == "time" else None)
        ax.set_xlim(0, xs[-1]); ax.set_ylim(0, d[col].max() * 1.08)
        ax.set_xlabel("Compiled Edge TPU model size (MB)", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.tick_params(axis='both', labelsize=8)
        ax.grid(True, color='#e5e5e5', linewidth=0.5); ax.set_axisbelow(True)
        ax.text(-0.02, 1.03, tag, transform=ax.transAxes, fontsize=9, va='bottom', ha='right')
    h, l = axes[0].get_legend_handles_labels()
    for ax in axes:
        ax.legend(*[x[:1] for x in ax.get_legend_handles_labels()], loc='upper left', fontsize=6.5, frameon=False,
                  bbox_to_anchor=(0.0, 0.96))
    fig.legend(h[1:], l[1:], loc='lower center', ncol=len(alphas), fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, -0.17), handletextpad=0.1, columnspacing=1.2)
    return _save(fig, out_dir, name, png)


FIGURES = {
    "MOTIVATION_pretrained_benchmarks": fig_pretrained_benchmarks,
    "MOTIVATION_pretrained_metrics": fig_pretrained_metrics,
    "MOTIVATION_punchline": fig_punchline,
    "EVAL_custom_grouped": fig_custom_grouped,
    "EVAL_custom_metric": fig_custom_metric,
    "BLOCK": fig_block,
    "EVAL_memory_cliff": fig_memory_cliff,
    "SWITCH_cost_vs_size_lr": fig_switch_cost_lr,
}


def main():
    p = argparse.ArgumentParser(description="RADMA paper characterization figures")
    p.add_argument('--out', default=str(OUT_DIR))
    p.add_argument('--only', nargs='+', choices=sorted(FIGURES), default=None)
    p.add_argument('--png', action='store_true', help="also write a PNG preview next to each PDF")
    args = p.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for name in args.only or FIGURES:
        FIGURES[name](args.out, png=args.png)


if __name__ == "__main__":
    main()
