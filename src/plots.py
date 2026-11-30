"""Report figures from the evaluate.py output (+ training curves from the runs).

    python src/plots.py --runs <.../nutriscan/runs>
    python src/plots.py --runs ... --eval <.../runs/eval_fruit> --out figs/

Figures (PNG, 200 dpi, written to <eval>/figs by default):
  fig1_error_seen_unseen.png  calorie and mass % error per model, seen vs unseen
  fig2_gap.png                gap = unseen - seen per model
  fig3_depth_effect.png       gap(A) - gap(depth model), per metric
  fig4_decomposition.png      gap split into portion (mass) and food type (kcal/g)
  fig5_training_curves.png    validation loss per epoch, one panel per model
  fig6_comparisons.png        model vs model in the same setting (seen and unseen)
All whiskers are 95% bootstrap CIs over plates.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

MODEL_ORDER = ["A", "B", "Bplus"]
MODEL_NAME = {"A": "A: photo", "B": "B: photo + depth", "Bplus": "B+: two-branch fusion"}
MODEL_TICK = {"A": "A\nphoto", "B": "B\nphoto + depth", "Bplus": "B+\ntwo-branch fusion"}
# Two categorical slots (validated: CVD dE 24.7, normal-vision dE 33.6 on #fcfcfb).
C1, C2 = "#2a78d6", "#eb6834"
NEUTRAL = "#52514e"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
METRIC_LABEL = {
    "cal_pct": "Calorie error (%)", "mass_pct": "Mass error (%)",
    "cal_mae": "Calorie error (kcal)", "mass_mae": "Mass error (g)",
    "mass_log": "Portion error (|log mass|)", "kcalpg_log": "Food-type error (|log kcal/g|)",
}


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False,
    })


def models_in(df, col="model"):
    return [m for m in MODEL_ORDER if m in set(df[col])]


def err_bars(ax, x, val, lo, hi, color, width, label=None):
    yerr = np.vstack([val - lo, hi - val])
    ax.bar(x, val, width, color=color, edgecolor=SURFACE, linewidth=2, label=label, zorder=2)
    ax.errorbar(x, val, yerr=yerr, fmt="none", ecolor=INK, elinewidth=1.2, capsize=3, zorder=3)


def fig_error(metrics, out, food="fruit"):
    ms = models_in(metrics)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, metric in zip(axes, ["cal_pct", "mass_pct"]):
        x = np.arange(len(ms))
        for off, setting, color in [(-0.19, "seen", C1), (0.19, "unseen", C2)]:
            d = metrics[(metrics.metric == metric) & (metrics.setting == setting)].set_index("model").reindex(ms)
            err_bars(ax, x + off, d.value.values, d.ci_low.values, d.ci_high.values, color, 0.36,
                     label=f"{setting.capitalize()} {food}")
            for xi, v in zip(x + off, d.value.values):
                ax.text(xi, v / 2, f"{v:.1f}", ha="center", va="center", fontsize=8, color="white")
        ax.set_xticks(x, [MODEL_TICK[m] for m in ms], fontsize=9)
        ax.set_title(METRIC_LABEL[metric])
        ax.margins(y=0.12)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 0.99))
    fig.suptitle(f"Test error on held-out {food} dishes (seed-averaged)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "fig1_error_seen_unseen.png", dpi=200)
    plt.close(fig)


def point_ci(ax, labels, val, lo, hi, color=NEUTRAL):
    y = np.arange(len(labels))[::-1]
    ax.errorbar(val, y, xerr=np.vstack([val - lo, hi - val]), fmt="o", color=color,
                ecolor=color, elinewidth=2, capsize=4, markersize=8, zorder=3)
    ax.axvline(0, color=MUTED, linewidth=1, linestyle="--", zorder=1)
    ax.set_yticks(y, labels)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))       # keep tick labels from colliding
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    for yi, v, h in zip(y, val, hi):
        ax.text(h, yi, f"  {v:+.2f}", fontsize=8, color=INK, va="center")
    lo_lim, hi_lim = ax.get_xlim()
    ax.set_xlim(lo_lim, hi_lim + 0.22 * (hi_lim - lo_lim))      # room for the value labels


def fig_gap(gaps, out, food="fruit"):
    ms = models_in(gaps)
    fig, axes = plt.subplots(1, 2, figsize=(9, 1.6 + 0.6 * len(ms)), squeeze=False)
    for ax, metric in zip(axes[0], ["cal_pct", "mass_pct"]):
        d = gaps[gaps.metric == metric].set_index("model").reindex(ms)
        point_ci(ax, [MODEL_NAME[m] for m in ms], d.gap.values, d.ci_low.values, d.ci_high.values)
        ax.set_title(f"Gap in {METRIC_LABEL[metric].lower()}")
        ax.set_xlabel("unseen - seen (percentage points)")
    fig.suptitle(f"How much worse each model is on unseen {food}", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "fig2_gap.png", dpi=200)
    plt.close(fig)


def fig_depth_effect(effects, out):
    if effects.empty:
        print("  skip fig3: no depth model results yet")
        return
    metrics = ["cal_pct", "mass_pct", "mass_log", "kcalpg_log"]
    comps = [c for c in ["A - B", "A - Bplus"] if c in set(effects["compare"])]
    fig, axes = plt.subplots(1, len(metrics), figsize=(12, 1.6 + 0.6 * len(comps)), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        d = effects[effects.metric == metric].set_index("compare").reindex(comps)
        names = [c.replace("Bplus", "B+") for c in comps]
        point_ci(ax, names, d.depth_effect.values, d.ci_low.values, d.ci_high.values)
        ax.set_title(METRIC_LABEL[metric], fontsize=10)
        if ax is not axes[0][0]:
            ax.set_yticklabels([])
    fig.suptitle("Depth effect = gap(A) - gap(depth model);  > 0 means depth shrinks the unseen gap",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "fig3_depth_effect.png", dpi=200)
    plt.close(fig)


def fig_decomposition(gaps, out):
    ms = models_in(gaps)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(ms))
    for off, metric, color, label in [(-0.19, "mass_log", C1, "Portion (mass)"),
                                      (0.19, "kcalpg_log", C2, "Food type (kcal per gram)")]:
        d = gaps[gaps.metric == metric].set_index("model").reindex(ms)
        err_bars(ax, x + off, d.gap.values, d.ci_low.values, d.ci_high.values, color, 0.36, label=label)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xticks(x, [MODEL_TICK[m] for m in ms], fontsize=9)
    ax.set_ylabel("gap in mean |log error|")
    ax.margins(y=0.15)
    ax.legend(loc="upper right")
    ax.set_title("Where the unseen-food error comes from", loc="left")
    fig.tight_layout()
    fig.savefig(out / "fig4_decomposition.png", dpi=200)
    plt.close(fig)


def fig_comparisons(comps, out, food="fruit"):
    if comps.empty:
        print("  skip fig6: no depth model results yet")
        return
    pairs = [c for c in ["A - B", "A - Bplus", "B - Bplus"] if c in set(comps["compare"])]
    names = [c.replace("Bplus", "B+") for c in pairs]
    fig, axes = plt.subplots(1, 2, figsize=(9, 1.8 + 0.7 * len(pairs)), squeeze=False)
    for ax, metric in zip(axes[0], ["cal_pct", "mass_pct"]):
        y = np.arange(len(pairs))[::-1].astype(float)
        for off, setting, color in [(0.14, "seen", C1), (-0.14, "unseen", C2)]:
            d = comps[(comps.metric == metric) & (comps.setting == setting)].set_index("compare").reindex(pairs)
            v, lo, hi = d.improvement.values, d.ci_low.values, d.ci_high.values
            ax.errorbar(v, y + off, xerr=np.vstack([v - lo, hi - v]), fmt="o", color=color, ecolor=color,
                        elinewidth=2, capsize=3, markersize=7, label=f"{setting.capitalize()} {food}", zorder=3)
            for yi, vi, h in zip(y + off, v, hi):
                ax.text(h, yi, f"  {vi:+.1f}", fontsize=8, color=INK, va="center")
        ax.axvline(0, color=MUTED, linewidth=1, linestyle="--", zorder=1)
        ax.set_yticks(y, names)
        ax.set_ylim(-0.6, len(pairs) - 0.4)
        ax.grid(axis="x", color=GRID)
        ax.grid(axis="y", visible=False)
        lo_lim, hi_lim = ax.get_xlim()
        ax.set_xlim(lo_lim, hi_lim + 0.2 * (hi_lim - lo_lim))
        ax.set_title(METRIC_LABEL[metric])
        ax.set_xlabel("error(first) - error(second), percentage points")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", ncol=2, bbox_to_anchor=(0.005, 0.91))
    fig.suptitle("Model vs. model in the same setting  (> 0: second model is more accurate)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(out / "fig6_comparisons.png", dpi=200)
    plt.close(fig)


def fig_curves(runs, category, out):
    rows = []
    for h in Path(runs).glob(f"{category}_*_s*/history.csv"):
        _, model, setting, seed = h.parent.name.rsplit("_", 3)
        df = pd.read_csv(h)
        df["model"], df["setting"], df["seed"] = model, setting, seed
        rows.append(df)
    if not rows:
        print("  skip fig5: no history.csv found")
        return
    hist = pd.concat(rows)
    ms = models_in(hist)
    fig, axes = plt.subplots(1, len(ms), figsize=(3.6 * len(ms), 3.2), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], ms):
        for setting, color in [("seen", C1), ("unseen", C2)]:
            d = hist[(hist.model == m) & (hist.setting == setting)]
            if d.empty:
                continue
            g = d.groupby("epoch").val_loss
            ax.fill_between(g.min().index, g.min(), g.max(), color=color, alpha=0.18, linewidth=0)
            ax.plot(g.mean().index, g.mean(), color=color, linewidth=2, label=setting.capitalize())
        ax.set_title(MODEL_NAME[m], fontsize=10)
        ax.set_xlabel("epoch")
    axes[0][0].set_ylabel("validation loss (L1, standardised)")
    axes[0][0].legend()
    fig.suptitle("Validation loss (line: mean of seeds, band: min-max)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "fig5_training_curves.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--category", default="fruit")
    ap.add_argument("--eval", default=None, help="evaluate.py output folder (default <runs>/eval_<category>)")
    ap.add_argument("--out", default=None, help="default <eval>/figs")
    args = ap.parse_args()

    ev = Path(args.eval or Path(args.runs) / f"eval_{args.category}")
    out = Path(args.out or ev / "figs")
    out.mkdir(parents=True, exist_ok=True)
    style()
    metrics = pd.read_csv(ev / "metrics.csv")
    gaps = pd.read_csv(ev / "gaps.csv")
    try:
        effects = pd.read_csv(ev / "depth_effect.csv")
    except pd.errors.EmptyDataError:          # only model A finished so far
        effects = pd.DataFrame()

    food = args.category
    fig_error(metrics, out, food)
    if not gaps.empty:
        fig_gap(gaps, out, food)
        fig_decomposition(gaps, out)
    fig_depth_effect(effects, out)
    try:
        comps = pd.read_csv(ev / "comparisons.csv")
    except (FileNotFoundError, pd.errors.EmptyDataError):
        comps = pd.DataFrame()
    fig_comparisons(comps, out, food)
    fig_curves(args.runs, args.category, out)
    print(f"Saved figures to {out}:")
    for p in sorted(out.glob("*.png")):
        print("  ", p.name)


if __name__ == "__main__":
    main()
