"""Experiment 1 (oracle substitution): what if one part of the calorie prediction were perfect?

Calories = mass x calories per gram, so every calorie prediction can be split into a
portion part (predicted mass) and a food-type part (predicted kcal/g = cal_pred / mass_pred).
Using the existing test predictions (no retraining), we replace one part with the truth:

  model         cal_pred                                  as predicted
  true_portion  mass_true * (cal_pred / mass_pred)        portion perfect, food-type error left
  true_type     mass_pred * (cal_true / mass_true)        food type perfect, portion error left

For every model, setting and variant we report the calorie % error (MAE / mean true kcal), and
  gap = unseen - seen
  gap_removed = gap(model) - gap(variant)   how much of the gap disappears when that part is fixed
95% CIs come from the same paired plate bootstrap as evaluate.py.

    python src/oracle.py --runs results/runs --category fruit
Writes <runs>/eval_<category>/oracle.csv and figs/fig7_oracle.png.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate import EPS, LABELS, MODELS, SETTINGS, bootstrap_weights, ci, load_runs, merged_plates
from plots import C1, C2, INK, MODEL_TICK, NEUTRAL, SURFACE, err_bars, style

VARIANTS = ["model", "true_portion", "true_type"]
VARIANT_NAME = {"model": "As predicted", "true_portion": "Portion made perfect",
                "true_type": "Food type made perfect"}
VARIANT_COLOR = {"model": NEUTRAL, "true_portion": C1, "true_type": C2}


def variant_cal(df):
    """Calorie prediction per dish for each variant."""
    mp = df.mass_pred.clip(lower=EPS)
    cp = df.cal_pred.clip(lower=EPS)
    return {
        "model": df.cal_pred,
        "true_portion": df.mass_true * (cp / mp),
        "true_type": mp * (df.cal_true / df.mass_true),
    }


def cal_pct(abs_err, cal_true, W):
    """Point value and bootstrap samples of 100 * MAE / mean true kcal."""
    point = 100 * abs_err.mean() / cal_true.mean()
    boot = 100 * (W @ abs_err) / (W @ cal_true)
    return point, boot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--category", default="fruit")
    ap.add_argument("--manifest", default="dish_manifest_draft.csv")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default: <runs>/eval_<category>")
    args = ap.parse_args()

    runs = load_runs(args.runs, args.category)
    if not runs:
        raise SystemExit(f"no finished runs under {args.runs}")
    dishes = sorted(set.intersection(*(set(df.index) for v in runs.values() for df in v.values())))
    ref = next(iter(next(iter(runs.values())).values())).loc[dishes]
    cal_true = ref.cal_true.to_numpy()
    plates = merged_plates(args.manifest).loc[dishes].to_numpy()
    W = bootstrap_weights(plates, args.n_boot, args.seed)       # same resamples as evaluate.py
    print(f"Test set: {len(dishes)} scans, {len(np.unique(plates))} plates\n")

    point, boot = {}, {}
    for (m, s), seeds in runs.items():
        preds = [seeds[k].loc[dishes] for k in sorted(seeds)]
        avg = preds[0].copy()
        for k in LABELS:
            avg[f"{k}_pred"] = np.mean([p[f"{k}_pred"] for p in preds], axis=0)
        for v, cal in variant_cal(avg).items():
            point[(m, s, v)], boot[(m, s, v)] = cal_pct((cal - avg.cal_true).abs().to_numpy(), cal_true, W)

    rows = []
    models = [m for m in MODELS if all((m, s) in runs for s in SETTINGS)]
    for m in models:
        gap_model = boot[(m, "unseen", "model")] - boot[(m, "seen", "model")]
        gp_model = point[(m, "unseen", "model")] - point[(m, "seen", "model")]
        for v in VARIANTS:
            r = dict(model=m, variant=v)
            for s in SETTINGS:
                lo, hi = ci(boot[(m, s, v)])
                r.update({f"{s}": point[(m, s, v)], f"{s}_ci_low": lo, f"{s}_ci_high": hi})
            g = boot[(m, "unseen", v)] - boot[(m, "seen", v)]
            r["gap"] = point[(m, "unseen", v)] - point[(m, "seen", v)]
            r["gap_ci_low"], r["gap_ci_high"] = ci(g)
            r["gap_removed"] = gp_model - r["gap"]
            r["gap_removed_ci_low"], r["gap_removed_ci_high"] = ci(gap_model - g)
            r["gap_removed_share"] = r["gap_removed"] / gp_model if gp_model else np.nan
            rows.append(r)
    table = pd.DataFrame(rows)

    out = Path(args.out or Path(args.runs) / f"eval_{args.category}")
    (out / "figs").mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "oracle.csv", index=False)

    print("== Calorie % error: seen | unseen | gap = unseen - seen (95% CI) ==")
    for r in table.itertuples():
        print(f"  {r.model:6s} {r.variant:13s} {r.seen:6.1f} | {r.unseen:6.1f} | "
              f"gap {r.gap:6.1f} [{r.gap_ci_low:5.1f}, {r.gap_ci_high:5.1f}]"
              + ("" if r.variant == "model" else
                 f"   removed {r.gap_removed:5.1f} ({100 * r.gap_removed_share:3.0f}%)"))
    fig_oracle(table, out / "figs" / "fig7_oracle.png", args.category)
    print(f"\nSaved oracle.csv and figs/fig7_oracle.png to {out}")


def fig_oracle(t, path, food):
    style()
    ms = [m for m in MODELS if m in set(t.model)]
    x = np.arange(len(ms))
    w = 0.26
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    panels = [("unseen", f"Calorie error on unseen {food} (%)"), ("gap", "Gap = unseen - seen (pts)")]
    for ax, (col, title) in zip(axes, panels):
        for i, v in enumerate(VARIANTS):
            d = t[t.variant == v].set_index("model").reindex(ms)
            err_bars(ax, x + (i - 1) * w, d[col].values, d[f"{col}_ci_low"].values,
                     d[f"{col}_ci_high"].values, VARIANT_COLOR[v], w, label=VARIANT_NAME[v])
            for xi, val in zip(x + (i - 1) * w, d[col].values):
                ax.text(xi, val / 2, f"{val:.1f}", ha="center", va="center", fontsize=7.5, color="white")
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_xticks(x, [MODEL_TICK[m] for m in ms], fontsize=9)
        ax.set_title(title)
        ax.margins(y=0.15)
    h, l = axes[0].get_legend_handles_labels()
    fig.suptitle(f"Oracle test: which error explains the gap? (held-out {food})", x=0.01, y=0.99,
                 ha="left", fontsize=12)
    fig.legend(h, l, loc="upper left", ncol=3, bbox_to_anchor=(0.005, 0.945), fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    main()
