"""Pick example test dishes and show photo, depth and every model's prediction.

    python src/case_study.py --runs <.../nutriscan/runs> --data <.../nutriscan/processed>

Uses the UNSEEN-setting predictions (seed-averaged) on the held-out test set of the chosen category.
Picks, by calorie error:
  depth_helped   A is much worse than the best depth model
  depth_hurt     the best depth model is worse than A
  all_wrong      every model is far off (likely a food-type problem)
  all_right      every model is close
If no depth model has finished yet, it falls back to A's best and worst dishes.

Writes <out>/case_study.png and <out>/case_study.csv (default <runs>/eval_<category>/figs).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plots import INK, MUTED, MODEL_NAME, MODEL_ORDER, SURFACE, style

LABELS = ["cal", "mass", "fat", "carb", "protein"]


def seed_avg(runs, category, model, setting):
    files = sorted(Path(runs).glob(f"{category}_{model}_{setting}_s*/pred_test.csv"))
    if not files:
        return None
    dfs = [pd.read_csv(f).set_index("dish_id") for f in files]
    avg = dfs[0].copy()
    for k in LABELS:
        avg[f"{k}_pred"] = np.mean([d[f"{k}_pred"] for d in dfs], axis=0)
    return avg


def pick(table, models, n):
    err = {m: (table[f"cal_pred_{m}"] - table.cal_true).abs() for m in models}
    depth = [m for m in models if m != "A"]
    picks = []
    if depth and "A" in models:
        best_depth = pd.concat([err[m] for m in depth], axis=1).min(axis=1)
        diff = err["A"] - best_depth
        picks += [("depth_helped", i) for i in diff.nlargest(n).index]
        picks += [("depth_hurt", i) for i in diff.nsmallest(n).index]
    worst = pd.concat(err.values(), axis=1)
    picks += [("all_wrong", i) for i in worst.min(axis=1).nlargest(n).index]
    picks += [("all_right", i) for i in worst.max(axis=1).nsmallest(n).index]
    seen, out = set(), []
    for tag, i in picks:                      # a dish appears once, under its first tag
        if i not in seen:
            seen.add(i)
            out.append((tag, i))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data", required=True, help="preprocess.py output (rgb.npy, depth.npy, index.csv)")
    ap.add_argument("--category", default="fruit")
    ap.add_argument("--n", type=int, default=2, help="dishes per group")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    preds = {m: seed_avg(args.runs, args.category, m, "unseen") for m in MODEL_ORDER}
    models = [m for m in MODEL_ORDER if preds[m] is not None]
    if not models:
        raise SystemExit("no unseen-setting predictions found")
    base = preds[models[0]]
    table = base[[f"{k}_true" for k in LABELS]].copy()
    for m in models:
        for k in LABELS:
            table[f"{k}_pred_{m}"] = preds[m].loc[table.index, f"{k}_pred"]
    cases = pick(table, models, args.n)

    index = pd.read_csv(Path(args.data) / "index.csv").set_index("dish_id")
    rgb = np.load(Path(args.data) / "rgb.npy", mmap_mode="r")
    depth = np.load(Path(args.data) / "depth.npy", mmap_mode="r")

    style()
    fig, axes = plt.subplots(len(cases), 3, figsize=(10, 2.7 * len(cases)),
                             gridspec_kw={"width_ratios": [1, 1, 1.5]}, squeeze=False)
    rows = []
    for r, (tag, dish) in enumerate(cases):
        i = int(index.loc[dish, "row"])
        t = table.loc[dish]
        axes[r, 0].imshow(rgb[i])
        axes[r, 0].set_title(f"{tag.replace('_', ' ')}  ·  {dish.replace('dish_', '')}", fontsize=9, loc="left")
        im = axes[r, 1].imshow(depth[i] / 100.0, cmap="viridis_r")       # cm; bright = closer / higher
        fig.colorbar(im, ax=axes[r, 1], fraction=0.046, pad=0.02).set_label("cm from camera", fontsize=8)
        for ax in axes[r, :2]:
            ax.axis("off")

        ax = axes[r, 2]
        ax.axis("off")
        lines = [f"{'':22s}{'kcal':>8s}{'mass g':>9s}{'kcal/g':>8s}",
                 f"{'true':22s}{t.cal_true:8.0f}{t.mass_true:9.0f}{t.cal_true / t.mass_true:8.2f}"]
        rec = {"group": tag, "dish_id": dish, "cal_true": t.cal_true, "mass_true": t.mass_true}
        for m in models:
            c, g = t[f"cal_pred_{m}"], t[f"mass_pred_{m}"]
            lines.append(f"{MODEL_NAME[m]:22s}{c:8.0f}{g:9.0f}{c / max(g, 1):8.2f}")
            rec[f"cal_pred_{m}"], rec[f"mass_pred_{m}"] = c, g
        ax.text(0, 0.95, "\n".join(lines), family="monospace", fontsize=8.5, va="top", color=INK,
                transform=ax.transAxes)
        ax.text(0, 0.02, "unseen setting, mean of seeds", fontsize=7.5, color=MUTED, transform=ax.transAxes)
        rows.append(rec)

    out = Path(args.out or Path(args.runs) / f"eval_{args.category}" / "figs")
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / "case_study.png", dpi=170, facecolor=SURFACE)
    pd.DataFrame(rows).to_csv(out / "case_study.csv", index=False)
    print(f"{len(cases)} dishes ({', '.join(models)}) -> {out / 'case_study.png'}")


if __name__ == "__main__":
    main()
