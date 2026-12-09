"""Experiment 2 analysis: how much held-out food in training is needed to close the gap?

Points on the curve (all tested on the same Half 2, all training sets the same size):
    0%    main runs, unseen setting      <runs>/<category>_<model>_unseen_s*
    f%    few-shot runs                  <fewshot-runs>/<category>_f<f>_<model>_seen_s*
    100%  main runs, seen setting        <runs>/<category>_<model>_seen_s*
Predictions are averaged over seeds; 95% CIs use the same plate bootstrap as evaluate.py.
gap_closed = (error at 0% - error at f%) / (error at 0% - error at 100%).

    python src/fewshot.py --runs results/runs --fewshot-runs results/runs_fewshot --category fruit
Writes <fewshot-runs>/eval_<category>/fewshot.csv and figs/fig8_fewshot.png.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate import LABELS, bootstrap_weights, ci, merged_plates, metrics, per_dish_errors
from plots import C1, C2, METRIC_LABEL, MODEL_NAME, SURFACE, style

MODELS = ["A", "Bplus"]
SHOW = ["cal_pct", "mass_pct", "kcalpg_log"]


def seed_preds(folder, prefix):
    files = sorted(Path(folder).glob(f"{prefix}_s*/pred_test.csv"))
    return [pd.read_csv(f).set_index("dish_id") for f in files]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="main runs (unseen = 0%%, seen = 100%%)")
    ap.add_argument("--fewshot-runs", required=True)
    ap.add_argument("--category", default="fruit")
    ap.add_argument("--fractions", type=int, nargs="+", default=[10, 25, 50])
    ap.add_argument("--manifest", default="dish_manifest_draft.csv")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    found = {}
    for m in MODELS:
        found[(m, 0)] = seed_preds(args.runs, f"{args.category}_{m}_unseen")
        found[(m, 100)] = seed_preds(args.runs, f"{args.category}_{m}_seen")
        for f in args.fractions:
            found[(m, f)] = seed_preds(args.fewshot_runs, f"{args.category}_f{f}_{m}_seen")
    found = {k: v for k, v in found.items() if v}
    print("Runs found (seeds):", {f"{m}@{f}%": len(v) for (m, f), v in sorted(found.items())})
    if not found:
        raise SystemExit("no runs found")

    dishes = sorted(set.intersection(*(set(p.index) for v in found.values() for p in v)))
    ref = next(iter(found.values()))[0].loc[dishes]
    truth = pd.DataFrame({k: ref[f"{k}_true"] for k in LABELS})
    W = bootstrap_weights(merged_plates(args.manifest).loc[dishes].to_numpy(), args.n_boot, args.seed)

    point, boot = {}, {}
    for key, preds in found.items():
        preds = [p.loc[dishes] for p in preds]
        avg = preds[0].copy()
        for k in LABELS:
            avg[f"{k}_pred"] = np.mean([p[f"{k}_pred"] for p in preds], axis=0)
        err = per_dish_errors(avg)
        point[key] = metrics(err, truth)
        boot[key] = pd.DataFrame([metrics(err, truth, w) for w in W])

    rows = []
    for (m, f) in sorted(point):
        for n in SHOW:
            lo, hi = ci(boot[(m, f)][n])
            r = dict(model=m, fraction=f, metric=n, value=point[(m, f)][n], ci_low=lo, ci_high=hi,
                     n_seeds=len(found[(m, f)]), gap_closed=np.nan)
            if (m, 0) in point and (m, 100) in point:
                full = point[(m, 0)][n] - point[(m, 100)][n]
                r["gap_closed"] = (point[(m, 0)][n] - point[(m, f)][n]) / full if full else np.nan
            rows.append(r)
    table = pd.DataFrame(rows)

    out = Path(args.fewshot_runs) / f"eval_{args.category}"
    (out / "figs").mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "fewshot.csv", index=False)

    # Paired comparisons: each fraction vs 0% (same model), and photo-only A with f% vs B+ with 0%
    # (a few photos of the new food vs adding depth). Positive = the second is more accurate.
    cmp_rows = []
    pairs = [((m, 0), (m, f)) for m in MODELS for f in sorted({f for _, f in point}) if f > 0]
    pairs += [(("Bplus", 0), ("A", f)) for f in sorted({f for _, f in point}) if 0 < f < 100]
    for a, b in pairs:
        if a in point and b in point:
            for n in SHOW:
                lo, hi = ci(boot[a][n] - boot[b][n])
                cmp_rows.append(dict(first=f"{a[0]}@{a[1]}%", second=f"{b[0]}@{b[1]}%", metric=n,
                                     improvement=point[a][n] - point[b][n], ci_low=lo, ci_high=hi,
                                     excludes_zero=not (lo <= 0 <= hi)))
    comps = pd.DataFrame(cmp_rows)
    comps.to_csv(out / "fewshot_comparisons.csv", index=False)

    for n in SHOW:
        print(f"\n{n}  (value [95% CI], share of the 0%->100% gap closed)")
        for r in table[table.metric == n].itertuples():
            print(f"  {r.model:6s} {r.fraction:4d}%  {r.value:7.2f} [{r.ci_low:6.2f}, {r.ci_high:6.2f}]"
                  f"  closed {100 * r.gap_closed:5.0f}%")
    if len(comps):
        print("\n== Improvement = error(first) - error(second) (positive: second is more accurate) ==")
        for r in comps[comps.metric == "cal_pct"].itertuples():
            print(f"  {r.first:10s} -> {r.second:10s} cal_pct {r.improvement:6.2f} "
                  f"[{r.ci_low:5.2f}, {r.ci_high:5.2f}]{' *' if r.excludes_zero else ''}")
        print("* = 95% CI excludes 0")
    fig_fewshot(table, out / "figs" / "fig8_fewshot.png", args.category)
    print(f"\nSaved fewshot.csv, fewshot_comparisons.csv and figs/fig8_fewshot.png to {out}")


def fig_fewshot(t, path, food):
    style()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, n in zip(axes, SHOW):
        for m, color, dx in [("A", C1, -0.8), ("Bplus", C2, 0.8)]:
            d = t[(t.model == m) & (t.metric == n)].sort_values("fraction")
            if d.empty:
                continue
            x = d.fraction + dx                                  # small offset so whiskers do not overlap
            ax.plot(x, d.value, "-o", color=color, label=MODEL_NAME[m], markersize=5, zorder=3)
            ax.errorbar(x, d.value, yerr=[d.value - d.ci_low, d.ci_high - d.value], fmt="none",
                        ecolor=color, elinewidth=1.1, capsize=3, zorder=2)
        ax.set_xticks([0, 10, 25, 50, 100])
        ax.set_xlabel(f"Share of Half 1 {food} dishes in training (%)")
        ax.set_title(METRIC_LABEL[n])
        ax.margins(y=0.12)
    h, l = axes[0].get_legend_handles_labels()
    fig.suptitle(f"How much {food} in training closes the gap? (same training size, same test set)",
                 x=0.01, y=0.99, ha="left", fontsize=12)
    fig.legend(h, l, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 0.99))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    main()
