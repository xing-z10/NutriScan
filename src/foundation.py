"""Experiment 3 analysis: does broader pretraining help on unseen food?

Models (all RGB only, all tested on the same Half 2):
    A        fine-tuned ImageNet ResNet-50     main runs          <runs>/<category>_A_<setting>_s*
    Afrozen  frozen ImageNet ResNet-50 + head  foundation runs    <fm-runs>/<category>_Afrozen_<setting>_s*
    Dino     frozen DINOv2 ViT-B/14 + head     foundation runs    <fm-runs>/<category>_Dino_<setting>_s*
Key comparison: Dino vs Afrozen (same training recipe, only the pretrained features differ).
Predictions are averaged over seeds; 95% CIs use the same plate bootstrap as evaluate.py.

    python src/foundation.py --runs results/runs --fm-runs results/runs_foundation --category fruit
Writes <fm-runs>/eval_<category>/foundation.csv and figs/fig9_foundation.png.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate import LABELS, bootstrap_weights, ci, merged_plates, metrics, per_dish_errors
from plots import C1, C2, METRIC_LABEL, SURFACE, err_bars, style

MODELS = ["A", "Afrozen", "Dino"]
TICK = {"A": "A\nResNet-50, fine-tuned", "Afrozen": "ResNet-50\nfrozen", "Dino": "DINOv2\nfrozen"}
SETTINGS = ["seen", "unseen"]
SHOW = ["cal_pct", "mass_pct", "kcalpg_log"]
PAIRS = [("Afrozen", "Dino"), ("A", "Dino")]


def seed_preds(folder, prefix):
    return [pd.read_csv(f).set_index("dish_id") for f in sorted(Path(folder).glob(f"{prefix}_s*/pred_test.csv"))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="main runs (model A)")
    ap.add_argument("--fm-runs", required=True, help="runs of slurm/run_foundation.sh")
    ap.add_argument("--category", default="fruit")
    ap.add_argument("--manifest", default="dish_manifest_draft.csv")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    found = {}
    for s in SETTINGS:
        found[("A", s)] = seed_preds(args.runs, f"{args.category}_A_{s}")
        for m in ("Afrozen", "Dino"):
            found[(m, s)] = seed_preds(args.fm_runs, f"{args.category}_{m}_{s}")
    found = {k: v for k, v in found.items() if v}
    print("Runs found (seeds):", {f"{m} {s}": len(v) for (m, s), v in sorted(found.items())})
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
    for (m, s) in sorted(point):
        for n in SHOW:
            lo, hi = ci(boot[(m, s)][n])
            rows.append(dict(kind="error", model=m, setting=s, metric=n, value=point[(m, s)][n],
                             ci_low=lo, ci_high=hi))
    for m in MODELS:
        if all((m, s) in point for s in SETTINGS):
            for n in SHOW:
                g = boot[(m, "unseen")][n] - boot[(m, "seen")][n]
                lo, hi = ci(g)
                rows.append(dict(kind="gap", model=m, setting="unseen - seen", metric=n,
                                 value=point[(m, "unseen")][n] - point[(m, "seen")][n], ci_low=lo, ci_high=hi))
    for first, second in PAIRS:                       # gap(first) - gap(second): > 0, second has the smaller gap
        if all((m, st) in point for m in (first, second) for st in SETTINGS):
            for n in SHOW:
                gb = lambda m: boot[(m, "unseen")][n] - boot[(m, "seen")][n]
                gp = lambda m: point[(m, "unseen")][n] - point[(m, "seen")][n]
                lo, hi = ci(gb(first) - gb(second))
                rows.append(dict(kind="gap_diff", model=f"{first} - {second}", setting="gap", metric=n,
                                 value=gp(first) - gp(second), ci_low=lo, ci_high=hi))
    for first, second in PAIRS:
        for s in SETTINGS:
            if (first, s) in point and (second, s) in point:
                for n in SHOW:
                    d = boot[(first, s)][n] - boot[(second, s)][n]
                    lo, hi = ci(d)
                    rows.append(dict(kind="comparison", model=f"{first} - {second}", setting=s, metric=n,
                                     value=point[(first, s)][n] - point[(second, s)][n], ci_low=lo, ci_high=hi))
    table = pd.DataFrame(rows)
    table["excludes_zero"] = ~((table.ci_low <= 0) & (table.ci_high >= 0))

    out = Path(args.fm_runs) / f"eval_{args.category}"
    (out / "figs").mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "foundation.csv", index=False)

    titles = {"error": "Error", "gap": "Gap = unseen - seen",
              "gap_diff": "Gap difference = gap(first) - gap(second) (positive: second has the smaller gap)",
              "comparison": "Comparison = error(first) - error(second) (positive: second is better)"}
    for kind, title in titles.items():
        t = table[table.kind == kind]
        if len(t):
            print(f"\n== {title} ==")
            for r in t.itertuples():
                print(f"  {r.model:15s} {r.setting:13s} {r.metric:11s} {r.value:7.2f} "
                      f"[{r.ci_low:6.2f}, {r.ci_high:6.2f}]{' *' if r.excludes_zero else ''}")
    print("\n* = 95% CI excludes 0")
    fig_foundation(table, out / "figs" / "fig9_foundation.png", args.category)
    print(f"Saved foundation.csv and figs/fig9_foundation.png to {out}")


def fig_foundation(t, path, food):
    style()
    err = t[t.kind == "error"]
    ms = [m for m in MODELS if m in set(err.model)]
    x = np.arange(len(ms))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, n in zip(axes, SHOW):
        for off, s, color in [(-0.19, "seen", C1), (0.19, "unseen", C2)]:
            d = err[(err.metric == n) & (err.setting == s)].set_index("model").reindex(ms)
            err_bars(ax, x + off, d.value.values, d.ci_low.values, d.ci_high.values, color, 0.36,
                     label=f"{s.capitalize()} {food}")
            for xi, v in zip(x + off, d.value.values):
                if np.isfinite(v):
                    ax.text(xi, v / 2, f"{v:.2f}" if n == "kcalpg_log" else f"{v:.1f}", ha="center",
                            va="center", fontsize=7.5, color="white")
        ax.set_xticks(x, [TICK[m] for m in ms], fontsize=8.5)
        ax.set_title(METRIC_LABEL[n])
        ax.margins(y=0.12)
    h, l = axes[0].get_legend_handles_labels()
    fig.suptitle(f"Does broader pretraining help on unseen {food}? (RGB only)", x=0.01, y=0.99,
                 ha="left", fontsize=12)
    fig.legend(h, l, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 0.99))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    main()
