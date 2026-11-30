"""Compare seen vs. unseen for every model and estimate how much depth helps.

Reads <runs>/<category>_<model>_<setting>_s<seed>/pred_test.csv. All runs are
tested on the same dishes (Half 2), so everything below is paired by dish.

For each model and setting the predictions of the available seeds are averaged
per dish, then these metrics are computed on the test set:
  <label>_mae    mean absolute error in original units (kcal, g)
  <label>_pct    MAE / mean true value, in %
  mass_log       mean |log(pred mass) - log(true mass)|           -> portion error
  kcalpg_log     mean |log(pred kcal/g) - log(true kcal/g)|       -> food-type error
  kcalpg_mae     mean |pred kcal/g - true kcal/g|
Because log(kcal) = log(mass) + log(kcal/g), calorie error splits exactly into
the portion part (mass_log) and the food-type part (kcalpg_log). This is RQ2.

  gap[model]    = metric(unseen) - metric(seen)        how much worse on unseen food
  depth_effect  = gap[A] - gap[B or Bplus]             > 0: depth shrinks the gap (RQ1)
  comparison    = metric(first) - metric(second), same setting
                                                      > 0: second model is more accurate

95% confidence intervals come from a paired bootstrap over plates: each
resample draws test plates with replacement and keeps all scans of a drawn
plate, and the same resample is used for every model and setting.

Usage:
    python src/evaluate.py --runs <.../nutriscan/runs>
    python src/evaluate.py --runs ... --metric cal_pct --out results/fruit
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from make_splits import merge_repeat_scans

LABELS = ["cal", "mass", "fat", "carb", "protein"]
MODELS = ["A", "B", "Bplus"]
SETTINGS = ["seen", "unseen"]
EPS = 1.0          # floor (kcal or g) before taking logs / ratios of predictions


def load_runs(runs, category):
    """{(model, setting): {seed: DataFrame}} for every finished run."""
    found = {}
    for d in sorted(Path(runs).glob(f"{category}_*_s*")):
        f = d / "pred_test.csv"
        if not f.exists():
            continue
        _, model, setting, seed = d.name.rsplit("_", 3)
        found.setdefault((model, setting), {})[int(seed[1:])] = pd.read_csv(f).set_index("dish_id")
    return found


def per_dish_errors(df):
    """Per-dish error columns; their means are the metrics."""
    out = pd.DataFrame(index=df.index)
    for k in LABELS:
        out[f"{k}_abs"] = (df[f"{k}_pred"] - df[f"{k}_true"]).abs()
    mp = df.mass_pred.clip(lower=EPS)
    cp = df.cal_pred.clip(lower=EPS)
    kpg_pred, kpg_true = cp / mp, df.cal_true / df.mass_true
    out["mass_log"] = (np.log(mp) - np.log(df.mass_true)).abs()
    out["kcalpg_log"] = (np.log(kpg_pred) - np.log(kpg_true)).abs()
    out["kcalpg_abs"] = (kpg_pred - kpg_true).abs()
    out["n_clipped"] = ((df.mass_pred < EPS) | (df.cal_pred < EPS)).astype(int)
    return out


def metrics(err, truth, w=None):
    """Metric dict from per-dish errors; `w` are bootstrap weights per dish (None = 1)."""
    w = np.ones(len(err)) if w is None else w
    s = w.sum()
    m = {}
    for k in LABELS:
        mae = (w * err[f"{k}_abs"].to_numpy()).sum() / s
        mean_true = (w * truth[k].to_numpy()).sum() / s
        m[f"{k}_mae"] = mae
        m[f"{k}_pct"] = 100 * mae / mean_true
    for k in ("mass_log", "kcalpg_log"):
        m[k] = (w * err[k].to_numpy()).sum() / s
    m["kcalpg_mae"] = (w * err["kcalpg_abs"].to_numpy()).sum() / s
    return m


def merged_plates(manifest):
    """dish_id -> plate group after merging repeat scans (same grouping as make_splits.py)."""
    df = pd.read_csv(manifest)
    df = df[df.has_depth & (df.mass > 0)]
    df, _ = merge_repeat_scans(df)
    return df.set_index("dish_id").plate_group


def bootstrap_weights(plates, n_boot, seed):
    """[n_boot, n_dish] weights: how often each dish's plate was drawn."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(plates, return_inverse=True)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    counts = np.zeros((n_boot, len(uniq)))
    np.add.at(counts, (np.repeat(np.arange(n_boot), len(uniq)), draws.ravel()), 1)
    return counts[:, inv]


def ci(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--category", default="fruit")
    ap.add_argument("--manifest", default="dish_manifest_draft.csv")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="folder for csv/json (default: <runs>/eval_<category>)")
    args = ap.parse_args()

    runs = load_runs(args.runs, args.category)
    if not runs:
        raise SystemExit(f"no finished runs under {args.runs}")
    print("Finished runs (seeds):")
    for (m, s), seeds in sorted(runs.items()):
        print(f"  {m:6s} {s:7s} {sorted(seeds)}")

    # Common test dishes across every run, in one fixed order.
    dishes = sorted(set.intersection(*(set(df.index) for v in runs.values() for df in v.values())))
    ref = next(iter(next(iter(runs.values())).values())).loc[dishes]
    truth = pd.DataFrame({k: ref[f"{k}_true"] for k in LABELS})
    plates = merged_plates(args.manifest).loc[dishes].to_numpy()     # resample whole plates
    W = bootstrap_weights(plates, args.n_boot, args.seed)
    print(f"Test set: {len(dishes)} scans, {len(np.unique(plates))} plates, {args.n_boot} bootstrap resamples\n")

    point, boot, seed_sd = {}, {}, {}
    for key, seeds in runs.items():
        preds = [seeds[s].loc[dishes] for s in sorted(seeds)]
        avg = preds[0].copy()
        for k in LABELS:                                          # seed-averaged prediction per dish
            avg[f"{k}_pred"] = np.mean([p[f"{k}_pred"] for p in preds], axis=0)
        err = per_dish_errors(avg)
        if err.n_clipped.sum():
            print(f"  note: {key} has {err.n_clipped.sum()} dishes with mass or cal prediction < {EPS}")
        point[key] = metrics(err, truth)
        boot[key] = pd.DataFrame([metrics(err, truth, w) for w in W])
        per_seed = pd.DataFrame([metrics(per_dish_errors(p), truth) for p in preds])
        seed_sd[key] = per_seed.std(ddof=1) if len(preds) > 1 else per_seed.iloc[0] * np.nan

    names = list(point[next(iter(point))].keys())
    rows = []
    for (m, s) in sorted(point):
        for n in names:
            lo, hi = ci(boot[(m, s)][n])
            rows.append(dict(model=m, setting=s, metric=n, value=point[(m, s)][n],
                             ci_low=lo, ci_high=hi, seed_sd=seed_sd[(m, s)][n],
                             n_seeds=len(runs[(m, s)])))
    table = pd.DataFrame(rows)

    gap_rows, gaps_boot = [], {}
    for m in MODELS:
        if (m, "seen") in point and (m, "unseen") in point:
            gaps_boot[m] = boot[(m, "unseen")] - boot[(m, "seen")]
            for n in names:
                lo, hi = ci(gaps_boot[m][n])
                gap_rows.append(dict(model=m, metric=n,
                                     gap=point[(m, "unseen")][n] - point[(m, "seen")][n],
                                     ci_low=lo, ci_high=hi, excludes_zero=not (lo <= 0 <= hi)))
    gaps = pd.DataFrame(gap_rows)

    eff_rows = []
    for m in ("B", "Bplus"):
        if "A" in gaps_boot and m in gaps_boot:
            diff = gaps_boot["A"] - gaps_boot[m]
            for n in names:
                g = gaps.set_index(["model", "metric"]).gap
                lo, hi = ci(diff[n])
                eff_rows.append(dict(compare=f"A - {m}", metric=n, depth_effect=g[("A", n)] - g[(m, n)],
                                     ci_low=lo, ci_high=hi, excludes_zero=not (lo <= 0 <= hi)))
    effects = pd.DataFrame(eff_rows)

    # Direct comparison inside one setting: is the second model more accurate than the first?
    cmp_rows = []
    for first, second in [("A", "B"), ("A", "Bplus"), ("B", "Bplus")]:
        for s in SETTINGS:
            if (first, s) in point and (second, s) in point:
                diff = boot[(first, s)] - boot[(second, s)]
                for n in names:
                    lo, hi = ci(diff[n])
                    cmp_rows.append(dict(compare=f"{first} - {second}", setting=s, metric=n,
                                         improvement=point[(first, s)][n] - point[(second, s)][n],
                                         ci_low=lo, ci_high=hi, excludes_zero=not (lo <= 0 <= hi)))
    comparisons = pd.DataFrame(cmp_rows)

    out = Path(args.out or Path(args.runs) / f"eval_{args.category}")
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "metrics.csv", index=False)
    gaps.to_csv(out / "gaps.csv", index=False)
    effects.to_csv(out / "depth_effect.csv", index=False)
    comparisons.to_csv(out / "comparisons.csv", index=False)

    pd.set_option("display.width", 140)
    show = ["cal_mae", "cal_pct", "mass_mae", "mass_pct", "mass_log", "kcalpg_log"]
    fmt = lambda r: f"{r.value:8.2f}  [{r.ci_low:7.2f}, {r.ci_high:7.2f}]  sd {r.seed_sd:5.2f}"
    print("== Error on the test set (seed-averaged, 95% CI over plates, sd across seeds) ==")
    for n in show:
        print(f"\n{n}")
        for r in table[table.metric == n].itertuples():
            print(f"  {r.model:6s} {r.setting:7s} {fmt(r)}")
    if len(gaps):
        print("\n== Gap = unseen - seen (positive: worse on unseen food) ==")
        for r in gaps[gaps.metric.isin(show)].itertuples():
            star = " *" if r.excludes_zero else ""
            print(f"  {r.model:6s} {r.metric:11s} {r.gap:8.2f}  [{r.ci_low:7.2f}, {r.ci_high:7.2f}]{star}")
        if "A" in gaps_boot:
            a = gaps[(gaps.model == "A") & (gaps.metric == "cal_pct")].iloc[0]
            verdict = "PASS" if a.excludes_zero and a.gap > 0 else "NOT CLEAR"
            print(f"\nCheck (A is worse on unseen {args.category}, calorie % error): {verdict}")
    if len(effects):
        print("\n== Depth effect = gap(A) - gap(depth model) (positive: depth shrinks the gap) ==")
        for r in effects[effects.metric.isin(show)].itertuples():
            star = " *" if r.excludes_zero else ""
            print(f"  {r.compare:9s} {r.metric:11s} {r.depth_effect:8.2f}  [{r.ci_low:7.2f}, {r.ci_high:7.2f}]{star}")
    if len(comparisons):
        print("\n== Direct comparison in the same setting = error(first) - error(second)"
              " (positive: second model is more accurate) ==")
        for r in comparisons[comparisons.metric.isin(show)].sort_values(["compare", "setting"]).itertuples():
            star = " *" if r.excludes_zero else ""
            print(f"  {r.compare:11s} {r.setting:7s} {r.metric:11s} {r.improvement:8.2f}"
                  f"  [{r.ci_low:7.2f}, {r.ci_high:7.2f}]{star}")
        c = comparisons[(comparisons.setting == "unseen") & (comparisons.metric == "cal_pct")
                        & comparisons["compare"].isin(["A - B", "A - Bplus"])]
        if len(c):
            best = c.loc[c.improvement.idxmax()]
            trig = best.excludes_zero and best.improvement >= 2
            print(f"\nPhase 2 trigger (a depth model beats A on unseen {args.category} by >= 2 pts calorie %"
                  f" with CI excluding 0): {'YES' if trig else 'NO'}"
                  f"  (best: {best['compare']}, {best.improvement:+.2f} [{best.ci_low:.2f}, {best.ci_high:.2f}])")
    print("\n* = 95% CI excludes 0")
    (out / "info.json").write_text(json.dumps(
        {"runs": {f"{m}_{s}": sorted(v) for (m, s), v in runs.items()},
         "n_test_scans": len(dishes), "n_test_plates": int(len(np.unique(plates))),
         "n_boot": args.n_boot}, indent=1))
    print(f"Saved metrics.csv, gaps.csv, depth_effect.csv, comparisons.csv to {out}")


if __name__ == "__main__":
    main()
