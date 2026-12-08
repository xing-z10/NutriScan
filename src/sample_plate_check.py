"""Pick plate groups for a manual check of the incremental-scan grouping.

Two kinds of samples:
  - same_plate: multi-scan groups -> all scans should show the SAME plate,
    with food added step by step.
  - boundary: two consecutive scans (same cafe, < 600 s apart) that the
    heuristic put in DIFFERENT groups -> they should be DIFFERENT plates.

Writes splits/plate_check_sample.csv, one row per scan to look at.

Usage:
    python src/sample_plate_check.py --n-same 12 --n-boundary 6
"""
import argparse

import numpy as np
import pandas as pd

from make_splits import merge_repeat_scans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="dish_manifest_draft.csv")
    ap.add_argument("--n-same", type=int, default=12)
    ap.add_argument("--n-boundary", type=int, default=6)
    ap.add_argument("--gap", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="splits/plate_check_sample.csv")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    df = pd.read_csv(args.manifest)
    df = df[df.has_depth & (df.mass > 0)]
    df, _ = merge_repeat_scans(df)          # same grouping that make_splits.py uses
    df = df.sort_values(["cafe", "ts"])
    rows = []

    # Same-plate samples: groups with 2+ scans.
    sizes = df.groupby("plate_group").size()
    multi = sizes[sizes >= 2].index
    for i, g in enumerate(rng.choice(multi, args.n_same, replace=False)):
        sub = df[df.plate_group == g].sort_values("ts")
        for step, r in enumerate(sub.itertuples()):
            rows.append(dict(check="same_plate", sample=f"S{i + 1:02d}", step=step + 1,
                             dish_id=r.dish_id, plate_group=r.plate_group, cafe=r.cafe,
                             sec_after_prev=None if step == 0 else int(r.ts - prev_ts),
                             mass=r.mass, cal=round(r.cal, 1), n_ingr=r.n_ingr))
            prev_ts = r.ts

    # Boundary samples: consecutive scans close in time but split into two groups.
    df["next_id"] = df.groupby("cafe").dish_id.shift(-1)
    df["next_ts"] = df.groupby("cafe").ts.shift(-1)
    df["next_group"] = df.groupby("cafe").plate_group.shift(-1)
    cand = df[(df.next_ts - df.ts < args.gap) & (df.next_group != df.plate_group)]
    by_id = df.set_index("dish_id")
    for i, idx in enumerate(rng.choice(cand.index, args.n_boundary, replace=False)):
        a = df.loc[idx]
        for step, did in enumerate([a.dish_id, a.next_id]):
            r = by_id.loc[did]
            rows.append(dict(check="boundary", sample=f"B{i + 1:02d}", step=step + 1,
                             dish_id=did, plate_group=r.plate_group, cafe=r.cafe,
                             sec_after_prev=None if step == 0 else int(a.next_ts - a.ts),
                             mass=r.mass, cal=round(r.cal, 1), n_ingr=r.n_ingr))

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(f"{len(cand)} close-in-time boundaries in total; sampled {args.n_boundary}.")
    print(out.to_string(index=False))
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
