"""Experiment 2 (few-shot): splits with only part of Half 1 in the seen training set.

Starts from splits/<category>.json, where
    train_seen = (train_unseen - seen_removed) + half1      (same size as train_unseen)
For each fraction f, a random subset of Half 1 plates with about f of its scans is added
instead, and the same number of scans (whole plates from seen_removed) is removed from the
other dishes, so the training set keeps the size of train_unseen. Val and test are unchanged,
so f = 0 is the unseen setting and f = 1 is the seen setting of the main experiment.

    python src/make_fewshot_splits.py --category fruit --fractions 0.1 0.25 0.5
Writes splits/<category>_f10.json, ..._f25.json, ... (train with --setting seen).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from make_splits import merge_repeat_scans


def plate_of(manifest):
    df = pd.read_csv(manifest)
    df = df[df.has_depth & (df.mass > 0)]
    df, _ = merge_repeat_scans(df)
    return df.set_index("dish_id").plate_group


def take_plates(dishes, plate, target, rng):
    """Whole plates in random order, skipping any that would overshoot, until `target` scans."""
    groups = pd.Series(sorted(dishes)).groupby(plate.loc[sorted(dishes)].to_numpy()).apply(list)
    order = rng.permutation(len(groups))
    picked = []
    for i in order:
        g = groups.iloc[i]
        if len(picked) + len(g) <= target:
            picked += g
        if len(picked) == target:
            break
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="fruit")
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.25, 0.5])
    ap.add_argument("--manifest", default="dish_manifest_draft.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src = Path("splits") / f"{args.category}.json"
    base = json.loads(src.read_text())
    s = base["sets"]
    plate = plate_of(args.manifest)
    others = sorted(set(s["train_unseen"]) - set(s["seen_removed"]))     # always in training

    for f in args.fractions:
        rng = np.random.default_rng(args.seed)
        add = take_plates(s["half1"], plate, round(f * len(s["half1"])), rng)
        drop = take_plates(s["seen_removed"], plate, len(add), rng)
        assert len(drop) == len(add), f"could not match {len(add)} scans with whole plates"
        removed = sorted(set(s["seen_removed"]) - set(drop))       # still in training from seen_removed
        train = sorted(set(others) | set(removed) | set(add))
        assert len(train) == len(s["train_unseen"])
        assert not set(train) & (set(s["val"]) | set(s["test"]))
        assert not set(plate.loc[train]) & set(plate.loc[s["test"]])

        out = json.loads(json.dumps(base))
        out["sets"]["train_seen"] = train
        out["sets"]["half1_used"] = sorted(add)
        out["meta"]["fewshot"] = {
            "fraction": f, "seed": args.seed, "from": str(src),
            "half1_used": {"scans": len(add), "plates": int(plate.loc[add].nunique())},
            "note": "train_seen = other dishes + this part of Half 1; same size as train_unseen",
        }
        path = Path("splits") / f"{args.category}_f{round(100 * f)}.json"
        path.write_text(json.dumps(out, indent=1))
        print(f"{path}: train {len(train)} scans, Half 1 used {len(add)} scans "
              f"({plate.loc[add].nunique()} plates)")


if __name__ == "__main__":
    main()
