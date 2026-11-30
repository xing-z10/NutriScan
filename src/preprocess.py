"""Turn downloaded Nutrition5k overhead scans into compact arrays for training.

For each dish:
  RGB    640x480 -> centre crop 480x480 -> resize to SIZE x SIZE (uint8)
  depth  640x480 -> fix units -> mark 0, 65535 and readings outside 10-50 cm invalid
         -> fill invalid pixels from the nearest valid one -> same crop/resize
         stored as uint16 in units of 0.1 mm (10000 = 1 m)

Depth units are NOT consistent in the raw data: most scans use 10000 = 1 m
(plate at ~3,600), but some early scans are 10x smaller (plate at ~360). The
camera sits ~36-41 cm above the table for every scan, so a scan whose median
valid depth is below 1000 is rescaled by 10. How many were fixed is recorded.

Output folder:
  rgb.npy     uint8  [N, SIZE, SIZE, 3]
  depth.npy   uint16 [N, SIZE, SIZE]    (0.1 mm units)
  index.csv   row -> dish_id, labels, depth_unit_fixed, depth_valid_frac
  preview.png a few RGB/depth pairs to eyeball
  info.json   settings and counts

Usage (on a compute node, inside the env):
    python src/preprocess.py --raw <.../nutriscan/raw> --out <.../nutriscan/processed>
    python src/preprocess.py --raw ... --out ... --limit 20     # quick test
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

LABELS = ["cal", "mass", "fat", "carb", "protein"]
UNIT_SWITCH = 1000      # median valid depth below this => scan is in the 10x-smaller unit
CROP = 480              # centre square crop of the 640x480 frame
DEPTH_MIN, DEPTH_MAX = 1000, 5000    # 10 cm .. 50 cm. The camera is ~36-41 cm above the table and
                                     # the table edge is at most ~44 cm, so readings past 50 cm are
                                     # off-table background or edge noise -> treated as invalid


def centre_crop(a):
    h, w = a.shape[:2]
    top, left = (h - CROP) // 2, (w - CROP) // 2
    return a[top:top + CROP, left:left + CROP]


def fill_invalid(depth):
    """Replace 0 (no reading) with the value of the nearest valid pixel."""
    invalid = depth == 0
    if not invalid.any():
        return depth
    if invalid.all():
        raise ValueError("depth image has no valid pixels")
    idx = ndimage.distance_transform_edt(invalid, return_distances=False, return_indices=True)
    return depth[tuple(idx)]


def resize_depth(depth, size):
    """Area-average resize. Done in float so averaging does not overflow."""
    img = Image.fromarray(depth.astype(np.float32), mode="F")
    return np.asarray(img.resize((size, size), Image.BOX))


def process_one(args):
    dish_id, raw, size = args
    folder = Path(raw) / dish_id
    rgb = np.asarray(Image.open(folder / "rgb.png").convert("RGB"))
    depth = np.asarray(Image.open(folder / "depth_raw.png")).astype(np.float32)

    valid = (depth > 0) & (depth < 65535)          # 0 = no reading, 65535 = sensor saturation
    fixed = bool(np.median(depth[valid]) < UNIT_SWITCH)
    if fixed:
        depth = depth * 10
    in_range = valid & (depth >= DEPTH_MIN) & (depth <= DEPTH_MAX)
    outlier_frac = float((valid & ~in_range).mean())
    valid_frac = float(in_range.mean())
    depth = np.where(in_range, depth, 0).astype(np.float32)

    depth = fill_invalid(depth)
    rgb = np.asarray(Image.fromarray(centre_crop(rgb)).resize((size, size), Image.BILINEAR))
    depth = resize_depth(centre_crop(depth), size)
    depth = np.clip(np.round(depth), 0, 65535).astype(np.uint16)
    return dish_id, rgb, depth, fixed, valid_frac, outlier_frac


def save_preview(rgb, depth, ids, path, n=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pick = np.linspace(0, len(ids) - 1, min(n, len(ids))).astype(int)
    fig, axes = plt.subplots(2, len(pick), figsize=(2.2 * len(pick), 4.6), squeeze=False)
    for j, i in enumerate(pick):
        axes[0, j].imshow(rgb[i])
        axes[0, j].set_title(ids[i].replace("dish_", ""), fontsize=7)
        im = axes[1, j].imshow(depth[i] / 10000, cmap="viridis")
        axes[1, j].set_title(f"{depth[i].min() / 100:.0f}-{depth[i].max() / 100:.0f} cm", fontsize=7)
        fig.colorbar(im, ax=axes[1, j], fraction=0.046)
        for ax in axes[:, j]:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="folder from download_n5k.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default="dish_manifest_draft.csv")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="first N dishes only (for testing)")
    args = ap.parse_args()

    df = pd.read_csv(args.manifest)
    df = df[df.has_depth & (df.mass > 0) & (df.cal > 0)].sort_values("dish_id")
    present = {p.name for p in Path(args.raw).iterdir()
               if (p / "rgb.png").exists() and (p / "depth_raw.png").exists()}
    missing = sorted(set(df.dish_id) - present)
    df = df[df.dish_id.isin(present)].head(args.limit)
    print(f"{len(df)} dishes to process, {len(missing)} missing from {args.raw}")

    jobs = [(d, args.raw, args.size) for d in df.dish_id]
    results, failed = {}, []
    with Pool(args.workers) as pool:
        for k, res in enumerate(pool.imap_unordered(_safe, jobs, chunksize=8), 1):
            if isinstance(res, str):
                failed.append(res)
            else:
                results[res[0]] = res
            if k % 500 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)}", flush=True)

    ids = [d for d in df.dish_id if d in results]
    rgb = np.stack([results[d][1] for d in ids])
    depth = np.stack([results[d][2] for d in ids])
    index = df.set_index("dish_id").loc[ids, ["cafe", "plate_group", *LABELS]].reset_index()
    index.insert(0, "row", range(len(ids)))
    index["depth_unit_fixed"] = [results[d][3] for d in ids]
    index["depth_valid_frac"] = [round(results[d][4], 4) for d in ids]
    index["depth_outlier_frac"] = [round(results[d][5], 5) for d in ids]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "rgb.npy", rgb)
    np.save(out / "depth.npy", depth)
    index.to_csv(out / "index.csv", index=False)
    save_preview(rgb, depth, ids, out / "preview.png")

    info = {
        "size": args.size, "crop": CROP, "n": len(ids), "missing": len(missing),
        "failed": failed, "depth_units": "uint16, 10000 = 1 m",
        "depth_unit_fixed": int(index.depth_unit_fixed.sum()),
        "scans_with_outlier_pixels": int((index.depth_outlier_frac > 0).sum()),
        "outlier_pixel_frac_max": float(index.depth_outlier_frac.max()),
        "depth_cm_range": [float(depth.min()) / 100, float(depth.max()) / 100],
        "depth_cm_median": float(np.median(depth)) / 100,
    }
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    print(f"Saved to {out}  (rgb {rgb.nbytes / 1e6:.0f} MB, depth {depth.nbytes / 1e6:.0f} MB)")


def _safe(job):
    try:
        return process_one(job)
    except Exception as e:      # keep going; report bad files at the end
        return f"{job[0]}: {e}"


if __name__ == "__main__":
    main()
