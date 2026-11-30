"""Download the sampled overhead photos and lay them out for a visual check.

Each row of the output image is one sample:
  S01..  same_plate -> every photo in the row should be the SAME plate
  B01..  boundary   -> the two photos should be DIFFERENT plates

Runs locally or in Colab (no gsutil needed; uses the public HTTP endpoint).

Usage:
    python src/plate_check_sheet.py
"""
import argparse
import io
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

URL = ("https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset/"
       "imagery/realsense_overhead/{}/rgb.png")


def fetch(dish_id, cache):
    path = cache / f"{dish_id}.jpg"
    if not path.exists():
        with urllib.request.urlopen(URL.format(dish_id), timeout=30) as r:
            img = Image.open(io.BytesIO(r.read())).convert("RGB")
        img.thumbnail((256, 256))
        img.save(path, quality=85)
    return Image.open(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="splits/plate_check_sample.csv")
    ap.add_argument("--cache", default="data/plate_check")
    ap.add_argument("--out", default="data/plate_check_sheet.png")
    args = ap.parse_args()

    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(args.sample)
    samples = list(dict.fromkeys(s["sample"]))
    ncol = int(s.groupby("sample").size().max())

    fig, axes = plt.subplots(len(samples), ncol, figsize=(1.8 * ncol, 1.9 * len(samples)))
    for i, name in enumerate(samples):
        rows = s[s["sample"] == name].sort_values("step")
        for j in range(ncol):
            ax = axes[i, j]
            ax.axis("off")
            if j < len(rows):
                r = rows.iloc[j]
                ax.imshow(fetch(r.dish_id, cache))
                gap = "" if pd.isna(r.sec_after_prev) else f" +{int(r.sec_after_prev)}s"
                ax.set_title(f"{name}.{r.step}  {int(r.mass)}g{gap}", fontsize=7)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
