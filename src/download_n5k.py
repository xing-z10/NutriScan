"""Download Nutrition5k overhead RGB + raw depth straight from the public bucket.

Only rgb.png and depth_raw.png are fetched (depth_color.png is a visualisation
and is skipped). No gsutil or Google login is needed: the files are public over
plain HTTPS. Safe to re-run: finished files are skipped, partial files are
retried, and failures are written to a log.

Run it on a node with internet access (HPC login node or xfer node), e.g.:
    python src/download_n5k.py --out /path/to/n5k_overhead
    python src/download_n5k.py --out /path/to/n5k_overhead --split splits/fruit.json

Layout of the output:
    <out>/<dish_id>/rgb.png
    <out>/<dish_id>/depth_raw.png
"""
import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

BASE = ("https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset/"
        "imagery/realsense_overhead/{dish}/{name}")
FILES = ["rgb.png", "depth_raw.png"]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def wanted_dishes(args):
    """dish_ids to download: every scan used by a split, or all usable scans."""
    if args.split:
        sets = json.loads(Path(args.split).read_text())["sets"]
        keep = ["train_seen", "train_unseen", "val", "test", "half1"]
        return sorted(set().union(*(sets[k] for k in keep)))
    df = pd.read_csv(args.manifest)
    df = df[df.has_depth & (df.mass > 0) & (df.cal > 0)]   # skip scans with zero labels
    bad = Path(args.bad_scans)
    skip = ({l.split("#")[0].strip() for l in bad.read_text().splitlines()} - {""}) if bad.exists() else set()
    return sorted(set(df.dish_id) - skip)                  # broken files in the bucket


def fetch(dish, name, out, retries=4):
    dest = out / dish / name
    if dest.exists() and dest.stat().st_size > 0:
        return "skip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    url = BASE.format(dish=dish, name=name)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            if not data.startswith(PNG_MAGIC):
                raise ValueError("response is not a PNG")
            tmp.write_bytes(data)
            tmp.rename(dest)          # only complete files get the final name
            return "ok"
        except Exception as e:        # network hiccup: back off and retry
            err = e
            time.sleep(2 ** attempt)
    tmp.unlink(missing_ok=True)
    raise RuntimeError(f"{dish}/{name}: {err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output folder on the cluster")
    ap.add_argument("--manifest", default="dish_manifest_draft.csv")
    ap.add_argument("--split", default=None, help="only download scans used by this split json")
    ap.add_argument("--bad-scans", default="splits/bad_scans.txt", help="dish_ids to skip")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="first N dishes only (for testing)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dishes = wanted_dishes(args)[: args.limit]
    jobs = [(d, f) for d in dishes for f in FILES]
    print(f"{len(dishes)} dishes, {len(jobs)} files -> {out}")

    counts, failed = {"ok": 0, "skip": 0}, []
    start = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(fetch, d, f, out) for d, f in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                counts[fut.result()] += 1
            except Exception as e:
                failed.append(str(e))
            if i % 500 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  new {counts['ok']}  skipped {counts['skip']}  "
                      f"failed {len(failed)}  ({time.time() - start:.0f}s)", flush=True)

    log = out / "download_failures.txt"
    if failed:
        log.write_text("\n".join(failed) + "\n")
        print(f"{len(failed)} files failed; see {log}. Re-run the same command to retry them.")
    else:
        log.unlink(missing_ok=True)
        print("All files downloaded.")


if __name__ == "__main__":
    main()
