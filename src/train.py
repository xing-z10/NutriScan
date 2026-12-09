"""Train one model in one setting with one seed, then predict the test set.

    python src/train.py --model A --setting unseen --seed 0 \
        --data <.../nutriscan/processed> --out <.../nutriscan/runs>

Run name: <category>_<model>_<setting>_s<seed>. In <out>/<run>/:
  last.pt          checkpoint after every epoch (used to resume)
  best.pt          weights from the epoch with the lowest validation loss
  history.csv      train loss, val loss and val MAE per epoch
  pred_test.csv    test predictions vs. truth in original units (from best.pt)
  pred_val.csv     same for validation
  result.json      settings, best epoch, test/val MAE per label
Re-running the same command resumes from last.pt; a finished run is skipped.
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dataset import LABELS, GpuSet, Stats, load_processed, load_split, rows_for
from models import build_model, head_only_state, uses_depth


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["A", "B", "Bplus", "Afrozen", "Dino"])
    ap.add_argument("--setting", required=True, choices=["seen", "unseen"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="splits/fruit.json")
    ap.add_argument("--data", required=True, help="folder written by preprocess.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--crop", type=int, default=224)
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    ap.add_argument("--no-pretrained", action="store_true", help="random init (smoke tests only)")
    ap.add_argument("--max-batches", type=int, default=None, help="cap batches per epoch (smoke tests)")
    return ap.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, data, args, amp):
    model.eval()
    out = []
    for x, _, _ in data.batches(args.batch_size, train=False, crop=args.crop):
        with torch.autocast(data.device.type, enabled=amp):
            out.append(model(x).float())
    p = torch.cat(out).cpu().numpy()
    return p * data.stats.label_std + data.stats.label_mean           # back to original units


def load_weights(model, state):
    """Load a checkpoint; frozen-backbone models store only their head."""
    missing, unexpected = model.load_state_dict(state, strict=False)
    prefix = getattr(model, "frozen_prefix", "")
    bad = [k for k in missing if not (prefix and k.startswith(prefix))] + list(unexpected)
    if bad:
        raise RuntimeError(f"checkpoint does not match the model: {bad[:5]}")


def mae(pred, data):
    return np.abs(pred - data.y_raw).mean(0)


def save_predictions(path, pred, data):
    df = pd.DataFrame({"dish_id": data.dish_ids, "plate_group": data.plate_group})
    for j, k in enumerate(LABELS):
        df[f"{k}_true"] = data.y_raw[:, j]
        df[f"{k}_pred"] = pred[:, j]
    df.to_csv(path, index=False)


def main():
    args = parse_args()
    category = Path(args.split).stem
    run = f"{category}_{args.model}_{args.setting}_s{args.seed}"
    out = Path(args.out) / run
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        print(f"{run} already finished; skipping.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    set_seed(args.seed)
    print(f"{run} on {device}" + (f" ({torch.cuda.get_device_name()})" if device.type == "cuda" else ""))

    index, rgb, depth = load_processed(args.data)
    train_ids, val_ids, test_ids = load_split(args.split, args.setting)
    tr, va, te = (rows_for(index, ids) for ids in (train_ids, val_ids, test_ids))
    stats = Stats.from_train(index, depth, tr)
    use_d = uses_depth(args.model)
    train = GpuSet(index, rgb, depth, tr, stats, use_d, device)
    val = GpuSet(index, rgb, depth, va, stats, use_d, device)
    test = GpuSet(index, rgb, depth, te, stats, use_d, device)
    print(f"train {len(train)}  val {len(val)}  test {len(test)}  depth={use_d}")

    model = build_model(args.model, n_out=len(LABELS), pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    loss_fn = torch.nn.L1Loss()
    gen = torch.Generator().manual_seed(args.seed)

    start, best = 0, float("inf")
    if (out / "last.pt").exists():                                   # resume after a cut-off job
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)  # RNG states must stay on CPU
        load_weights(model, ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        gen.set_state(ck["gen"]); torch.set_rng_state(ck["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed at epoch {start}")

    hist_path = out / "history.csv"
    if start == 0:
        with open(hist_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", *[f"val_mae_{k}" for k in LABELS], "lr", "sec"])

    for epoch in range(start, args.epochs):
        t0 = time.time()
        model.train()
        total, n = 0.0, 0
        for b, (x, y, _) in enumerate(train.batches(args.batch_size, train=True, crop=args.crop, generator=gen)):
            if args.max_batches and b >= args.max_batches:
                break
            with torch.autocast(device.type, enabled=amp):
                loss = loss_fn(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(y); n += len(y)
        sched.step()

        pv = predict(model, val, args, amp)
        val_loss = float(np.abs((pv - val.y_raw) / stats.label_std).mean())  # same scale as the train loss
        val_mae = mae(pv, val)
        if val_loss < best:
            best = val_loss
            torch.save({"model": head_only_state(model), "epoch": epoch, "val_loss": val_loss}, out / "best.pt.tmp")
            (out / "best.pt.tmp").replace(out / "best.pt")             # atomic: never leave a half-written file
        torch.save({"model": head_only_state(model), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "gen": gen.get_state(), "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                    "epoch": epoch, "best": best}, out / "last.pt.tmp")
        (out / "last.pt.tmp").replace(out / "last.pt")
        sec = time.time() - t0
        with open(hist_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, round(total / max(n, 1), 5), round(val_loss, 5),
                                    *np.round(val_mae, 3), f"{sched.get_last_lr()[0]:.2e}", round(sec, 1)])
        print(f"epoch {epoch:2d}  train {total / max(n, 1):.4f}  val {val_loss:.4f}  "
              f"val MAE cal {val_mae[0]:.1f} mass {val_mae[1]:.1f}  ({sec:.0f}s)", flush=True)

    ck = torch.load(out / "best.pt", map_location=device, weights_only=False)
    load_weights(model, ck["model"])
    pt, pv = predict(model, test, args, amp), predict(model, val, args, amp)
    save_predictions(out / "pred_test.csv", pt, test)
    save_predictions(out / "pred_val.csv", pv, val)
    result = {
        "run": run, "args": vars(args), "best_epoch": ck["epoch"], "best_val_loss": ck["val_loss"],
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "test_mae": dict(zip(LABELS, mae(pt, test).round(3).tolist())),
        "val_mae": dict(zip(LABELS, mae(pv, val).round(3).tolist())),
        "stats": stats.to_dict(),
    }
    (out / "result.json").write_text(json.dumps(result, indent=1))
    (out / "last.pt").unlink(missing_ok=True)                        # free space; best.pt is kept
    print(json.dumps(result["test_mae"]))


if __name__ == "__main__":
    main()
