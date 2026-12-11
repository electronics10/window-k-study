"""sweep_k.py -- train the 2.5D U-Net once per window size k, all else identical.

    pixi run python sweep_k.py --k 1 3 5 7 9 --epochs 15
    pixi run python sweep_k.py --k 1 9 --dry_batches 1 --out runs_dry   # smoke test

Policy (agreed with the user; trial1 settings with the scale-floor fix):
  loss mse, split False, base 32, lr 1e-3, batch 16, seed 0,
  the trial1 70-run split (50 train / 10 val / 10 test), frozen in runs/split.json.

Differences from engine.fit, all deliberate:
  * reads merged sinograms from cache_merged/ (build_cache.py) instead of
    re-decompressing .raw.gz every epoch -- identical values, ~50x faster I/O;
  * seeds torch before building the model (engine.fit does not), so every k
    starts from a reproducible initialisation;
  * writes runs/k{K}/history.json after every epoch (train/val loss, seconds);
  * --dry_batches N limits each epoch to N batches (smoke test only).
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import mcgpu_pet_wrapper as mpw
from scatter_ml.dataset import SinogramWindowDataset, RunBatchSampler
from scatter_ml.engine import run_epoch
from scatter_ml.losses import LOSSES
from scatter_ml.model import UNet2p5D

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache_merged"

HP = {
    "batch_size": 16,
    "lr": 1e-3,
    "base": 32,
    "loss": "mse",
    "split": False,
    "split_p": 0.5,
    "cache_capacity": 8,
    "num_workers": 4,
    "seed": 0,
}


class CachedRunCache:
    """Drop-in for dataset.MergedRunCache that reads build_cache.py output."""

    def __init__(self, capacity=8):
        self.capacity = capacity
        self._store = OrderedDict()

    def get(self, run_dir, cfg):
        key = Path(run_dir).name
        if key in self._store:
            self._store.move_to_end(key)
            return self._store[key]
        d = CACHE / key
        t_m = np.load(d / "trues_merged.npy").astype(np.float32)
        s_m = np.load(d / "scatter_merged.npy").astype(np.float32)
        self._store[key] = (t_m, s_m)
        while len(self._store) > self.capacity:
            self._store.popitem(last=False)
        return t_m, s_m


def load_split():
    sp = json.loads((HERE / "runs/split.json").read_text())
    return {k: [Path(p) for p in v] for k, v in sp.items()}


def make_loader(run_dirs, cfg, hp, k):
    ds = SinogramWindowDataset(run_dirs, cfg, window_k=k, split=hp["split"],
                               split_p=hp["split_p"],
                               cache_capacity=hp["cache_capacity"], seed=hp["seed"])
    ds.cache = CachedRunCache(hp["cache_capacity"])
    sampler = RunBatchSampler(ds.run_of, hp["batch_size"], seed=hp["seed"],
                              drop_last=False)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=hp["num_workers"],
                        pin_memory=True, persistent_workers=False)
    return sampler, loader


def limited(loader, n):
    return loader if not n else itertools.islice(iter(loader), n)


def train_k(k, epochs, out_root, hp, dry_batches=0):
    out = out_root / (f"k{k}" if hp["seed"] == 0 else f"k{k}_seed{hp['seed']}")
    out.mkdir(parents=True, exist_ok=True)
    hist_path = out / "history.json"
    if hist_path.exists():
        h = json.loads(hist_path.read_text())
        if h.get("done"):
            print(f"[k={k}] already done, skipping", flush=True)
            return

    split = load_split()
    cfg = mpw.load_config(split["train"][0] / "config.json")
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(hp["seed"])
    np.random.seed(hp["seed"])

    tr_sampler, tr_loader = make_loader(split["train"], cfg, hp, k)
    _, va_loader = make_loader(split["val"], cfg, hp, k)
    model = UNet2p5D(window_k=k, base=hp["base"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    loss_fn = LOSSES[hp["loss"]]
    meta = {"window_k": k, "base": hp["base"]}
    n_params = sum(p.numel() for p in model.parameters())

    hist = {"k": k, "hp": hp, "epochs_planned": epochs, "n_params": n_params,
            "dry_batches": dry_batches, "split": "runs/split.json",
            "n_train_runs": len(split["train"]), "n_val_runs": len(split["val"]),
            "epochs": [], "done": False}
    best = float("inf")
    print(f"[k={k}] params={n_params} train_batches={len(tr_sampler)}", flush=True)
    for e in range(epochs):
        t0 = time.time()
        tr_sampler.set_epoch(e)
        tr = run_epoch(model, limited(tr_loader, dry_batches), loss_fn, device, opt)
        t1 = time.time()
        va = run_epoch(model, limited(va_loader, dry_batches), loss_fn, device, opt=None)
        t2 = time.time()
        ck = {"model": model.state_dict(), "args": meta, "epoch": e, "val": va}
        torch.save(ck, out / "last.pt")
        torch.save(ck, out / f"ep{e+1:02d}.pt")             # allows truncating later
        is_best = va < best
        if is_best:
            best = va
            torch.save(ck, out / "best.pt")
        hist["epochs"].append({"epoch": e + 1, "train": tr, "val": va,
                               "train_sec": t1 - t0, "val_sec": t2 - t1,
                               "best_so_far": is_best})
        hist["best_epoch"] = max((r for r in hist["epochs"] if r["best_so_far"]),
                                 key=lambda r: r["epoch"])["epoch"]
        hist["best_val"] = best
        hist_path.write_text(json.dumps(hist, indent=2))
        print(f"[k={k}] epoch {e+1:2d}/{epochs} train={tr:.5g} val={va:.5g} "
              f"({t1-t0:.0f}s + {t2-t1:.0f}s){' *best' if is_best else ''}", flush=True)
    hist["done"] = True
    hist_path.write_text(json.dumps(hist, indent=2))
    print(f"[k={k}] done. best val={best:.5g} at epoch {hist['best_epoch']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[1, 3, 5, 7, 9])
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry_batches", type=int, default=0)
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    hp = dict(HP, seed=a.seed)
    for k in a.k:
        assert k % 2 == 1
        train_k(k, a.epochs, HERE / a.out, hp, a.dry_batches)


if __name__ == "__main__":
    main()
