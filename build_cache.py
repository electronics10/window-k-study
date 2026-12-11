"""build_cache.py -- merge each run of the frozen 70-run split ONCE and save it.

Saves cache_merged/<run>/{trues,scatter}_merged.npy as uint16 (exact integer
counts; asserted to fit). Training and evaluation then read these instead of
re-decompressing the .raw.gz sinograms every epoch. Values are identical to
geom.merge(read_sinogram_ring_pairs(...)) -- this is a speed cache only.
Also writes runs/split.json (the trial1 split with absolute paths).
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import mcgpu_pet_wrapper as mpw
from scatter_ml.representation import build_geometry

ROOT = Path.home() / "Documents/MCGPU_data/runs"
HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache_merged"


def frozen_split():
    src = json.loads((HERE / "checkpoints_pilot/trial1/split.json").read_text())
    return {k: [str(ROOT / Path(p).name) for p in v] for k, v in src.items()}


def one(run_dir):
    run_dir = Path(run_dir)
    out = CACHE / run_dir.name
    if (out / "scatter_merged.npy").exists() and (out / "trues_merged.npy").exists():
        return run_dir.name, "cached"
    cfg = mpw.load_config(run_dir / "config.json")
    g = build_geometry(cfg)
    out.mkdir(parents=True, exist_ok=True)
    for name, sc in (("trues", False), ("scatter", True)):
        a, _, _ = mpw.read_sinogram_ring_pairs(run_dir, cfg, scatter=sc)
        m = g.merge(a)
        assert m.min() >= 0 and m.max() < 65535 and np.all(m == np.round(m))
        tmp = out / f"{name}_merged.tmp.npy"
        np.save(tmp, m.astype(np.uint16))
        tmp.rename(out / f"{name}_merged.npy")
    return run_dir.name, "built"


if __name__ == "__main__":
    split = frozen_split()
    (HERE / "runs").mkdir(exist_ok=True)
    (HERE / "runs/split.json").write_text(json.dumps(split, indent=2))
    runs = split["train"] + split["val"] + split["test"]
    assert len(set(runs)) == 70
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as pool:
        for i, (name, st) in enumerate(pool.imap_unordered(one, runs), 1):
            print(f"{i:2d}/70 {name} {st}", flush=True)
