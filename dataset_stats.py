"""dataset_stats.py -- per-run summary of all 70 runs (train/val/test) for the diagnosis.

Scatter fraction and counts from the merged cache; object size from voxel_space.
Writes results/dataset_stats.json.
"""
import json
from pathlib import Path
import numpy as np
import mcgpu_pet_wrapper as mpw

HERE = Path(__file__).resolve().parent
split = json.loads((HERE / "runs/split.json").read_text())
out = {}
for part in ("train", "val", "test"):
    for p in split[part]:
        run = Path(p)
        c = HERE / "cache_merged" / run.name
        t = np.load(c / "trues_merged.npy", mmap_mode="r")
        s = np.load(c / "scatter_merged.npy", mmap_mode="r")
        T = float(t.sum(dtype=np.float64)); S = float(s.sum(dtype=np.float64))
        cfg = mpw.load_config(run / "config.json")
        vg = mpw.read_vox(run, cfg)
        mid = np.asarray(vg.material_id); dens = np.asarray(vg.density); act = np.asarray(vg.activity)
        obj = mid != 1
        z_occ = obj.any(axis=(1, 2))
        out[run.name] = {"split": part, "trues": T, "scatter": S, "sf": S / (S + T),
                         "object_volume_mL": float(obj.sum() * vg.voxel_volume_mL),
                         "object_mass_g": float((dens * obj).sum() * vg.voxel_volume_mL),
                         "axial_extent_mm": float(z_occ.sum() * vg.grid_size_mm[2]),
                         "total_activity_MBq": float(act.sum()) / 1e6 if act.dtype.kind == "f" else float(vg.total_activity_Bq) / 1e6}
        print(run.name, part, f"sf={S/(S+T):.3f} counts={(S+T)/1e6:.0f}M mass={out[run.name]['object_mass_g']:.0f}g", flush=True)
(HERE / "results/dataset_stats.json").write_text(json.dumps(out, indent=2))
print("wrote results/dataset_stats.json")
