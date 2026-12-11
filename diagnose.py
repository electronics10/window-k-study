"""diagnose.py -- why do the networks get the scatter LEVEL wrong? (analysis inputs)

    pixi run python diagnose.py            # 10 test runs, k1..k9 best.pt

For each test run and each k, from the same prompts as evaluate_k.py (same target):
  * the tail mask: merged bins whose line of response misses the object
    (attenuation line integral < 1e-3, as in SSS's tail fit)
  * per-plane totals of prediction / true scatter / trues, split into TAIL and OBJECT bins
  * 8x8x8 aggregated blocks of prediction, true scatter, trues, tail fraction
    (for the 'does the prediction follow scatter or trues?' regression)
  * a noise-leak check on the d = 0 planes: high-pass (x - gaussian_blur(x, 2 bins))
    of prediction vs high-pass of the input prompts / of the true scatter / of the trues

Writes results/diag/<run>.npz (small) and results/diag/noise.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import array_api_compat.cupy as xp
from scipy.ndimage import gaussian_filter

import mcgpu_pet_wrapper as mpw
import mcgpu_sss as sss
from mcgpu_sss import to_host
from mcgpu_recon import MCGPUProjector
from scatter_ml.predict import load_model, predict_scatter_from_prompts
from scatter_ml.representation import build_geometry
from evaluate_k import plane_order, agg
import sss_materials  # noqa: F401

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache_merged"
OUT = HERE / "results" / "diag"
KS = [1, 3, 5, 7, 9]


def hp(x):
    """High-pass in (angle, radial) per plane: what is left after a 2-bin Gaussian blur."""
    return x - gaussian_filter(x, sigma=(0, 2, 2))


def corr(a, b):
    a = a.ravel() - a.mean(); b = b.ravel() - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split = json.loads((HERE / "runs/split.json").read_text())
    test = [Path(p) for p in split["test"]]
    cfg0 = mpw.load_config(test[0] / "config.json")
    _, r1, r2 = mpw.read_sinogram_ring_pairs(test[0], cfg0)
    A = MCGPUProjector(cfg0, r1, r2, xp=xp, plane_chunk=256)
    geom = build_geometry(cfg0)
    order = plane_order(geom)
    seg0 = np.asarray(geom.segments[0])[10:65]          # d = 0 planes away from the ends
    models = {f"k{k}": load_model(HERE / "runs" / f"k{k}" / "best.pt") for k in KS}
    noise = {}
    for run in test:
        cfg = mpw.load_config(run / "config.json")
        vg = mpw.read_vox(run, cfg)
        mats = sss.load_run_materials(run, cfg, verbose=False)
        mu_line = to_host(A(xp.asarray(sss.mu_map_per_mm(vg, mats, sss.E0_EV))))
        tail = geom.merge(mu_line.astype(np.float32)) < 1e-3
        del mu_line
        t_m = np.load(CACHE / run.name / "trues_merged.npy").astype(np.float32)
        s_m = np.load(CACHE / run.name / "scatter_merged.npy").astype(np.float32)
        p_m = t_m + s_m
        p_o = geom.unmerge(p_m)
        save = {"tail_frac_agg": agg(tail[order].astype(np.float32), 8, 8, 8) / 512.0,
                "S_agg": agg(s_m[order], 8, 8, 8), "T_agg": agg(t_m[order], 8, 8, 8)}
        for name, arr in (("S", s_m), ("T", t_m)):
            save[f"{name}_tail_plane"] = (arr * tail).sum(axis=(1, 2), dtype=np.float64)[order]
            save[f"{name}_obj_plane"] = (arr * ~tail).sum(axis=(1, 2), dtype=np.float64)[order]
        hp_p, hp_s, hp_t = hp(p_m[seg0]), hp(s_m[seg0]), hp(t_m[seg0])
        noise[run.name] = {}
        for m, (model, device, meta) in models.items():
            pred = geom.merge(predict_scatter_from_prompts(p_o, cfg, model,
                                                           window_k=meta["window_k"], device=device))
            pred[:, :, -1] = 0.0                                  # drop the padding-bug column
            save[f"{m}_agg"] = agg(pred[order], 8, 8, 8)
            save[f"{m}_tail_plane"] = (pred * tail).sum(axis=(1, 2), dtype=np.float64)[order]
            save[f"{m}_obj_plane"] = (pred * ~tail).sum(axis=(1, 2), dtype=np.float64)[order]
            hq = hp(pred[seg0])
            # slope of the prediction's fine texture on the input's fine texture
            gain = float((hq * hp_p).sum() / (hp_p * hp_p).sum())
            noise[run.name][m] = {"corr_hp_prompts": corr(hq, hp_p), "corr_hp_scatter": corr(hq, hp_s),
                                  "corr_hp_trues": corr(hq, hp_t), "gain_hp_prompts": gain,
                                  "hp_power_ratio": float((hq ** 2).sum() / (hp_s ** 2).sum())}
            print(run.name, m, json.dumps({k: round(v, 3) for k, v in noise[run.name][m].items()}), flush=True)
        np.savez_compressed(OUT / f"{run.name}.npz", d_sorted=geom.d[order], **save)
        (OUT / "noise.json").write_text(json.dumps(noise, indent=2))
        xp.get_default_memory_pool().free_all_blocks()
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
