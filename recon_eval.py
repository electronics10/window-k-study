"""recon_eval.py -- image-domain evaluation of every k on the 10 test runs.

    pixi run python recon_eval.py                     # all test runs, all arms
    pixi run python recon_eval.py --runs 1 --n_iter 3 --models k5   # timing test

For each test run, reconstruct the PROMPTS (trues + scatter) with attenuation
correction, 23 MLEM iterations, seven times, changing only the additive scatter
term (mlem's `contamination`):

    none      no scatter correction
    k1..k9    scatter predicted by that network (predict_scatter_from_prompts on the
              same prompts; verified bit-identical to predict_scatter)
    oracle    the MCGPU scatter sinogram itself (the best possible correction)

Each image is compared with the ORACLE image, inside the object (every non-air
voxel of the run's voxel_space.vox.gz), WITHOUT scale matching -- scale matching
would hide the smooth global bias that a scatter error causes:

    bias    = (mean_obj(x) - mean_obj(x_oracle)) / mean_obj(x_oracle)
    rel_rms = ||x - x_oracle||_obj / ||x_oracle||_obj

All 70 runs share one scanner/sinogram config, so the projector is built once.
Reconstruction settings follow the prototype's compare.py (mu/rho table,
sens_floor_frac=0.07, 23 iterations).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import array_api_compat.cupy as xp

import mcgpu_pet_wrapper as mpw
from mcgpu_recon import MCGPUProjector, mlem, attenuation_factors, attenuation_map_from_vox
from scatter_ml.predict import load_model, predict_scatter_from_prompts
from scatter_ml.representation import build_geometry

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
MU_RHO = {1: 0.087, 2: 0.096, 3: 0.094, 4: 0.093}   # air, water, adipose, spongiosa (compare.py)
FLOOR = 0.07
AIR = 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_iter", type=int, default=23)
    ap.add_argument("--runs", type=int, default=0, help="only the first N test runs")
    ap.add_argument("--models", nargs="*", default=["k1", "k3", "k5", "k7", "k9"])
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--out", default="recon_metrics.json")
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    split = json.loads((HERE / "runs/split.json").read_text())
    test = [Path(p) for p in split["test"]]
    if a.runs:
        test = test[:a.runs]
    models = {m: load_model(HERE / "runs" / m / f"{a.ckpt}.pt") for m in a.models}

    out = {"n_iter": a.n_iter, "sens_floor_frac": FLOOR, "mu_rho": MU_RHO,
           "ckpt": a.ckpt, "reference": "oracle", "per_run": {}}
    slices = {}
    cfg0 = mpw.load_config(test[0] / "config.json")
    _, r1, r2 = mpw.read_sinogram_ring_pairs(test[0], cfg0)
    A = MCGPUProjector(cfg0, r1, r2, xp=xp, plane_chunk=256)
    geom = build_geometry(cfg0)
    for run in test:
        t0 = time.time()
        cfg = mpw.load_config(run / "config.json")
        assert cfg["scanner"] == cfg0["scanner"] and cfg["sinogram"] == cfg0["sinogram"]
        vg = mpw.read_vox(run, cfg)
        obj = np.asarray(vg.material_id) != AIR                   # (z, y, x)
        y, q1, q2 = mpw.read_sinogram_ring_pairs(run, cfg)
        s, _, _ = mpw.read_sinogram_ring_pairs(run, cfg, scatter=True)
        assert np.array_equal(q1, r1) and np.array_equal(q2, r2)
        prompts = (y + s).astype(np.float32)
        y_tot = xp.asarray(prompts)
        y_s = xp.asarray(s.astype(np.float32))
        del y, s
        af = attenuation_factors(A, xp.asarray(attenuation_map_from_vox(vg, MU_RHO)))

        arms = {"none": None, "oracle": y_s}
        for m, (model, device, meta) in models.items():
            arms[m] = xp.asarray(predict_scatter_from_prompts(
                prompts, cfg, model, window_k=meta["window_k"], device=device))
        sss_f = HERE / "cache_merged" / run.name / "sss_merged.npy"
        if sss_f.exists():                            # side check (only some runs have SSS)
            arms["sss"] = xp.asarray(geom.unmerge(np.load(sss_f)))
        imgs = {}
        for name, contam in arms.items():
            x = mlem(A, y_tot, n_iter=a.n_iter, mult=af, contamination=contam,
                     sens_floor_frac=FLOOR)
            imgs[name] = xp.asnumpy(x)
            del x
        ref = imgs["oracle"][obj]
        ent = {"scatter_fraction": float(y_s.sum() / y_tot.sum()),
               "object_voxels": int(obj.sum())}
        for name, img in imgs.items():
            v = img[obj]
            ent[name] = {"bias": float((v.mean() - ref.mean()) / ref.mean()),
                         "rel_rms": float(np.linalg.norm(v - ref) / np.linalg.norm(ref))}
        out["per_run"][run.name] = ent
        # slice through the object's activity centre, for figures
        act = np.asarray(vg.activity) if hasattr(vg, "activity") else imgs["oracle"]
        zc = int(np.argmax(act.sum(axis=(1, 2))))
        slices[run.name] = {"z": zc, "mask": obj[zc].astype(np.uint8),
                            **{n: im[zc] for n, im in imgs.items()},
                            **{f"{n}_cor": im[:, :, im.shape[2] // 2] for n, im in imgs.items()}}
        print(f"{run.name} SF={ent['scatter_fraction']:.3f} " + " ".join(
            f"{n}:bias={ent[n]['bias']*100:+.2f}%/rms={ent[n]['rel_rms']*100:.2f}%"
            for n in imgs if n != "oracle") + f"  ({time.time()-t0:.0f}s)", flush=True)
        del af, y_tot, y_s, arms, prompts
        xp.get_default_memory_pool().free_all_blocks()

    names = sorted({n for e in out["per_run"].values() for n, v in e.items() if isinstance(v, dict)})
    out["summary"] = {}
    for n in names:
        for key in ("bias", "rel_rms"):
            v = np.array([out["per_run"][r][n][key] for r in out["per_run"] if n in out["per_run"][r]])
            out["summary"][f"{n}.{key}"] = {"mean": float(v.mean()),
                                            "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                                            "min": float(v.min()), "max": float(v.max()),
                                            "n_runs": int(len(v))}
    (RES / a.out).write_text(json.dumps(out, indent=2))
    np.savez_compressed(RES / a.out.replace(".json", "_slices.npz"),
                        **{f"{r}__{k}": v for r, d in slices.items() for k, v in d.items()})
    print("wrote", RES / a.out, flush=True)


if __name__ == "__main__":
    main()
