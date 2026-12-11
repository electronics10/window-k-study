"""level_fix.py -- does fixing the overall scatter LEVEL help? (post-hoc, no retraining)

    pixi run python level_fix.py                     # all test runs, all k
    pixi run python level_fix.py --runs 1 --n_iter 2 --models k5   # quick test

The report finds that every network predicts roughly the same scatter fraction for
every scan (level error), while SSS gets the level right by fitting its scale on the
sinogram TAILS: bins whose line of response misses the object (mu line integral
< 1e-3), where trues ~ 0 and prompts ~ scatter. Here the same deployable tail fit is
applied to each network's prediction:

    c_tail = argmin_c || prompts - c * pred ||^2   over tail bins
             (last radial column excluded: it holds the softplus padding bug)

and the rescaled prediction c_tail * pred is scored exactly like the originals:
sinogram metrics (evaluate_k.score, merged space, same target) and an image
(23 MLEM iterations, same settings as recon_eval.py), compared with the oracle image.

Writes results/level_fix.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import array_api_compat.cupy as xp

import mcgpu_pet_wrapper as mpw
import mcgpu_sss as sss
from mcgpu_sss import to_host
from mcgpu_recon import MCGPUProjector, mlem, attenuation_factors, attenuation_map_from_vox
from scatter_ml.predict import load_model, predict_scatter_from_prompts
from scatter_ml.representation import build_geometry
from evaluate_k import score, plane_order
import sss_materials  # noqa: F401  (patches sss.load_run_materials, see sss_materials.py)

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
MU_RHO = {1: 0.087, 2: 0.096, 3: 0.094, 4: 0.093}
FLOOR = 0.07
AIR = 1
MU_THRESH = 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_iter", type=int, default=23)
    ap.add_argument("--runs", type=int, default=0)
    ap.add_argument("--models", nargs="*", default=["k1", "k3", "k5", "k7", "k9"])
    ap.add_argument("--out", default="level_fix.json")
    a = ap.parse_args()
    split = json.loads((HERE / "runs/split.json").read_text())
    test = [Path(p) for p in split["test"]]
    test = test[:a.runs] if a.runs else test
    models = {m: load_model(HERE / "runs" / m / "best.pt") for m in a.models}

    cfg0 = mpw.load_config(test[0] / "config.json")
    _, r1, r2 = mpw.read_sinogram_ring_pairs(test[0], cfg0)
    A = MCGPUProjector(cfg0, r1, r2, xp=xp, plane_chunk=256)
    geom = build_geometry(cfg0)
    order = plane_order(geom)
    d_sorted = geom.d[order]
    out = {"n_iter": a.n_iter, "mu_thresh": MU_THRESH, "per_run": {}}
    for run in test:
        t0 = time.time()
        cfg = mpw.load_config(run / "config.json")
        vg = mpw.read_vox(run, cfg)
        obj = np.asarray(vg.material_id) != AIR
        y, _, _ = mpw.read_sinogram_ring_pairs(run, cfg)
        s, _, _ = mpw.read_sinogram_ring_pairs(run, cfg, scatter=True)
        prompts = (y + s).astype(np.float32)
        s_m = geom.merge(s)
        p_m = geom.merge(prompts)
        del y
        mats = sss.load_run_materials(run, cfg, verbose=False)
        mu_line = to_host(A(xp.asarray(sss.mu_map_per_mm(vg, mats, sss.E0_EV))))
        tail = geom.merge(mu_line.astype(np.float32)) < MU_THRESH   # both mirrors miss the object
        tail[:, :, -1] = False                                       # padding-bug column
        y_tot = xp.asarray(prompts)
        af = attenuation_factors(A, xp.asarray(attenuation_map_from_vox(vg, MU_RHO)))
        x_or = xp.asnumpy(mlem(A, y_tot, n_iter=a.n_iter, mult=af,
                               contamination=xp.asarray(s.astype(np.float32)),
                               sens_floor_frac=FLOOR))[obj]
        ent = {"n_tail_bins": int(tail.sum()),
               "tail_scatter_share": float(s_m[tail].sum() / s_m.sum())}
        for m, (model, device, meta) in models.items():
            pred = predict_scatter_from_prompts(prompts, cfg, model, window_k=meta["window_k"],
                                                device=device)
            pred_m = geom.merge(pred)
            c = sss.fit_scale_oracle(pred_m, p_m, mask=tail)
            sc, _, _ = score(c * pred_m, s_m, order, d_sorted)
            x = xp.asnumpy(mlem(A, y_tot, n_iter=a.n_iter, mult=af,
                                contamination=xp.asarray((c * pred).astype(np.float32)),
                                sens_floor_frac=FLOOR))[obj]
            ent[m] = {"c_tail": c, "agg8": sc["agg8"], "axial": sc["axial"],
                      "bias": float((x.mean() - x_or.mean()) / x_or.mean()),
                      "rel_rms": float(np.linalg.norm(x - x_or) / np.linalg.norm(x_or))}
            print(f"{run.name} {m} c_tail={c:.3f} total_ratio={sc['axial']['total_ratio']:.3f} "
                  f"agg8={sc['agg8']['err']:.4f} axial={sc['axial']['err']:.4f} "
                  f"bias={ent[m]['bias']*100:+.2f}% rms={ent[m]['rel_rms']*100:.2f}%", flush=True)
        out["per_run"][run.name] = ent
        print(f"{run.name} done ({time.time()-t0:.0f}s, {ent['n_tail_bins']} tail bins, "
              f"{ent['tail_scatter_share']*100:.1f}% of scatter in tail)", flush=True)
        del y_tot, af, prompts, s
        xp.get_default_memory_pool().free_all_blocks()
        (RES / a.out).write_text(json.dumps(out, indent=2))
    out["summary"] = {}
    for m in a.models:
        for key in ("bias", "rel_rms", "c_tail"):
            v = np.array([e[m][key] for e in out["per_run"].values()])
            out["summary"][f"{m}.{key}"] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
        for lvl in ("agg8", "axial"):
            v = np.array([e[m][lvl]["err"] for e in out["per_run"].values()])
            out["summary"][f"{m}.{lvl}.err"] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
        v = np.array([e[m]["axial"]["total_ratio"] for e in out["per_run"].values()])
        out["summary"][f"{m}.total_ratio"] = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
    (RES / a.out).write_text(json.dumps(out, indent=2))
    print("wrote", RES / a.out, flush=True)


if __name__ == "__main__":
    main()
