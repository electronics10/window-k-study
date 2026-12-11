"""sss_run.py -- prototype SSS estimate for each test run, computed once.

    pixi run python sss_run.py --runs 3   # side check: first 3 test runs (split order)

Recipe from the prototype's compare.py: a 10-iteration MLEM of the prompts
(attenuation-corrected, no scatter term) gives the activity estimate; SSS
(mcgpu_sss.sss_estimate, compare.py knobs) gives the unscaled single-scatter
sinogram; the scale is fitted on the object-missing tail (fit_scale_tail), the
deployable choice. The oracle scale (least squares against the true scatter over
all bins) is stored too, for reference only.

Writes cache_merged/<run>/sss_merged.npy (tail-scaled, merged planes, float32)
and results/sss_info.json.
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import array_api_compat.cupy as xp

import mcgpu_pet_wrapper as mpw
import mcgpu_sss as sss
from mcgpu_sss import to_host
from mcgpu_recon import MCGPUProjector, mlem, attenuation_factors, attenuation_map_from_vox
from scatter_ml.representation import build_geometry

HERE = Path(__file__).resolve().parent
# The run folders' materials/ symlink points at a deleted venv. The wrapper ships
# byte-identical tables (md5 matches MCGPU-PET's own sample materials), so read them there.
MAT_DIR = Path(mpw.__file__).parent / "materials"
def _load_materials(run_dir, config, verbose=True):
    return [sss.parse_mcgpu_material(MAT_DIR / Path(p).name, verbose)
            for p in config["mcgpu"]["materials"]]
sss.load_run_materials = _load_materials
MU_RHO = {1: 0.087, 2: 0.096, 3: 0.094, 4: 0.093}
FLOOR = 0.07

ap = argparse.ArgumentParser(); ap.add_argument("--runs", type=int, default=0); a = ap.parse_args()
test = [Path(p) for p in json.loads((HERE / "runs/split.json").read_text())["test"]]
test = test[:a.runs] if a.runs else test
cfg0 = mpw.load_config(test[0] / "config.json")
geom = build_geometry(cfg0)
_, r1, r2 = mpw.read_sinogram_ring_pairs(test[0], cfg0)
A = MCGPUProjector(cfg0, r1, r2, xp=xp, plane_chunk=256)
info_path = HERE / "results/sss_info.json"
info = json.loads(info_path.read_text()) if info_path.exists() else {}
for run in test:
    if (HERE / "cache_merged" / run.name / "sss_merged.npy").exists() and run.name in info:
        print(run.name, "already done", flush=True)
        continue
    t0 = time.time()
    cfg = mpw.load_config(run / "config.json")
    vg = mpw.read_vox(run, cfg)
    y, _, _ = mpw.read_sinogram_ring_pairs(run, cfg)
    s, _, _ = mpw.read_sinogram_ring_pairs(run, cfg, scatter=True)
    y_tot = xp.asarray((y + s).astype(np.float32))
    af = attenuation_factors(A, xp.asarray(attenuation_map_from_vox(vg, MU_RHO)))
    lam = mlem(A, y_tot, n_iter=10, mult=af, sens_floor_frac=FLOOR)
    t1 = time.time()
    mats = sss.load_run_materials(run, cfg, verbose=False)
    mu511 = sss.mu_map_per_mm(vg, mats, sss.E0_EV)
    s_sss = sss.sss_estimate(run, cfg, vg, to_host(lam), r1, r2, xp=xp, crystal_stride=8,
                             n_ring_samples=15, point_stride=4, use_cache=False, verbose=False)
    t2 = time.time()
    mu_line = A(xp.asarray(mu511))
    c_tail, n_tail = sss.fit_scale_tail(s_sss, y_tot, mu_line)
    s_h = to_host(s_sss).astype(np.float64)
    c_oracle = float((s_h * s).sum() / (s_h * s_h).sum())
    scaled = (c_tail if np.isfinite(c_tail) else c_oracle) * s_h
    m = geom.merge(scaled.astype(np.float32))
    np.save(HERE / "cache_merged" / run.name / "sss_merged.npy", m)
    info[run.name] = {"c_tail": c_tail, "n_tail_bins": n_tail, "c_oracle": c_oracle,
                      "scale_used": "tail" if np.isfinite(c_tail) else "oracle (tail fit failed)",
                      "total_ratio_vs_true": float(m.sum() / s.sum()),
                      "sec_mlem": t1 - t0, "sec_sss": t2 - t1, "sec_total": time.time() - t0}
    info_path.write_text(json.dumps(info, indent=2))
    print(run.name, json.dumps(info[run.name]), flush=True)
    del y_tot, af, lam, s_sss, mu_line
    xp.get_default_memory_pool().free_all_blocks()
