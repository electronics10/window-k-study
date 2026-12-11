"""evaluate_k.py -- score every trained k on the 10 held-out TEST runs.

    pixi run python evaluate_k.py                 # all runs/k*/best.pt
    pixi run python evaluate_k.py --ckpt last     # sensitivity: last epoch

Follows sinogram_metrics_caveats.md. Everything is compared in MERGED plane
space (mirror planes summed; exact, see representation.py) against the MCGPU
scatter sinogram of the same run. Raw per-bin error is never computed.

Per (model, run):
  agg_err   aggregated shape error ||c*Sa - Ya|| / ||Ya||, blocks of
            (planes x angles x radial) bins summed; c fitted per run
  agg_floor its Poisson floor sqrt(sum Ya / sum Ya^2) -- the error a PERFECT
            mean estimate would still show from MC noise alone
  c         the fitted scale (1.0 = the absolute level is right)
  axial_err per-plane total (axial profile) error ||P_pred - P_true|| / ||P_true||,
            NO scale fit, with its own Poisson floor
  debiased  noise-debiased shape error on the aggregated blocks (secondary check)

Two targets (--target):
  same   input = full prompts, target = the run's full MCGPU scatter. The target's
         noise is ALSO inside the input (split=False training), so a network that
         copies centre-plane noise is rewarded. Kept because it matches the brief.
  split  Poisson-thin every bin 50/50 (binomial). input = trues_A + scatter_A,
         target = scatter_B. B's noise is independent of the input, so copying
         cannot help. Costs: the input has half the counts (still inside the
         training range, which spans ~4e7..1e9 counts per run).

Model 'baseline' = f * prompts, f = this run's TRUE scatter fraction (an oracle,
favourable to the baseline): "scatter is a fixed fraction of what was measured,
and we magically know the fraction". No network involved.

Predictions go through scatter_ml.predict.predict_scatter_from_prompts (the
fixed predict.py), fed the same prompts predict_scatter would build.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import mcgpu_pet_wrapper as mpw
from scatter_ml.predict import load_model, predict_scatter_from_prompts
from scatter_ml.representation import build_geometry

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache_merged"
RES = HERE / "results"

# block sizes (planes, angles, radial) along the (d, s)-sorted merged plane axis
AGG_LEVELS = {"agg8": (8, 8, 8), "agg16": (16, 16, 16)}
# ring-difference groups for the by-d breakdown (segment d holds 75-d planes)
D_GROUPS = [(0, 9), (10, 19), (20, 29), (30, 39), (40, 49), (50, 74)]


def plane_order(geom):
    """Merged plane indices sorted by segment d, then axial position s."""
    return np.concatenate([geom.segments[d] for d in sorted(geom.segments)])


def agg(a, bp, ba, br):
    n_p, n_a, n_r = a.shape
    a = a[:n_p // bp * bp, :n_a // ba * ba, :n_r // br * br]
    return a.reshape(n_p // bp, bp, n_a // ba, ba, n_r // br, br).sum(axis=(1, 3, 5),
                                                                     dtype=np.float64)


def shape_metrics(pred, true):
    c = float((pred * true).sum() / max((pred * pred).sum(), 1e-30))
    err = float(np.linalg.norm(c * pred - true) / np.linalg.norm(true))
    floor = float(np.sqrt(true.sum() / (true ** 2).sum()))
    sig = (true ** 2).sum() - true.sum()
    res = ((c * pred - true) ** 2).sum() - true.sum()
    deb = float(np.sqrt(max(res, 0) / max(sig, 1)))
    return {"err": err, "floor": floor, "c": c, "debiased": deb,
            "mean_counts_per_block": float(true.mean())}


def score(pred_m, true_m, order, d_sorted):
    p, t = pred_m[order], true_m[order]
    out = {}
    for name, (bp, ba, br) in AGG_LEVELS.items():
        out[name] = shape_metrics(agg(p, bp, ba, br), agg(t, bp, ba, br))
    # by ring-difference group: agg8 blocks inside the group, GLOBAL agg8 c
    c = out["agg8"]["c"]
    out["by_d"] = {}
    for lo, hi in D_GROUPS:
        sel = (d_sorted >= lo) & (d_sorted <= hi)
        pa, ta = agg(p[sel], 8, 8, 8), agg(t[sel], 8, 8, 8)
        out["by_d"][f"{lo}-{hi}"] = {
            "err": float(np.linalg.norm(c * pa - ta) / np.linalg.norm(ta)),
            "floor": float(np.sqrt(ta.sum() / (ta ** 2).sum())),
            "n_planes": int(sel.sum()),
            "scatter_share": float(t[sel].sum(dtype=np.float64) / t.sum(dtype=np.float64))}
    # last radial column: the model pads it with 0 BEFORE softplus -> constant ln2
    out["last_col"] = {"pred_share": float(p[:, :, -1].sum(dtype=np.float64) / p.sum(dtype=np.float64)),
                       "true_share": float(t[:, :, -1].sum(dtype=np.float64) / t.sum(dtype=np.float64))}
    Pp = p.sum(axis=(1, 2), dtype=np.float64)
    Pt = t.sum(axis=(1, 2), dtype=np.float64)
    out["axial"] = {"err": float(np.linalg.norm(Pp - Pt) / np.linalg.norm(Pt)),
                    "floor": float(np.sqrt(Pt.sum() / (Pt ** 2).sum())),
                    "total_ratio": float(Pp.sum() / Pt.sum())}
    return out, Pp, Pt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="best", choices=["best", "last"])
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--models", nargs="*", default=None,
                    help="subdirs of runs_dir to score (default: all with a checkpoint)")
    ap.add_argument("--target", default="same", choices=["same", "split"])
    ap.add_argument("--save_planes", type=int, default=1,
                    help="save predicted planes of the first N test runs for figures")
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    runs_dir = HERE / a.runs_dir
    split = json.loads((runs_dir / "split.json").read_text())
    test = [Path(p) for p in split["test"]]
    cfg = mpw.load_config(test[0] / "config.json")
    geom = build_geometry(cfg)
    order = plane_order(geom)
    d_sorted = geom.d[order]

    models = a.models or sorted(p.name for p in runs_dir.iterdir()
                                if (p / f"{a.ckpt}.pt").exists())
    loaded = {}
    for m in models:
        model, device, meta = load_model(runs_dir / m / f"{a.ckpt}.pt")
        ck = torch.load(runs_dir / m / f"{a.ckpt}.pt", map_location="cpu")
        loaded[m] = (model, device, meta["window_k"], int(ck["epoch"]) + 1)
        print(f"loaded {m}: k={meta['window_k']} epoch={int(ck['epoch'])+1}", flush=True)

    results = {"ckpt": a.ckpt, "target": a.target, "agg_levels": AGG_LEVELS,
               "test_runs": [r.name for r in test],
               "models": {m: {"k": v[2], "epoch": v[3]} for m, v in loaded.items()},
               "per_run": {}}
    profiles = {}
    for i, run in enumerate(test):
        t_m = np.load(CACHE / run.name / "trues_merged.npy").astype(np.float32)
        s_m = np.load(CACHE / run.name / "scatter_merged.npy").astype(np.float32)
        if a.target == "split":
            rng = np.random.default_rng(1000 + i)
            tA = rng.binomial(t_m.astype(np.int64), 0.5).astype(np.float32)
            sA = rng.binomial(s_m.astype(np.int64), 0.5).astype(np.float32)
            prompts_m = tA + sA
            s_m = s_m - sA                               # target = independent half B
            del tA, sA
        else:
            prompts_m = t_m + s_m
        prompts_o = geom.unmerge(prompts_m)          # exact: merge(unmerge(x)) == x
        entry = {"scatter_total": float(s_m.sum()), "trues_total": float(t_m.sum())}
        sc, Pp, Pt = score(prompts_m * float(s_m.sum() / prompts_m.sum()), s_m, order, d_sorted)
        entry["baseline"] = sc
        prof = {"true": Pt.tolist(), "baseline": Pp.tolist()}
        planes = {}
        sss_f = CACHE / run.name / "sss_merged.npy"
        if sss_f.exists():                            # side check on the runs that have SSS
            sss_m = np.load(sss_f) * (0.5 if a.target == "split" else 1.0)  # half-B has half the mean
            sc, Pp, _ = score(sss_m, s_m, order, d_sorted)
            entry["sss"] = sc
            prof["sss"] = Pp.tolist()
            if i < a.save_planes:
                planes["sss"] = sss_m
            del sss_m
        for m, (model, device, k, _) in loaded.items():
            pred_o = predict_scatter_from_prompts(prompts_o, cfg, model, window_k=k,
                                                  device=device)
            pred_m = geom.merge(pred_o)
            sc, Pp, _ = score(pred_m, s_m, order, d_sorted)
            entry[m] = sc
            prof[m] = Pp.tolist()
            if i < a.save_planes:
                planes[m] = pred_m
            print(f"{run.name} {m:10s} agg8 err={sc['agg8']['err']:.4f} "
                  f"floor={sc['agg8']['floor']:.4f} c={sc['agg8']['c']:.3f} "
                  f"axial={sc['axial']['err']:.4f}", flush=True)
        results["per_run"][run.name] = entry
        profiles[run.name] = prof
        if i < a.save_planes:
            np.savez_compressed(RES / f"planes_{run.name}_{a.ckpt}_{a.target}.npz",
                                true=s_m, prompts=prompts_m,
                                **{m: v for m, v in planes.items()})

    # summaries: mean/SD over runs, and paired differences vs k1
    summ = {}
    names = ["baseline"] + list(loaded)
    for m in names:
        summ[m] = {}
        for lvl in list(AGG_LEVELS) + ["axial"]:
            for key in ("err", "floor", "c", "debiased", "total_ratio"):
                vals = [results["per_run"][r][m][lvl].get(key) for r in results["per_run"]]
                if vals[0] is None:
                    continue
                v = np.array(vals)
                summ[m][f"{lvl}.{key}"] = {"mean": float(v.mean()),
                                           "sd": float(v.std(ddof=1)),
                                           "min": float(v.min()), "max": float(v.max())}
    ref = "k1" if "k1" in loaded else None
    paired = {}
    if ref:
        for m in loaded:
            paired[m] = {}
            for lvl in list(AGG_LEVELS) + ["axial"]:
                d = np.array([results["per_run"][r][m][lvl]["err"]
                              - results["per_run"][r][ref][lvl]["err"]
                              for r in results["per_run"]])
                paired[m][lvl] = {"mean_diff_vs_k1": float(d.mean()),
                                  "sd_diff": float(d.std(ddof=1)),
                                  "n_runs_better_than_k1": int((d < 0).sum()),
                                  "n_runs": int(len(d))}
    if ref:
        for m in loaded:
            for g in results["per_run"][test[0].name][m]["by_d"]:
                dd = np.array([results["per_run"][r][m]["by_d"][g]["err"]
                               - results["per_run"][r][ref]["by_d"][g]["err"]
                               for r in results["per_run"]])
                paired[m][f"by_d.{g}"] = {"mean_diff_vs_k1": float(dd.mean()),
                                          "sd_diff": float(dd.std(ddof=1)),
                                          "n_runs_better_than_k1": int((dd < 0).sum())}
    # SSS side check: every arm, on only the runs that have an SSS estimate
    sub = [r for r in results["per_run"] if "sss" in results["per_run"][r]]
    if sub:
        results["sss_subset"] = {"runs": sub}
        for m in ["sss", "baseline"] + list(loaded):
            for lvl in ("agg8", "axial"):
                for key in ("err", "c"):
                    if key == "c" and lvl == "axial":
                        continue
                    v = np.array([results["per_run"][r][m][lvl][key] for r in sub])
                    results["sss_subset"][f"{m}.{lvl}.{key}"] = {
                        "mean": float(v.mean()), "per_run": v.tolist()}
    results["summary"] = summ
    results["paired_vs_k1"] = paired
    tag = ("" if a.ckpt == "best" else "_last") + ("" if a.target == "same" else "_split")
    (RES / f"metrics{tag}.json").write_text(
        json.dumps(results, indent=2))
    (RES / f"axial_profiles{tag}.json").write_text(json.dumps(profiles))
    print("wrote results", flush=True)


if __name__ == "__main__":
    main()
