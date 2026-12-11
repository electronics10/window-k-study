"""diag_figures.py -- figures for the diagnosis section (what goes wrong, and why).

Inputs: results/dataset_stats.json, results/diag/*.npz + noise.json, results/metrics.json,
results/level_fix.json, results/recon_metrics.json (+ _slices.npz),
results/planes_run_01691_best_same.npz.  Writes results/fig12..fig17 and results/diag_summary.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
KS = [1, 3, 5, 7, 9]
COL = {1: "#1b9e77", 3: "#d95f02", 5: "#7570b3", 7: "#e7298a", 9: "#66a61e"}
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
SUMMARY = {}


def load():
    D = json.loads((RES / "dataset_stats.json").read_text())
    M = json.loads((RES / "metrics.json").read_text())
    return D, M


def fig_sf_physics(D, M):
    """fig12: the scatter fraction is set by how thick the object is; the networks regress to the mean."""
    runs = list(D)
    x = np.array([D[r]["object_mass_g"] / D[r]["axial_extent_mm"] * 10 for r in runs])  # g per cm of length
    sf = np.array([D[r]["sf"] for r in runs]) * 100
    part = np.array([D[r]["split"] for r in runs])
    tr = part == "train"
    fit = np.polyfit(x, sf, 1)
    r = np.corrcoef(x, sf)[0, 1]
    test = M["test_runs"]
    xt = np.array([D[t]["object_mass_g"] / D[t]["axial_extent_mm"] * 10 for t in test])
    sft = np.array([D[t]["sf"] for t in test]) * 100
    pred = {k: sft * np.array([M["per_run"][t][f"k{k}"]["axial"]["total_ratio"] for t in test]) for k in KS}
    weakest = test.index(min(test, key=lambda t: D[t]["trues"] + D[t]["scatter"]))

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.scatter(x[tr], sf[tr], s=22, color="0.65", label="training scans (50)")
    ax.scatter(x[part == "val"], sf[part == "val"], s=22, color="0.4", marker="s", label="validation scans (10)")
    ax.scatter(xt, sft, s=55, facecolor="white", edgecolor="k", lw=1.5, zorder=4, label="test scans: TRUE fraction")
    ax.scatter(xt, pred[7], s=40, color=COL[7], zorder=5, label="test scans: k = 7 PREDICTION")
    for a, b, c in zip(xt, sft, pred[7]):
        ax.annotate("", xy=(a, c), xytext=(a, b), arrowprops=dict(arrowstyle="->", color=COL[7], lw=1))
    xx = np.linspace(0, x.max() * 1.05, 50)
    ax.plot(xx, np.polyval(fit, xx), "k--", lw=1, label=f"trend (correlation {r:.2f})")
    ax.axhline(sf[tr].mean(), color="tab:blue", lw=1, ls=":", label=f"training average ({sf[tr].mean():.1f} %)")
    ax.set_xlabel("object mass per cm of length (g/cm)  ~ how thick the object is")
    ax.set_ylabel("scatter fraction (%)")
    ax.set_title("Thicker objects scatter more. The network pulls every\ntest scan towards the training average", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(RES / "fig13_scatter_fraction_physics.png")
    plt.close(fig)
    SUMMARY["sf_vs_mass_per_cm"] = {"corr": float(r), "slope_pct_per_gpcm": float(fit[0]),
                                    "train_sf_mean": float(sf[tr].mean()), "train_sf_sd": float(sf[tr].std(ddof=1)),
                                    "train_sf_min": float(sf[tr].min()), "train_sf_max": float(sf[tr].max())}
    SUMMARY["sf_corr_other"] = {n: float(np.corrcoef(v, sf)[0, 1]) for n, v in [
        ("mass", [D[q]["object_mass_g"] for q in runs]), ("volume", [D[q]["object_volume_mL"] for q in runs]),
        ("log_counts", np.log([D[q]["trues"] + D[q]["scatter"] for q in runs]))]}


def diag_runs(M):
    return {r: np.load(RES / "diag" / f"{r}.npz") for r in M["test_runs"] if (RES / "diag" / f"{r}.npz").exists()}


def fig_where(M, Z, D):
    """fig13: the extra scatter sits INSIDE the object, not in the tails; so the tail fit cannot fix it."""
    runs = [r for r in M["test_runs"] if r in Z]
    runs.sort(key=lambda r: D[r]["sf"])
    L = json.loads((RES / "level_fix.json").read_text()) if (RES / "level_fix.json").exists() else None
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    xs = np.arange(len(runs))
    lab = [f"{r[4:]}\n{D[r]['sf']*100:.0f} %" for r in runs]
    out = {}
    for ax, where, ttl in [(axes[0], "tail", "OUTSIDE the object (tails)"),
                           (axes[1], "obj", "INSIDE the object")]:
        for j, k in enumerate(KS):
            v = [Z[r][f"k{k}_{where}_plane"].sum() / Z[r][f"S_{where}_plane"].sum() for r in runs]
            out[f"k{k}.{where}"] = v
            ax.bar(xs + (j - 2) * 0.16, v, 0.16, color=COL[k], label=f"k = {k}")
        ax.axhline(1, color="k", lw=1)
        ax.set_xticks(xs, lab, fontsize=7)
        ax.set_title(f"predicted / true scatter, {ttl}", fontsize=10)
        ax.set_xlabel("test scan (sorted by true scatter fraction)", fontsize=8.5)
        ax.set_ylim(0, 3)
    axes[0].legend(fontsize=7.5, ncol=2)
    ax = axes[2]
    if L:
        for j, k in enumerate(KS):
            before = [M["per_run"][r][f"k{k}"]["axial"]["total_ratio"] for r in runs]
            after = [L["per_run"][r][f"k{k}"]["axial"]["total_ratio"] if r in L["per_run"] else np.nan for r in runs]
            ax.scatter(before, after, color=COL[k], s=25, label=f"k = {k}")
        ax.plot([0.5, 3], [0.5, 3], "k--", lw=1, label="no change")
        ax.axhline(1, color="0.5", lw=0.8)
        ax.set_xlabel("total predicted / true, BEFORE tail rescaling")
        ax.set_ylabel("AFTER tail rescaling")
        ax.set_title("Rescaling to match the tails (as SSS does)\nbarely moves the total", fontsize=10)
        ax.legend(fontsize=7.5)
    else:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(RES / "fig14_where_the_error_is.png")
    plt.close(fig)
    SUMMARY["tail_vs_object_ratio"] = {k: {"median": float(np.median(v)), "min": float(np.min(v)),
                                           "max": float(np.max(v))} for k, v in out.items()}
    SUMMARY["tail_share_of_scatter"] = {r: float(Z[r]["S_tail_plane"].sum() / (Z[r]["S_tail_plane"].sum() + Z[r]["S_obj_plane"].sum())) for r in runs}


def regress(Z, runs, k):
    """Object blocks only: pred ~ a*S + b*T (least squares, no intercept)."""
    res = {}
    for r in runs:
        z = Z[r]
        m = z["tail_frac_agg"] < 0.5
        S, T, P = z["S_agg"][m], z["T_agg"][m], z[f"k{k}_agg"][m]
        X = np.stack([S, T], 1)
        (a, b), *_ = np.linalg.lstsq(X, P, rcond=None)
        res[r] = {"a": float(a), "b": float(b),
                  "share_from_trues": float(b * T.sum() / P.sum()),
                  "excess_share": float((P.sum() - S.sum()) / P.sum())}
    return res


def fig_follow(M, Z, D):
    """fig14: inside the object the prediction leans towards the training average:
    too much where the scan has little scatter, too little where it has a lot."""
    runs = [r for r in M["test_runs"] if r in Z]
    R = {kk: regress(Z, runs, kk) for kk in KS}
    fig = plt.figure(figsize=(13.5, 4.3))
    gs = fig.add_gridspec(1, 6, width_ratios=[1, 1, 1, 0.06, 0.3, 1.3])
    pick = [("run_01259", "low scatter"), ("run_01691", "high scatter"), ("run_01290", "highest scatter")]
    for i, (r, what) in enumerate(pick):
        ax = fig.add_subplot(gs[i])
        z = np.load(RES / "diag" / f"planes_{r}.npz")
        pred = z["k7"].astype(float).copy(); pred[:, -1] = 0
        s_sm = gaussian_filter(z["true"].astype(float), 3)
        res = (gaussian_filter(pred, 3) - s_sm) / s_sm.max() * 100
        t_sm = gaussian_filter(z["trues"].astype(float), 3)
        im = ax.imshow(res, aspect="auto", cmap="RdBu_r", vmin=-40, vmax=40)
        ax.contour(t_sm, levels=[0.3 * t_sm.max()], colors="k", linewidths=0.8)
        ratio = M["per_run"][r]["k7"]["axial"]["total_ratio"]
        ax.set_title(f"{r} ({what}: {D[r]['sf']*100:.0f} %)\nk = 7 predicts {ratio:.2f} x the true total", fontsize=9)
        ax.grid(False); ax.set_xlabel("radial bin", fontsize=8)
        if i == 0:
            ax.set_ylabel("angular bin", fontsize=8)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[3]))
    cb.set_label("prediction - truth (% of peak scatter)", fontsize=8)
    ax3 = fig.add_subplot(gs[5])
    sfs = np.array([D[r]["sf"] for r in runs]) * 100
    for kk in KS:
        v = [Z[r][f"k{kk}_obj_plane"].sum() / Z[r]["S_obj_plane"].sum() for r in runs]
        ax3.scatter(sfs, v, color=COL[kk], s=25, label=f"k = {kk}")
    tr_mean = SUMMARY.get("sf_vs_mass_per_cm", {}).get("train_sf_mean")
    if tr_mean:
        ax3.axvline(tr_mean, color="tab:blue", ls=":", lw=1, label=f"training average ({tr_mean:.0f} %)")
    ax3.axhline(1, color="k", lw=1)
    ax3.set_xlabel("true scatter fraction of the scan (%)")
    ax3.set_ylabel("predicted / true scatter inside the object")
    ax3.set_title("All 10 test scans: too much below the training\naverage, too little above it", fontsize=9.5)
    ax3.legend(fontsize=7, loc="upper right")
    fig.suptitle("Prediction minus truth for one plane (d = 0), blurred.  Red = too much, blue = too little;"
                 " black line = outline of the object's true counts.", fontsize=10)
    fig.subplots_adjust(left=0.05, right=0.98, wspace=0.25, top=0.80, bottom=0.14)
    fig.savefig(RES / "fig15_prediction_follows_trues.png")
    plt.close(fig)
    SUMMARY["regression_object_blocks"] = R


def fig_noise():
    """fig15: fine texture of the prediction = a scaled copy of the input's noise."""
    noise = json.loads((RES / "diag" / "noise.json").read_text())
    z = np.load(RES / "planes_run_01691_best_same.npz")
    import mcgpu_pet_wrapper as mpw
    from scatter_ml.representation import build_geometry
    split = json.loads((HERE / "runs/split.json").read_text())
    geom = build_geometry(mpw.load_config(Path(split["test"][0]) / "config.json"))
    seg = geom.segments[0]; plane = int(seg[len(seg) // 2])
    hp = lambda x: x - gaussian_filter(x.astype(float), 2)
    sl = (slice(60, 100), slice(60, 110))
    pr, tr = z["prompts"][plane], z["true"][plane]
    p7 = z["k7"][plane]
    imgs = [(hp(pr)[sl], "measured data (input):\nfine texture = counting noise"),
            (hp(p7)[sl], "k = 7 prediction:\nfine texture"),
            (hp(tr)[sl], "true scatter:\nfine texture (its own noise)")]
    fig = plt.figure(figsize=(13, 3.9))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.4])
    lim = np.percentile(np.abs(imgs[0][0]), 99)
    for i, (im, t) in enumerate(imgs):
        ax = fig.add_subplot(gs[i])
        l = lim if i == 0 else lim * 0.3
        ax.imshow(im, cmap="RdBu_r", vmin=-l, vmax=l, aspect="auto")
        ax.set_title(t + ("" if i == 0 else "\n(colour scale 3x stronger)"), fontsize=9)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax = fig.add_subplot(gs[3])
    runs = list(noise)
    w = 0.25
    for j, (key, lab, c) in enumerate([("corr_hp_prompts", "with the INPUT's texture", "0.3"),
                                       ("corr_hp_scatter", "with the true scatter's texture", "tab:orange"),
                                       ("corr_hp_trues", "with the true counts' texture", "tab:blue")]):
        v = [np.mean([noise[r][f"k{k}"][key] for r in runs]) for k in KS]
        ax.bar(np.arange(len(KS)) + (j - 1) * w, v, w, color=c, label=lab)
    ax.set_xticks(range(len(KS)), [f"k = {k}" for k in KS])
    ax.set_ylim(0, 1)
    ax.set_ylabel("correlation (mean of 10 scans)")
    ax.set_title("Correlation of the prediction's fine texture ...", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="lower right")
    fig.suptitle("A zoomed patch (40 angles x 50 radial bins) of the plane in Figure 5, after removing the smooth part", fontsize=10)
    fig.tight_layout()
    fig.savefig(RES / "fig16_noise_leak.png")
    plt.close(fig)
    SUMMARY["noise"] = {f"k{k}": {key: float(np.mean([noise[r][f"k{k}"][key] for r in runs]))
                                  for key in noise[runs[0]][f"k{k}"]} for k in KS}


def fig_image_link(M):
    """fig16: sinogram level error -> image bias, one straight line; plus a line profile."""
    R = json.loads((RES / "recon_metrics.json").read_text())
    Zs = np.load(RES / "recon_metrics_slices.npz")
    runs = M["test_runs"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    allx, ally = [], []
    for k in KS:
        x = [(M["per_run"][r][f"k{k}"]["axial"]["total_ratio"] - 1) * 100 for r in runs]
        y = [R["per_run"][r][f"k{k}"]["bias"] * 100 for r in runs]
        ax.scatter(x, y, color=COL[k], s=25, label=f"k = {k}")
        allx += x; ally += y
    xs = [(M["per_run"][r]["sss"]["axial"]["total_ratio"] - 1) * 100 for r in runs if "sss" in M["per_run"][r] and "sss" in R["per_run"][r]]
    ys = [R["per_run"][r]["sss"]["bias"] * 100 for r in runs if "sss" in M["per_run"][r] and "sss" in R["per_run"][r]]
    if xs:
        ax.scatter(xs, ys, marker="s", color="k", s=25, label="SSS")
    fit = np.polyfit(allx, ally, 1)
    xx = np.linspace(min(allx), max(allx), 10)
    ax.plot(xx, np.polyval(fit, xx), "k--", lw=1, label=f"trend: {fit[0]:.2f} % image bias per 1 % scatter error")
    ax.axhline(0, color="0.5", lw=0.8); ax.axvline(0, color="0.5", lw=0.8)
    ax.set_xlabel("sinogram: predicted total scatter vs true (% too much)")
    ax.set_ylabel("image: bias vs oracle image (%)")
    ax.set_title("Each dot is one network on one test scan", fontsize=10)
    ax.legend(fontsize=7.5)
    SUMMARY["image_link"] = {"slope": float(fit[0]), "intercept": float(fit[1]),
                             "corr": float(np.corrcoef(allx, ally)[0, 1])}
    ax = axes[1]
    r = "run_01691"
    zc = int(Zs[f"{r}__z"]); mask = Zs[f"{r}__mask"].astype(bool)
    row = int(np.argmax(mask.sum(axis=1)))
    arms = [("none", "no correction", "0.55", "-"), ("k1", "k = 1", COL[1], "-"), ("k7", "k = 7", COL[7], "-"),
            ("sss", "SSS", "k", ":"), ("oracle", "oracle (true scatter)", "tab:blue", "--")]
    for a, lab, c, ls in arms:
        key = f"{r}__{a}"
        if key in Zs:
            prof = gaussian_filter(Zs[key][row].astype(float), 1)
            ax.plot(np.arange(prof.size), prof, color=c, ls=ls, lw=1.6, label=lab)
    ax.set_xlabel("position across the slice (mm)")
    ax.set_ylabel("reconstructed activity (arbitrary units)")
    ax.set_title(f"{r}: one line through the slice of Figure 9", fontsize=10)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(RES / "fig17_level_to_image.png")
    plt.close(fig)


def main():
    D, M = load()
    fig_sf_physics(D, M)
    Z = diag_runs(M)
    if Z:
        fig_where(M, Z, D)
        fig_follow(M, Z, D)
    if (RES / "diag" / "noise.json").exists():
        fig_noise()
    fig_image_link(M)
    (RES / "diag_summary.json").write_text(json.dumps(SUMMARY, indent=2))
    print("diag figures written")


if __name__ == "__main__":
    main()
