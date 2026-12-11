"""make_figures.py -- all figures in results/, from metrics.json, histories and
the saved test-run planes only (no recomputation of metrics).

    pixi run python make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import mcgpu_pet_wrapper as mpw
from scatter_ml.representation import build_geometry

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
RUNS = HERE / "runs"
KS = [1, 3, 5, 7, 9]
COL = {1: "#1b9e77", 3: "#d95f02", 5: "#7570b3", 7: "#e7298a", 9: "#66a61e"}

plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3})


def fig_error_vs_k(M, lvl="agg8"):
    runs = M["test_runs"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (key, title) in zip(axes, [(lvl, "Shape error (blocks of bins summed)"),
                                       ("axial", "Per-plane total error (axial profile)")]):
        per = np.array([[M["per_run"][r][f"k{k}"][key]["err"] for k in KS] for r in runs]) * 100
        flo = np.array([M["per_run"][r][f"k{k}"][key]["floor"] for k in KS[:1] for r in runs]) * 100
        base = np.array([M["per_run"][r]["baseline"][key]["err"] for r in runs]) * 100
        for row in per:
            ax.plot(KS, row, color="0.75", lw=0.8, zorder=1)
        ax.errorbar(KS, per.mean(0), yerr=per.std(0, ddof=1), fmt="o-", color="k",
                    capsize=4, lw=2, zorder=3, label="mean ± SD over 10 test runs")
        ax.axhline(flo.mean(), color="tab:blue", ls="--",
                   label=f"noise floor (mean {flo.mean():.2f} %)")
        ax.set_xticks(KS)
        ax.set_xlabel("window k (number of neighbouring planes the network sees)")
        ax.set_ylabel("error vs MCGPU scatter (%)")
        ax.set_title(title + f"\n(no-network baseline: {base.mean():.1f} ± {base.std(ddof=1):.1f} %)",
                     fontsize=9.5)
        top = 1.25 * (per.mean(0) + per.std(0, ddof=1)).max()
        ax.set_ylim(0, top)
        for r, row in zip(runs, per):
            if row.max() > top:
                ax.text(0.5, 0.98, f"{r} is off scale (up to {row.max():.0f} %)",
                        transform=ax.transAxes, fontsize=7.5, ha="center", va="top", color="0.4")
    axes[0].plot([], [], color="0.75", lw=0.8, label="one test run")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8.5, frameon=False)
    fig.savefig(RES / "fig02_error_vs_k.png")
    plt.close(fig)


def fig_loss_curves():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for k in KS:
        h = json.loads((RUNS / f"k{k}" / "history.json").read_text())
        ep = [r["epoch"] for r in h["epochs"]]
        axes[0].plot(ep, [r["train"] for r in h["epochs"]], "o-", ms=3, color=COL[k], label=f"k={k}")
        axes[1].plot(ep, [r["val"] for r in h["epochs"]], "o-", ms=3, color=COL[k], label=f"k={k}")
        axes[1].plot(h["best_epoch"], h["best_val"], "*", ms=12, color=COL[k], mec="k")
    for ax, t in zip(axes, ["training loss (50 runs)", "validation loss (10 runs); ★ = checkpoint kept"]):
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_title(t, fontsize=10)
    axes[0].set_ylabel("MSE loss in per-window scaled units (log scale)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "fig01_loss_curves.png")
    plt.close(fig)


def fig_plane(M, geom, run, d=0, ckpt="best"):
    z = np.load(RES / f"planes_{run}_{ckpt}_same.npz")
    seg = geom.segments[d]
    plane = int(seg[len(seg) // 2])
    true = z["true"][plane]
    preds = {k: z[f"k{k}"][plane] for k in KS}
    vmax = max(np.percentile(true, 99.5),
               max(np.percentile(p[:, :-1], 99.5) for p in preds.values()))
    ncol = max(len(KS), 3)
    fig, axes = plt.subplots(2, ncol, figsize=(3.1 * ncol, 7.2), squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)
    pr = z["prompts"][plane]
    from scipy.ndimage import gaussian_filter
    smooth = gaussian_filter(true.astype(np.float64), 3)
    top = [(axes[0, 0], pr, "measured data (prompts, counts per bin)\nthe network's input", "gray_r", pr.max()),
           (axes[0, 1], true, "MCGPU scatter = the answer\n(one noisy random sample)", "magma", vmax),
           (axes[0, 2], smooth, "the same answer, blurred\n(roughly the smooth mean)", "magma", vmax)]
    for ax, img, ttl, cm, vm in top:
        ax.set_visible(True)
        im = ax.imshow(img, aspect="auto", cmap=cm, vmin=0, vmax=vm)
        ax.set_title(ttl, fontsize=9.5)
        if cm == "gray_r":
            cbp = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.2)
            cbp.set_label("prompts per bin", fontsize=8)
    for ax, k in zip(axes[1], KS):
        ax.set_visible(True)
        im = ax.imshow(preds[k], aspect="auto", cmap="magma", vmin=0, vmax=vmax)
        ax.set_title(f"network prediction, k = {k}", fontsize=9.5)
    for ax in axes.ravel():
        ax.set_xlabel("radial bin", fontsize=8)
        ax.grid(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("angular bin", fontsize=8)
    fig.subplots_adjust(hspace=0.38, wspace=0.28)
    cb = fig.colorbar(im, ax=list(axes[1]) + [axes[0, 1], axes[0, 2]], fraction=0.012, pad=0.01)
    cb.set_label("scatter counts per bin (linear, one shared scale)")
    fig.suptitle(f"Test run {run}: one sinogram plane (ring difference 0, middle of the scanner)",
                 fontsize=11)
    fig.savefig(RES / "fig05_sinogram_plane.png", bbox_inches="tight")
    plt.close(fig)

    # same plane, summed over angles: a smooth 1D view that is easier to read
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(true.sum(0), color="0.5", lw=1, label="MCGPU scatter (truth)")
    for k in KS:
        ax.plot(preds[k].sum(0), color=COL[k], lw=1.3, label=f"k={k}")
    ax.set_xlabel("radial bin")
    ax.set_ylabel("counts (summed over 160 angles)")
    ax.set_title(f"test run {run}, same plane, angles summed", fontsize=10)
    ax.annotate("last radial bin: a fixed false value\nfrom a padding bug (Appendix A.2)",
                (192, max(p.sum(0)[-1] for p in preds.values())), (120, ax.get_ylim()[1] * 0.8),
                fontsize=8, arrowprops=dict(arrowstyle="->", color="0.3"))
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(RES / "fig06_radial_profile.png")
    plt.close(fig)


def fig_axial(M, geom, run, ckpt="best"):
    P = json.loads((RES / f"axial_profiles{"" if ckpt == "best" else "_last"}.json").read_text())[run]
    order = np.concatenate([geom.segments[d] for d in sorted(geom.segments)])
    seg0 = geom.segments[0]
    pos = {int(m): i for i, m in enumerate(order)}
    idx = [pos[int(m)] for m in seg0]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(np.arange(len(seg0)), np.array(P["true"])[idx], "o", ms=3, color="0.4",
            label="MCGPU scatter (truth)")
    for k in KS:
        ax.plot(np.arange(len(seg0)), np.array(P[f"k{k}"])[idx], color=COL[k], lw=1.2,
                label=f"k={k}")
    ax.set_xlabel("axial position (direct plane / ring number)")
    ax.set_ylabel("scatter counts in the plane")
    ax.set_title(f"test run {run}: scatter total per plane along the scanner", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "fig07_axial_profile.png")
    plt.close(fig)


def fig_by_d(M):
    runs = M["test_runs"]
    groups = list(M["per_run"][runs[0]]["baseline"]["by_d"])
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(8, 4))
    base = np.array([[M["per_run"][r]["baseline"]["by_d"][g]["err"] for g in groups] for r in runs]) * 100
    ax.plot(x, base.mean(0), "s--", color="0.55", label="no-network baseline")
    for k in KS:
        e = np.array([[M["per_run"][r][f"k{k}"]["by_d"][g]["err"] for g in groups] for r in runs]) * 100
        ax.plot(x, e.mean(0), "o-", color=COL[k], label=f"k = {k}")
    fl = np.array([[M["per_run"][r]["baseline"]["by_d"][g]["floor"] for g in groups] for r in runs]) * 100
    ax.plot(x, fl.mean(0), ":", color="tab:blue", label="noise floor")
    share = np.array([[M["per_run"][r]["baseline"]["by_d"][g]["scatter_share"] for g in groups]
                      for r in runs]).mean(0) * 100
    ax.set_xticks(x, [f"d = {g}\n({s_:.0f} % of scatter)" for g, s_ in zip(groups, share)], fontsize=8)
    ax.set_xlabel("ring difference d (0 = straight across; large d = very oblique, short stacks)")
    ax.set_ylabel("shape error, mean of 10 test runs (%)")
    ax.set_ylim(bottom=0)
    ax.set_title("Where along the obliqueness axis do the errors sit?", fontsize=10)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(RES / "fig03_error_by_ring_difference.png")
    plt.close(fig)


def fig_recon():
    f = RES / "recon_metrics.json"
    if not f.exists():
        print("no recon_metrics.json; skipping fig7")
        return
    R = json.loads(f.read_text())
    Z = np.load(RES / "recon_metrics_slices.npz")
    runs = list(R["per_run"])
    arms = [a for a in ["none"] + [f"k{k}" for k in KS] if f"{a}.rel_rms" in R["summary"]]
    ks_avail = [a for a in arms if a != "none"]
    best = min(ks_avail, key=lambda a: R["summary"][f"{a}.rel_rms"]["mean"])
    show = ["none"] + (["k1"] if "k1" in ks_avail and best != "k1" else []) + [best, "oracle"]
    run = runs[0]
    ref = Z[f"{run}__oracle"]
    mask = Z[f"{run}__mask"].astype(bool)
    vmax = np.percentile(ref[mask], 99.5)
    dmax = np.percentile(np.abs(Z[f"{run}__none"] - ref)[mask], 99)
    fig, axes = plt.subplots(2, len(show), figsize=(3.2 * len(show), 6.4), squeeze=False)
    label = {"none": "no scatter correction", "oracle": "oracle (true scatter)"}
    for j, a in enumerate(show):
        img = Z[f"{run}__{a}"]
        e = R["per_run"][run][a]
        im = axes[0, j].imshow(img, cmap="gray_r", vmin=0, vmax=vmax, origin="lower")
        t = label.get(a, f"network, k = {a[1:]}" + (" (best)" if a == best else ""))
        axes[0, j].set_title(t + (f"\nbias {e['bias']*100:+.1f} %, RMS {e['rel_rms']*100:.1f} %"
                                  if a != "oracle" else "\nreference"), fontsize=9)
        if a != "oracle":
            dm = axes[1, j].imshow(np.where(mask, img - ref, np.nan), cmap="RdBu_r",
                                   vmin=-dmax, vmax=dmax, origin="lower")
            axes[1, j].set_title("minus oracle (inside object)", fontsize=9)
        else:
            axes[1, j].axis("off")
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes[0, :], fraction=0.015).set_label("activity (arbitrary units)")
    fig.colorbar(dm, ax=axes[1, :], fraction=0.015).set_label("difference (same units)")
    fig.suptitle(f"Reconstructed images, test run {run}, transverse slice z = {int(Z[f'{run}__z'])} mm",
                 fontsize=10.5)
    fig.savefig(RES / "fig09_recon_slices.png", bbox_inches="tight")
    plt.close(fig)

    # bars over all runs
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, ttl in zip(axes, ["bias", "rel_rms"],
                            ["mean bias inside the object vs oracle (%)",
                             "relative RMS difference vs oracle (%)"]):
        v = np.array([[R["per_run"][r][a][key] for a in arms] for r in runs]) * 100
        cols = ["0.55"] + [COL[int(a[1:])] for a in arms[1:]]
        ax.bar(range(len(arms)), v.mean(0), yerr=v.std(0, ddof=1), color=cols, capsize=4)
        for i in range(len(arms)):
            ax.plot(np.full(len(runs), i) + np.linspace(-0.2, 0.2, len(runs)), v[:, i], ".",
                    color="k", ms=3)
        ax.set_xticks(range(len(arms)), ["none" if a == "none" else f"k={a[1:]}" for a in arms])
        ax.set_title(ttl, fontsize=10)
        ax.axhline(0, color="k", lw=0.8)
    axes[0].set_ylabel("%  (bars: mean ± SD; dots: each test run)")
    fig.tight_layout()
    fig.savefig(RES / "fig10_recon_metrics.png")
    plt.close(fig)


def fig_sss(M):
    """Side check: networks vs physics-based single-scatter simulation, on the runs that have SSS."""
    rp = RES / "recon_metrics.json"
    sub = [r for r in M["test_runs"] if "sss" in M["per_run"][r]]
    if not sub or not rp.exists():
        return
    R = json.loads(rp.read_text())
    arms = ["ref"] + [f"k{k}" for k in KS] + ["sss"]
    cols = ["0.55"] + [COL[k] for k in KS] + ["#333333"]
    panels = [("sinogram shape error (%)", lambda r, a: M["per_run"][r]["baseline" if a == "ref" else a]["agg8"]["err"], "baseline"),
              ("sinogram plane-total error (%)", lambda r, a: M["per_run"][r]["baseline" if a == "ref" else a]["axial"]["err"], "baseline"),
              ("image bias vs oracle (%)", lambda r, a: R["per_run"][r]["none" if a == "ref" else a]["bias"], "none"),
              ("image RMS difference vs oracle (%)", lambda r, a: R["per_run"][r]["none" if a == "ref" else a]["rel_rms"], "none")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, (ttl, get, refname) in zip(axes, panels):
        v = np.array([[get(r, a) for a in arms] for r in sub]) * 100
        ax.bar(range(len(arms)), v.mean(0), color=cols)
        for i in range(len(arms)):
            ax.plot(np.full(len(sub), i) + np.linspace(-0.2, 0.2, len(sub)), v[:, i], ".", color="k", ms=4)
        ax.set_xticks(range(len(arms)), [refname] + [f"k{k}" for k in KS] + ["SSS"],
                      rotation=45, fontsize=8.5)
        ax.set_title(ttl, fontsize=9.5)
        ax.axhline(0, color="k", lw=0.8)
    which = "all" if len(sub) == len(M["test_runs"]) else ", ".join(sub)
    fig.suptitle(f"Side check on {len(sub)} test runs ({which}): "
                 "networks vs single-scatter simulation (SSS).  Bars: mean; dots: each run.", fontsize=10)
    fig.tight_layout()
    fig.savefig(RES / "fig11_sss_side_check.png")
    plt.close(fig)


def fig_noise_copy():
    """Same-target vs independent-half-target scores: does the ranking survive?"""
    ps = RES / "metrics_split.json"
    if not ps.exists():
        return
    S = json.loads((RES / "metrics.json").read_text())["summary"]
    T = json.loads(ps.read_text())["summary"]
    names = ["baseline"] + [f"k{k}" for k in KS]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, ttl in zip(axes, ["agg8", "axial"], ["shape error (%)", "plane-total error (%)"]):
        for off, D, lab, hatch in [(-0.2, S, "target = the same noisy scatter the input contains", None),
                                   (0.2, T, "target = an independent half (no shared noise)", "//")]:
            ax.bar(x + off, [D[n][f"{key}.err"]["mean"] * 100 for n in names], 0.4,
                   color=["0.55"] + [COL[k] for k in KS], hatch=hatch, edgecolor="white", label=lab)
        ax.axhline(S["k1"][f"{key}.floor"]["mean"] * 100, color="tab:blue", ls="--", lw=1,
                   label="noise floor (same target)")
        ax.set_xticks(x, names)
        ax.set_title(ttl + ", mean over 10 test runs", fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.savefig(RES / "fig08_noise_copy_check.png")
    plt.close(fig)


def fig_scatter_fraction(M):
    """Predicted vs true scatter fraction per test run: does the network get each scan's level right?"""
    runs = M["test_runs"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sf, cnt = [], []
    for r in runs:
        e = M["per_run"][r]
        tot = e["scatter_total"] + e["trues_total"]
        sf.append(e["scatter_total"] / tot)
        cnt.append(tot)
    sf, cnt = np.array(sf) * 100, np.array(cnt)
    ax = axes[0]
    for k in KS:
        ratio = np.array([M["per_run"][r][f"k{k}"]["axial"]["total_ratio"] for r in runs])
        ax.scatter(sf, sf * ratio, s=18 + 60 * np.sqrt(cnt / cnt.max()), color=COL[k], alpha=0.8,
                   label=f"k={k}", edgecolor="white", lw=0.5)
    lo, hi = 5, 40
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="perfect")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("true scatter fraction of the scan (%)")
    ax.set_ylabel("scatter fraction the network predicts (%)")
    ax.set_title("Each dot is one test run (bigger = more counts)", fontsize=9.5)
    ax.legend(fontsize=8, loc="upper left")
    ax = axes[1]
    for k in KS:
        ratio = np.array([M["per_run"][r][f"k{k}"]["axial"]["total_ratio"] for r in runs])
        ax.scatter(cnt / 1e6, ratio, color=COL[k], s=22, alpha=0.8, label=f"k={k}")
    ax.axhline(1, color="k", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("total counts in the scan (millions, log scale)")
    ax.set_ylabel("predicted / true total scatter")
    ax.set_title("Over-prediction grows as the scan gets weaker", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(RES / "fig04_scatter_fraction.png")
    plt.close(fig)


def main():
    global KS
    M = json.loads((RES / "metrics.json").read_text())
    KS = sorted(v["k"] for m, v in M["models"].items() if m == f"k{v['k']}")
    split = json.loads((RUNS / "split.json").read_text())
    cfg = mpw.load_config(Path(split["test"][0]) / "config.json")
    geom = build_geometry(cfg)
    run = M["test_runs"][0]
    fig_error_vs_k(M)
    fig_loss_curves()
    fig_plane(M, geom, run)
    fig_axial(M, geom, run)
    fig_by_d(M)
    fig_recon()
    fig_sss(M)
    fig_noise_copy()
    fig_scatter_fraction(M)
    print("figures written to", RES)


if __name__ == "__main__":
    main()
