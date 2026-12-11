"""concept_figures.py -- explanatory (non-result) figures for the report.

    pixi run python concept_figures.py

figA: a PET ring, one true coincidence and one scattered coincidence (schematic).
figB: one real measured sinogram plane = trues + scatter (test run data).
figC: what the window k means (schematic of the network input).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Polygon

import mcgpu_pet_wrapper as mpw
from scatter_ml.representation import build_geometry

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
plt.rcParams.update({"figure.dpi": 130, "font.size": 10})


def figA():
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, scattered in zip(axes, [False, True]):
        ax.set_aspect("equal"); ax.axis("off")
        th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        for t in th:
            ax.add_patch(Polygon(_det(t), closed=True, fc="#cfd8e3", ec="#6b7b8c", lw=0.6))
        ax.add_patch(Circle((0.05, -0.05), 0.42, fc="#fde9d9", ec="#e6a57e", lw=1.2))
        ax.text(0.05, -0.38, "patient", ha="center", fontsize=9, color="#b0643a")
        src = np.array([-0.12, 0.08])
        ax.plot(*src, "*", ms=16, color="crimson", zorder=5)
        ax.annotate("positron annihilation\n(where the tracer is)", src, (-0.95, 0.62),
                    fontsize=8.5, arrowprops=dict(arrowstyle="->", color="0.3"))
        d = np.array([np.cos(0.5), np.sin(0.5)])
        p1 = src + d * _hit(src, d)
        if not scattered:
            p2 = src - d * _hit(src, -d)
            _photon(ax, src, p1); _photon(ax, src, p2)
            ax.plot(*zip(p1, p2), color="seagreen", lw=1.2, ls="--", zorder=2)
            ax.set_title("TRUE coincidence\nthe line between the two hits passes through the source",
                         fontsize=10)
        else:
            sp = src - d * 0.3                      # scatter point inside the body
            d2 = np.array([np.cos(3.9 + 0.9), np.sin(3.9 + 0.9)])
            p2 = sp + d2 * _hit(sp, d2)
            _photon(ax, src, p1); _photon(ax, src, sp); _photon(ax, sp, p2)
            ax.plot(*sp, "o", ms=7, color="orange", zorder=6)
            ax.annotate("photon bounces\n(Compton scatter)", sp, (0.15, -0.75), fontsize=8.5,
                        arrowprops=dict(arrowstyle="->", color="0.3"))
            ax.plot(*zip(p1, p2), color="purple", lw=1.4, ls="--", zorder=2)
            ax.set_title("SCATTERED coincidence\nthe recorded line misses the source: wrong information",
                         fontsize=10)
        ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25)
    fig.tight_layout()
    fig.savefig(RES / "figA_true_vs_scatter.png")
    plt.close(fig)


def _det(t, r0=1.0, r1=1.12, w=0.06):
    c, s = np.cos(t), np.sin(t)
    n = np.array([-s, c])
    a, b = np.array([c, s]) * r0, np.array([c, s]) * r1
    return [a - n * w, a + n * w, b + n * w, b - n * w]


def _hit(p, d, r=1.0):
    b = 2 * p @ d; c = p @ p - r * r
    return (-b + np.sqrt(b * b - 4 * c)) / 2


def _photon(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color="0.15",
                                 lw=1.4, zorder=4))


def figB():
    split = json.loads((HERE / "runs/split.json").read_text())
    run = Path(split["test"][0])
    cfg = mpw.load_config(run / "config.json")
    g = build_geometry(cfg)
    seg = g.segments[0]
    m = int(seg[len(seg) // 2])
    t = np.load(HERE / "cache_merged" / run.name / "trues_merged.npy", mmap_mode="r")[m].astype(float)
    s = np.load(HERE / "cache_merged" / run.name / "scatter_merged.npy", mmap_mode="r")[m].astype(float)
    p = t + s
    vmax = np.percentile(p, 99.7)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1], "wspace": 0.55})
    for ax, img, ttl in zip(axes[:3], [p, t, s], [
            f"MEASURED (prompts)\n{int(p.sum()):,} counts", f"= TRUES (useful)\n{int(t.sum()):,} counts",
            f"+ SCATTER (blur to remove)\n{int(s.sum()):,} counts ({100*s.sum()/p.sum():.0f} %)"]):
        im = ax.imshow(img, aspect="auto", cmap="inferno", vmin=0, vmax=vmax)
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("radial bin")
    axes[0].set_ylabel("angular bin (direction of the line)")
    cb = fig.colorbar(im, ax=axes[2], fraction=0.046)
    cb.set_label("counts per bin (first 3 panels share this scale)")
    im4 = axes[3].imshow(s, aspect="auto", cmap="viridis", vmin=0, vmax=np.percentile(s, 99.7))
    axes[3].set_title("SCATTER again, own colour scale\nsmooth, wide, extends past the body", fontsize=10)
    axes[3].set_xlabel("radial bin")
    fig.colorbar(im4, ax=axes[3], fraction=0.046).set_label("counts per bin")
    fig.suptitle(f"One sinogram plane (simulated run {run.name}). The simulation tells us which counts "
                 "are scatter; a real scanner does not.", fontsize=10.5, y=1.04)
    fig.savefig(RES / "figB_sinogram_trues_scatter.png", bbox_inches="tight")
    plt.close(fig)


def figC():
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.axis("off"); ax.set_xlim(-0.5, 13.5); ax.set_ylim(-2.7, 3.9)
    n, c = 11, 5
    windows = {1: "#1b9e77", 3: "#d95f02", 5: "#7570b3", 7: "#e7298a", 9: "#66a61e"}
    for i in range(n):
        x = i * 0.55
        fc = "#ffd166" if i == c else "#e9eef4"
        ax.add_patch(Polygon([[x, 0], [x + 0.35, 0.6], [x + 0.35, 2.8], [x, 2.2]], closed=True,
                             fc=fc, ec="#5c6b7a", lw=0.8))
    ax.text(c * 0.55 + 0.17, 2.95, "plane to predict", ha="center", fontsize=8.5, weight="bold")
    for j, (k, col) in enumerate(windows.items()):
        h = k // 2
        x0, x1 = (c - h) * 0.55 - 0.08, (c + h) * 0.55 + 0.43
        y = -0.3 - 0.36 * j
        ax.plot([x0, x1], [y, y], color=col, lw=3, solid_capstyle="butt")
        ax.text(x1 + 0.15, y, f"k = {k}", color=col, va="center", fontsize=9, weight="bold")
    ax.annotate("", (n * 0.55 - 0.1, -2.2), (0, -2.2),
                arrowprops=dict(arrowstyle="->", color="0.3"))
    ax.text(n * 0.55 / 2, -2.35, "axial position along the scanner (neighbouring sinogram planes)",
            ha="center", va="top", fontsize=8.5)
    ax.add_patch(plt.Rectangle((7.6, 0.6), 2.0, 1.6, fc="#dbe9f6", ec="#2b6cb0", lw=1.5))
    ax.text(8.6, 1.4, "2.5D U-Net\n(1.9 M numbers\nlearned)", ha="center", va="center", fontsize=9)
    ax.annotate("", (7.55, 1.4), (6.3, 1.4), arrowprops=dict(arrowstyle="-|>", lw=2, color="0.3"))
    ax.annotate("", (11.0, 1.4), (9.65, 1.4), arrowprops=dict(arrowstyle="-|>", lw=2, color="0.3"))
    ax.add_patch(Polygon([[11.1, 0.3], [11.45, 0.9], [11.45, 3.1], [11.1, 2.5]], closed=True,
                         fc="#c9a7e8", ec="#5c3d7a"))
    ax.text(11.9, 1.7, "predicted\nscatter\nfor that\nplane", fontsize=8.5, va="center")
    ax.text(0, 3.6, "The network looks at k measured planes (the centre one plus neighbours on each "
            "side) and predicts the scatter of the centre plane.", fontsize=9.5)
    fig.savefig(RES / "figC_window_k.png", bbox_inches="tight")
    plt.close(fig)


def figD():
    """Where the true events came from, for the 10 test phantoms (emission maps)."""
    import gzip
    split = json.loads((HERE / "runs/split.json").read_text())
    runs = [Path(r) for r in split["test"]]
    fig, axes = plt.subplots(2, len(runs), figsize=(2.0 * len(runs), 5.6),
                             gridspec_kw={"height_ratios": [1, 1.6]})
    for j, run in enumerate(runs):
        a = np.frombuffer(gzip.open(run / "image_Trues.raw.gz").read(), np.int32)
        a = a.reshape(149, 80, 80).astype(float)          # (z, y, x)
        s = np.load(HERE / "cache_merged" / run.name / "scatter_merged.npy", mmap_mode="r")
        sf = float(s.sum(dtype=np.float64)) / (float(s.sum(dtype=np.float64)) + a.sum())
        axes[0, j].imshow(a.sum(0), cmap="hot", origin="lower")
        axes[1, j].imshow(a.sum(1), cmap="hot", origin="lower", aspect="auto")
        axes[0, j].set_title(f"{run.name}\nscatter {100*sf:.0f} %", fontsize=8)
        for ax in axes[:, j]:
            ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].set_ylabel("seen from the end\n(80 x 80 mm)", fontsize=8)
    axes[1, 0].set_ylabel("seen from the side\n(149 mm long)", fontsize=8)
    fig.suptitle("The 10 test phantoms: random shapes (cylinders, ellipsoids) with random tracer "
                 "activity and tissue type. Brighter = more true events came from there.",
                 fontsize=9.5)
    fig.tight_layout()
    fig.savefig(RES / "figD_test_phantoms.png", bbox_inches="tight")
    plt.close(fig)


def figE():
    """Compton energy vs angle, and a real simulated energy spectrum with the window."""
    split = json.loads((HERE / "runs/split.json").read_text())
    run = Path(split["test"][0])
    cfg = mpw.load_config(run / "config.json")
    lo = cfg["mcgpu"]["energy_window_low_eV"] / 1e3
    hi = cfg["mcgpu"]["energy_window_high_eV"] / 1e3
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    th = np.linspace(0, 180, 361)
    e = 511.0 / (2 - np.cos(np.radians(th)))
    th_max = np.degrees(np.arccos(2 - 511.0 / lo))
    ax = axes[0]
    ax.plot(th, e, lw=2, color="k")
    ax.axhspan(lo, hi, color="tab:green", alpha=0.15, label=f"energy window {lo:.0f}-{hi:.0f} keV")
    ax.axvline(th_max, color="tab:red", ls="--")
    ax.text(th_max + 3, 480, f"bounces up to {th_max:.0f}°\nstill pass the window", color="tab:red",
            fontsize=9)
    ax.set_xlabel("scattering angle (degrees)")
    ax.set_ylabel("photon energy after the bounce (keV)")
    ax.set_title("Compton scattering: E' = 511 keV / (2 - cos θ)", fontsize=10)
    ax.set_xlim(0, 180); ax.set_ylim(150, 560); ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)

    d = np.loadtxt(run / "Energy_Sinogram_Spectrum.dat")
    E, n = d[:, 0], d[:, 1]
    inwin = (E >= lo) & (E <= hi)
    ax = axes[1]
    ax.fill_between(E, n, step="mid", color="0.6", label="all detected photons")
    ax.fill_between(E[inwin], n[inwin], step="mid", color="tab:green", alpha=0.6,
                    label=f"kept by the window ({100*n[inwin].sum()/n.sum():.0f} % of photons)")
    ax.set_xlabel("photon energy measured by the detector (keV)")
    ax.set_ylabel("number of photons per 1 keV")
    ax.set_title(f"Simulated energy spectrum, run {run.name}", fontsize=10)
    ax.annotate("511 keV peak, blurred by\nthe detector's 15 % energy\nresolution",
                (511, n[(E > 500) & (E < 520)].max()), (150, n.max() * 0.75), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", color="0.3"))
    ax.annotate("scattered photons\n(lost energy)", (300, n[(E > 295) & (E < 305)].mean()),
                (60, n.max() * 0.35), fontsize=8.5, arrowprops=dict(arrowstyle="->", color="0.3"))
    ax.set_xlim(0, 700); ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "figE_compton_energy.png")
    plt.close(fig)


if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    figA(); figB(); figC(); figD(); figE()
    print("concept figures written")
