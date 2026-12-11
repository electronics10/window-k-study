"""seed_figure.py -- how much does training luck move the result? (two trainings per k)

    pixi run python seed_figure.py

Reads results/metrics.json (best epoch, same-noise target, models kN and kN_seed1) and
writes results/fig12_two_trainings.png plus results/seed_summary.json:
  left:   shape error per training, and the average of the two trainings, against k
  middle: paired change in shape error vs k = 1 (average of the two k = 1 trainings)
  right:  predicted / true total scatter, training 1 vs training 2, every scan and k
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_figures import RES, KS, COL  # noqa: F401  (also applies the shared rcParams)


def main():
    M = json.loads((RES / "metrics.json").read_text())
    runs, P = M["test_runs"], M["per_run"]

    def err(m):
        return np.array([P[r][m]["agg8"]["err"] for r in runs]) * 100

    def ratio(m):
        return np.array([P[r][m]["axial"]["total_ratio"] for r in runs])

    e = {k: (err(f"k{k}"), err(f"k{k}_seed1")) for k in KS}
    base = (e[1][0] + e[1][1]) / 2
    summ = {}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.05]})

    ax = axes[0]
    for k in KS:
        a, b = e[k][0].mean(), e[k][1].mean()
        ax.plot([k, k], [a, b], color=COL[k], lw=2, alpha=0.6)
        ax.plot(k, a, "o", color=COL[k], ms=8, mec="white", mew=1.5)
        ax.plot(k, b, "s", color="white", mec=COL[k], mew=2, ms=8)
    avg = [(e[k][0].mean() + e[k][1].mean()) / 2 for k in KS]
    ax.plot(KS, avg, "-", color="k", lw=1.5, zorder=0)
    ax.axhline(base.mean(), color="0.5", ls="--", lw=1)
    ax.text(5.2, base.mean() + 0.05, "level of k = 1", color="0.35", fontsize=8.5, ha="center", va="bottom")
    ax.plot([], [], "o", color="0.4", ms=8, label="training 1")
    ax.plot([], [], "s", color="white", mec="0.4", mew=2, ms=8, label="training 2")
    ax.plot([], [], "-", color="k", lw=1.5, label="average of the two")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.set_xticks(KS)
    ax.set_xlim(0.3, 9.7)
    ax.set_xlabel("window k")
    ax.set_ylabel("shape error, mean over 10 scans (%)")
    ax.set_title("Two trainings of each network", fontsize=10)

    ax = axes[1]
    for k in KS[1:]:
        for j, (mk, off) in enumerate((("o", -0.25), ("s", 0.25))):
            d = e[k][j] - base
            se = d.std(ddof=1) / np.sqrt(len(d))
            kw = dict(color=COL[k], ms=8, mew=2) if mk == "o" else dict(color="white", mec=COL[k], ms=8, mew=2)
            ax.errorbar(k + off, d.mean(), yerr=se, fmt=mk, ecolor=COL[k], elinewidth=1.5, capsize=3, **kw)
            ax.text(k + off, d.mean() - se - 0.15, f"{int((d < 0).sum())}/10", ha="center", va="top",
                    fontsize=7.5, color="0.3")
            summ[f"k{k}_t{j+1}"] = {"mean_change": float(d.mean()), "se": float(se), "wins": int((d < 0).sum())}
        d = (e[k][0] + e[k][1]) / 2 - base
        summ[f"k{k}_avg"] = {"mean_change": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d))),
                             "wins": int((d < 0).sum())}
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylim(-3.4, 2.4)
    ax.set_xticks(KS[1:])
    ax.set_xlim(2, 10)
    ax.set_xlabel("window k  (circle: training 1, square: training 2)")
    ax.set_ylabel("change in shape error vs k = 1 (points)")
    ax.set_title("Gain over k = 1 (below 0 = better)\nerror bar: ± 1 standard error; label: scans better",
                 fontsize=10)

    ax = axes[2]
    for k in KS:
        a, b = ratio(f"k{k}"), ratio(f"k{k}_seed1")
        ax.plot(a, b, "o", color=COL[k], ms=7, mec="white", mew=1, label=f"k = {k}")
        summ[f"k{k}_ratio_corr"] = float(np.corrcoef(a, b)[0, 1])
    lim = [0.7, 3.0]
    ax.plot(lim, lim, color="0.5", lw=1, ls="--")
    ax.axhline(1, color="0.7", lw=0.8)
    ax.axvline(1, color="0.7", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [0.8, 1, 1.5, 2, 3]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("predicted / true total scatter, training 1")
    ax.set_ylabel("predicted / true total scatter, training 2")
    ax.set_title("The level error repeats in both trainings\n(each dot: one scan, one k)", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(RES / "fig12_two_trainings.png")
    plt.close(fig)
    summ["per_training_mean"] = {f"k{k}": [float(e[k][0].mean()), float(e[k][1].mean())] for k in KS}
    (RES / "seed_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
