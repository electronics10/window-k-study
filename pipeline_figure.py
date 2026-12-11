"""pipeline_figure.py -- Figure F: how the prototype is trained, and where each fault enters."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

RES = Path(__file__).resolve().parent / "results"
fig, ax = plt.subplots(figsize=(13, 6.2))
ax.set_xlim(0, 13); ax.set_ylim(-0.6, 6.2); ax.axis("off")


def box(x, y, w, h, text, fc="#f2f2f2", ec="0.3", fs=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(x1, y1, x2, y2, color="0.25", style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
                                 color=color, lw=1.4, linestyle=ls))


def note(x, y, num, text, w=2.9):
    ax.add_patch(FancyBboxPatch((x, y), w, 0.95, boxstyle="round,pad=0.04,rounding_size=0.1",
                                fc="#fde8e8", ec="#c0392b", lw=1.2))
    ax.text(x + 0.12, y + 0.475, num, ha="left", va="center", fontsize=13, color="#c0392b",
            fontweight="bold")
    ax.text(x + 0.5, y + 0.475, text, ha="left", va="center", fontsize=8.6)


# main row
Y = 3.1
box(0.2, Y, 2.0, 1.2, "simulated scan\nmeasured = trues + scatter\n(one of only 50 objects)")
box(2.7, Y, 1.7, 1.2, "cut a window\nof k planes")
box(4.9, Y, 2.0, 1.2, "divide by the\nwindow's own\nbrightness s")
box(7.4, Y, 1.9, 1.2, "U-Net\n(batch norm inside;\n16 planes per batch,\nall from one scan)", fc="#e8f0fb")
box(9.8, Y, 1.4, 1.2, "x s", fs=11)
box(11.5, Y, 1.35, 1.2, "predicted\nscatter", fc="#e9f7ef", bold=True)
for x1, x2 in [(2.2, 2.7), (4.4, 4.9), (6.9, 7.4), (9.3, 9.8), (11.2, 11.5)]:
    arrow(x1, Y + 0.6, x2, Y + 0.6)
# label row
box(4.9, 0.9, 2.0, 1.0, "'answer' = the same scan's\nsimulated scatter counts", fc="#fff6e0")
arrow(1.2, Y, 1.2, 1.4, color="#b9770e")
arrow(1.2, 1.4, 4.9, 1.4, color="#b9770e")
box(9.0, 0.9, 2.6, 1.0, "mean squared error\n-> nudge the weights", fc="#f2f2f2")
arrow(6.9, 1.4, 9.0, 1.4)
arrow(12.17, Y, 11.3, 1.9)
arrow(9.6, 1.9, 8.35, Y, color="0.5", ls="--")
ax.text(1.35, 2.25, "the answer's noise is\nalso inside the input", fontsize=8, color="#b9770e", ha="left")
# fault notes
note(0.15, 5.0, "1", "The level (scatter fraction) is a property\nof the whole object: only 50 examples.", w=3.5)
note(4.2, 5.0, "2", "Dividing by s hides how bright\nthe scan is: only the pattern is left.", w=3.4)
note(8.2, 5.0, "3", "Batch norm over one scan can wipe\nout scan-wide cues (hypothesis).", w=3.4)
note(1.5, 0.05, "4", "The answer shares the input's\nnoise: copying it is rewarded.", w=2.95)
for x1, x2, y2 in [(1.9, 1.2, Y + 1.2), (5.9, 5.9, Y + 1.2), (9.9, 8.35, Y + 1.2)]:
    arrow(x1, 5.0, x2, y2, color="#c0392b", style="-|>")
arrow(4.45, 0.75, 4.9, 1.05, color="#c0392b", style="-|>")
ax.text(6.5, -0.4, "Faults 1-3 push the predicted level towards the training average (Section 7.2).  "
        "Fault 4 makes the prediction grainy (Section 7.4).", ha="center", fontsize=9.5, style="italic")
fig.tight_layout()
fig.savefig(RES / "figF_training_and_faults.png", dpi=130)
print("ok")
