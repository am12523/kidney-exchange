"""Draw figures/results.png from the tables that summarize.py writes."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GREY, INK = "#257de0", "#e0601c", "#8a857a", "#1b1b1b"
plt.rcParams.update({
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c9c4b8",
    "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "text.color": INK,
    "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY, "figure.dpi": 160,
})


def runtime(ax):
    d = pd.read_csv(ROOT / "results" / "formulations.csv").dropna(subset="median_sec")
    for model, color in (("edge", ORANGE), ("cycle", BLUE)):
        for cap, style in ((2, "--"), (3, "-")):
            s = d[(d.model == model) & (d.cap == cap)]
            ax.plot(s.pool_size, s.median_sec, style, color=color, marker="o", ms=5, lw=2)
            x, y = s.pool_size.iloc[-1], s.median_sec.iloc[-1]
            offset, side = ((-8, 7), "right") if (model, cap) == ("edge", 3) else ((8, -3), "left")
            ax.annotate(f"{model}, cap {cap}", (x, y), xytext=offset, textcoords="offset points", ha=side, fontsize=10)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([16, 32, 64, 128, 256, 512], [16, 32, 64, 128, 256, 512])
    ax.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    ax.set_xlim(14, 1500)
    ax.minorticks_off()
    ax.grid(axis="y", color="#ece8de")
    ax.set_title("Median solve time (seconds)")
    ax.set_xlabel("patient-donor pairs in the pool")


def cap_cost(ax):
    d = pd.read_csv(ROOT / "results" / "cycle_cap.csv", index_col="pool_size")
    x = range(len(d))
    for shift, cap, color in ((-0.2, 2, "#bdb7a9"), (0.2, 3, INK)):
        lost = 100 * (1 - d[f"cap{cap}"] / d.uncapped)
        ax.bar([k + shift for k in x], lost, 0.36, color=color, label=f"cap of {cap}")
        for k, v in zip(x, lost):
            ax.text(k + shift, v + 0.4, f"{v:.0f}%" if v >= 1 else "<1%", ha="center", fontsize=9.5)
    ax.set_xticks(list(x), d.index)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Transplants lost compared with no cap")
    ax.set_xlabel("patient-donor pairs in the pool")
    ax.legend(frameon=False, loc="upper right")


fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"wspace": 0.12})
runtime(axes[0])
cap_cost(axes[1])
fig.savefig(ROOT / "figures" / "results.png", bbox_inches="tight", facecolor="white")
