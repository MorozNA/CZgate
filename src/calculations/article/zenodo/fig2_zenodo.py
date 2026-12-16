from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
data = here / "v2" if (here / "v2").is_dir() else here

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm",
                     "axes.linewidth": 1, "axes.labelsize": 10,
                     "xtick.labelsize": 9, "ytick.labelsize": 9})
fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.4), sharey=True)

for ax, panel in zip(axes, "ab"):
    # The five columns after N are already infidelities.
    N, full, alg, hybrid, fixed, independent = np.loadtxt(
        data / f"fig2_panel_{panel}.txt", unpack=True)

    ax.plot(N, full, color="magenta", label="exact", zorder=6,
            lw=0.9 if panel == "a" else 0.85, alpha=0.7 if panel == "a" else 0.8)
    ax.plot(N, alg, color="#08306b", label=r"$(3.13)$", zorder=5,
            lw=0.9 if panel == "a" else 1.2, alpha=0.95 if panel == "a" else 1)
    ax.plot(N, hybrid, "--", color="#174f7e", lw=0.9, label=r"$(3.17)$",
            alpha=0.9 if panel == "a" else 1, zorder=4)
    ax.plot(N, fixed, "-.", color="#5287a6", lw=0.9, label=r"$(3.18)$", zorder=3)
    ax.plot(N, independent, ":", color="0.45", lw=0.9, label=r"$1-F_1^N$")

    ax.set(xlabel=r"$N$", xlim=(-1, 31), xticks=[0, 10, 20, 30],
           ylim=(-0.0015, 0.0415), yticks=[0, 0.01, 0.02, 0.03, 0.04])
    ax.text(0.06, 0.96, f"({panel})", transform=ax.transAxes, va="top")
    ax.tick_params(direction="in", top=True, right=True)
    ax.grid(ls=":", lw=0.5, alpha=0.35)

axes[0].set_ylabel(r"$1-F_N$", labelpad=6)
legend = axes[1].legend(*axes[0].get_legend_handles_labels(), loc="upper right",
                        bbox_to_anchor=(0.68, 0.9), frameon=False, fontsize=8.5,
                        handlelength=1.3, borderpad=0.3)
legend.get_texts()[0].set(family="cmr10", size=8.3)
legend.get_lines()[2].set_dashes([3.3, 1.4])
legend.get_lines()[3].set_dashes([4.15, 1.4, 1.4, 1.4])

fig.savefig(here / "figures/fig2_zenodo.pdf", bbox_inches="tight")
fig.savefig(here / "figures/fig2_zenodo.png", bbox_inches="tight", dpi=300)
plt.show()
