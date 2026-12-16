from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

here = Path(__file__).resolve().parent
data = here / "v2" if (here / "v2").is_dir() else here

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm",
                     "axes.linewidth": 1, "axes.labelsize": 10,
                     "xtick.labelsize": 9, "ytick.labelsize": 9})
fig, ax = plt.subplots(figsize=(3.4, 2.4), constrained_layout=True)

# Positions of the labels 1, 30 and 50 as fractions of the time range.
samples = []
for T, color, positions in [(1, "tab:blue", (0.525, 0.71, 0.75)),
                             (5, "tab:red",  (0.600, 0.79, 0.75))]:
    for N, pos, alpha in zip((1, 30, 50), positions, (1, 0.88, 0.73)):
        t, f = np.loadtxt(data / f"fig4_T{T}uK_N{N}.txt", unpack=True)
        ax.plot(t, f, color=color, lw=0.9, alpha=alpha)
        i = np.argmin(abs(t - (t[0] + pos * (t[-1] - t[0]))))
        ax.text(t[i], f[i], str(N), color=color, family="cmr10", fontsize=8,
                ha="center", va="center", bbox=dict(fc="white", ec="none", pad=0.8))

    # The letter N in the legend stands for the numbers printed on the curves.
    samples.append(Line2D([], [], color=color, lw=0.9, dashes=[6, 7, 6, 1],
                          marker=r"$\mathrm{N}$", ms=5, mew=0,
                          label=rf"$T = {T}~\mu\mathrm{{K}}$"))

ax.set(xlabel=r"$2\tau$ (ns)", ylabel=r"$f_N$", ylim=(0.978, 1.002),
       yticks=[0.98, 0.99, 1.00])
ax.margins(x=0.03)
ax.grid(ls=":", lw=0.6, alpha=0.8)
ax.tick_params(direction="in", top=True, right=True)
ax.legend(handles=samples, loc="lower left", bbox_to_anchor=(0.18, 0.008),
          fontsize=8.5, framealpha=1)

fig.savefig(here / "figures/fig4_zenodo.pdf", bbox_inches="tight")
fig.savefig(here / "figures/fig4_zenodo.png", bbox_inches="tight", dpi=300)
plt.show()
