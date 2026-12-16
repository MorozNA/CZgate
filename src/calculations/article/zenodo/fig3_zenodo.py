from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
data = here / "v2" if (here / "v2").is_dir() else here
N, f1, f3, f5 = np.loadtxt(data / "fig3_data.txt")[:5].T

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm",
                     "axes.linewidth": 1, "axes.labelsize": 10,
                     "xtick.labelsize": 9, "ytick.labelsize": 9})
fig, ax = plt.subplots(figsize=(3.4, 2.4), constrained_layout=True)

for T, f, color, marker in [(1, f1, "tab:blue", "o"),
                            (3, f3, "tab:green", "^"),
                            (5, f5, "tab:red", "s")]:
    ax.plot(N, f, marker, color=color, ms=5, mew=0.8, mfc="white", alpha=0.9,
            label=rf"$T = {T}~\mu\mathrm{{K}}$")
    slope, intercept = np.polyfit(N, f, 1)
    ax.plot(N, slope * N + intercept, "--", color=color, lw=1, zorder=3)
    ax.hlines(f[0], N[0], N[-1], colors=color, linestyles=":", lw=0.85,
              alpha=0.85, zorder=0)

ax.set(xlabel=r"$N$", ylabel=r"$f_N = F_N / F_{N-1}$",
       xlim=(0.9, 5.1), xticks=N, ylim=(0.99796, 1.00004), yticks=[0.998, 0.999, 1])
ax.grid(ls=":", lw=0.6, alpha=0.8)
ax.tick_params(direction="in", top=True, right=True)
ax.legend(loc="lower left", bbox_to_anchor=(0.07, 0.04), fontsize=9)

fig.savefig(here / "figures/fig3_zenodo.pdf", bbox_inches="tight")
fig.savefig(here / "figures/fig3_zenodo.png", bbox_inches="tight", dpi=300)
plt.show()
