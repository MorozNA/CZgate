from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
data = here / "v2" if (here / "v2").is_dir() else here

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm",
                     "axes.linewidth": 1, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "axes.labelsize": 11})
fig, ax = plt.subplots(figsize=(3.2, 2.4), constrained_layout=True)

v, initial, numerical, gibbs = np.loadtxt(data / "fig5_main_histogram_T1.txt", unpack=True)
gray, red = "#CCCCCC", "#E41A1C"
ax.bar(v, initial, width=0.85, color=gray, alpha=0.8)
ax.plot(v, initial, color=gray, lw=1, zorder=1.1)
ax.bar(v, numerical, width=0.85, color=red, alpha=0.5, zorder=3)
ax.plot(v, numerical, color=red, lw=1, alpha=0.9, zorder=1.3)
ax.plot(v, gibbs, "--", color=red, lw=1, alpha=0.9, zorder=1.4)
ax.set(xlabel=r"$v_z$", ylabel=r"$P$ $(v_z)$", xlim=(-1, 31), ylim=(0, None))
ax.tick_params(direction="in", top=True, right=True, length=6)
ax.grid(ls=":", lw=0.6, alpha=0.45)

# Temperatures in microkelvin, rounded as in the manuscript (see README.md).
inset = ax.inset_axes([0.29, 0.32, 0.65, 0.60])
for N, T, color in [(0, 1.0, gray), (50, 1.2, "#969696"),
                    (100, 1.7, "#4D4D4D"), (200, 3.4, red)]:
    v, numerical, gibbs = np.loadtxt(data / f"fig5_inset_T1_iter{N}.txt", unpack=True)
    inset.semilogy(v, numerical, color=color, lw=0.9,
                   label=rf"$T_{{{N}}}={T:.1f}\,\mu\mathrm{{K}}$")
    inset.semilogy(v, gibbs, "--", color=color, lw=0.9)

inset.set(xlim=(0, 81), ylim=(1e-4, 1e-1))
inset.set_xlabel(r"$v_z$", fontsize=6, labelpad=1)
inset.set_ylabel(r"$P$ $(v_z)$", fontsize=6, labelpad=2)
inset.tick_params(direction="in", which="both", labelsize=5, length=3, pad=2)
inset.tick_params(which="minor", length=1.5)
inset.grid(ls=":", lw=0.4, alpha=0.4)
for spine in inset.spines.values():
    spine.set_linewidth(0.6)
inset.legend(loc="upper right", bbox_to_anchor=(0.98, 0.97), fontsize=6,
             frameon=False, handlelength=1.6, handletextpad=0.4, borderaxespad=0.2)

fig.savefig(here / "figures/fig5_zenodo.pdf", bbox_inches="tight")
fig.savefig(here / "figures/fig5_zenodo.png", bbox_inches="tight", dpi=300)
plt.show()
