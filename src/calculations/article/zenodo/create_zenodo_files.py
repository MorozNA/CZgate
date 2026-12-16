"""Export the 14 data tables for Figs. 2–5"""
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
out = here / "v2"
out.mkdir(exist_ok=True)


def data(fig):
    return here.parent / f"fig{fig}" / "data/tau/w1.5"


def save(name, header, x, *ys, xfmt="%d"):
    table = np.column_stack((x, *ys))
    np.savetxt(out / name, table, header=header, fmt=[xfmt] + ["%.12e"] * len(ys))


# Fig. 2 — infidelity for both panels
for panel in ("a", "b"):
    folder = data(2) / f"data_{panel}"
    full = np.loadtxt(folder / "fidelity_full.txt")
    alg = np.loadtxt(folder / "fidelity_alg_pulse_1.txt")
    hybrid = np.loadtxt(folder / "fidelity_hybrid_pulse_1.txt")
    fixed = np.loadtxt(folder / "fidelity_alg_pulse_0.txt")
    N = np.arange(1, len(full) + 1)
    save(f"fig2_panel_{panel}.txt", "N 1-F_full 1-F_alg 1-F_hybrid 1-F_no_motion 1-F1^N",
         N, 1 - full, 1 - alg, 1 - hybrid, 1 - fixed, 1 - full[0] ** N)


# Fig. 3 — per-gate fidelity, with F_0 = 1
def per_gate(T):
    F = np.loadtxt(data(3) / f"fidelity_{T}.txt")
    return F / np.r_[1.0, F[:-1]]


f1 = per_gate(1)
save("fig3_data.txt", "N f_T1uK f_T3uK f_T5uK",
     np.arange(1, len(f1) + 1), f1, per_gate(3), per_gate(5))


# Fig. 4 — duration of the last gate in ns and its fidelity
for T, n in [(1, 50), (5, 200)]:
    folder = data(4) / f"T{T}/n{n}/om_2.4_15"
    for N in (1, 30, 50):
        tau = np.loadtxt(folder / f"taus_{N}.txt")
        F = np.loadtxt(folder / f"fidelities_{N}.txt")
        previous = np.loadtxt(folder / f"fidelity_before_{N}.txt")
        save(f"fig4_T{T}uK_N{N}.txt", f"2tau_ns f_N  (T={T}uK, N={N})",
             2 * tau * 1e9, F / previous, xfmt="%.12e")


# Fig. 5 — Gibbs references from the mean energy, as in plot_fig5.py
folder = data(5) / "T1/n250"
P = np.loadtxt(folder / "dm_diags_T1.txt")
n_avg = np.loadtxt(folder / "n_avg_T1.txt")
v = np.arange(P.shape[1])
hbar, kB = 1.05457159682e-34, 1.380649e-23
spacing = hbar * 2 * np.pi * 7158 / kB  # kelvin


def gibbs(T):
    weights = np.exp(-spacing * v / T)
    return weights / weights.sum()


# Add the initial state so that row N corresponds to N gates.
T = np.r_[1e-6, spacing * (n_avg + 0.5)]
P = np.vstack((gibbs(T[0]), P))

save("fig5_main_histogram_T1.txt", "vz_index P_T0 P_num_iter200 P_fit_Titer200",
     v[:32], P[0, :32], P[200, :32], gibbs(T[200])[:32])

for N in (0, 50, 100, 200):
    save(f"fig5_inset_T1_iter{N}.txt", f"vz_index P_num_iter{N} P_fit_iter{N}",
         v[:82], P[N, :82], gibbs(T[N])[:82])

print("Saved 14 tables in", out)
