"""
Figures of the reconstruction with modes. Reads data/ and writes figures/*.png and figures/pdf/*.pdf.

Run:      python 3_figures.py      (after scripts 1 and 2; Firedrake is not needed)
"""
import sys
import numpy as np
sys.path.append("..")
from style import plt, new_figure, save, ORANGE, PURPLE, TEAL, AMBER     # noqa: E402


def read(name):
    return np.genfromtxt(f"data/{name}.csv", delimiter=",", names=True)


direct, modal, q1, q1_modal = read("direct_mixed"), read("modal_mixed"), read("direct_q1"), read("modal_q1")
load = 1.0e-7 * 10                                                   # resultant of the load, q L b [GN]
t = direct["t_over_T1"]

# ------------------------------------------------------------------ 1a. deflection of the tip
fig, ax = new_figure()
ax.plot(t, 1e3 * direct["tip_m"], color=ORANGE, label="Mixed, direct")
ax.plot(t, 1e3 * modal["tip_1"], "k--", lw=1.0, label="Mixed, 1 mode")
ax.plot(t, 1e3 * q1["tip_m"], color=PURPLE, label=r"$Q_1^3\Lambda^0$, direct")
ax.plot(t[::75], 1e3 * q1_modal["tip_10"][::75], color=TEAL, ls="none", marker="o", ms=4, label=r"$Q_1^3\Lambda^0$, 10 modes")
ax.set(xlabel=r"$t\,/\,T_1$", ylabel=r"$u_z$ at the tip [mm]", xlim=(0, 1.5))
save(fig, "modal1a_tip")

# ------------------------------------------------------------------ 1b. shear force at the support
fig, ax = new_figure()
ax.plot(t, direct["shear_GN"] / load, color=ORANGE, label="Direct")
for c, color, ls in ((1, "k", "--"), (3, PURPLE, "-."), (10, TEAL, ":")):
    ax.plot(t, modal[f"shear_{c}"] / load, color=color, ls=ls, lw=1.2 if c < 10 else 1.8, label=f"{c} mode" + "s" * (c > 1))
ax.set(xlabel=r"$t\,/\,T_1$", ylabel=r"Shear at the support, $V\,/\,(p_0Lb)$", xlim=(0, 1))
save(fig, "modal1b_shear")

# ------------------------------------------------------------------ 2a. error and number of modes
e = read("error_mixed")
fig, ax = new_figure()
for key, label, color, marker in (("shear", "Shear", ORANGE, "D"), ("moment", "Moment", PURPLE, "s"), ("tip", "Tip deflection", TEAL, "o")):
    ax.loglog(e["modes"], e[key], color=color, marker=marker, label=label)
ax.set(xlabel="Number of modes", ylabel="Difference with the direct solution (rms)", xticks=[1, 2, 3, 5, 10], ylim=(1e-5, 1))
ax.set_xticklabels(["1", "2", "3", "5", "10"]); ax.minorticks_off()
save(fig, "modal2a_error")

# ------------------------------------------------------------------ 2b. effective mass
m = read("mass_mixed")
beta = np.array([1.87510407, 4.69409113, 7.85475744, 10.99554073, 14.13716839, *(np.arange(6, 11) - 0.5) * np.pi])
beam = (2 * (np.cosh(beta) + np.cos(beta)) / (np.sinh(beta) + np.sin(beta)) / beta)**2
print("beam theory, accumulated [%]:", np.round(100 * np.cumsum(beam), 2))
fig, ax = new_figure()
ax.bar(m["modes"], 100 * m["mass"], color=TEAL, width=0.65, label="Each mode")
ax.plot(m["modes"], 100 * m["accumulated"], color=ORANGE, marker="D", label="Accumulated")
ax.plot(m["modes"], 100 * np.cumsum(beam), "k--", lw=0.9, label="Beam theory")
ax.set(xlabel="Mode", ylabel=r"Effective mass [\%]" if plt.rcParams["text.usetex"] else "Effective mass [%]", xticks=range(1, 11), ylim=(0, 105))
save(fig, "modal2b_mass")
