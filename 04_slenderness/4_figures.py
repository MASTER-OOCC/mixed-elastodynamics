"""
Figures of the influence of the slenderness. Reads data/ and writes figures/*.png and figures/pdf/*.pdf.

Run:      python 4_figures.py      (after scripts 0 to 3; Firedrake is not needed)
"""
import sys
import numpy as np
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import NullFormatter
sys.path.append("..")
from style import plt, new_figure, save, FIELD, ORANGE, PURPLE, TEAL, AMBER, RED     # noqa: E402

ref = np.genfromtxt("data/reference.csv", delimiter=",", names=True)
s = ref["slenderness"]
error, N, n = {}, {}, None
for name in ("mixed", "mixed_constant", "mixed_thickness", "q1", "q2", "solsh_b"):
    r = np.genfromtxt(f"data/{name}.csv", delimiter=",", names=True).reshape(s.size, -1)
    n, N[name] = r["n"][0], r["N"][0]
    error[name] = abs(r["omega"] / ref["omega"][:, None] - 1)        # rows: slenderness, columns: mesh


# ------------------------------------------------------------------ 1a, 1b. maps of the error
def error_map(name, file):
    levels = np.arange(-6, 4)
    fig, ax = new_figure()
    ax.grid(False)
    z = np.log10(error[name])
    norm = BoundaryNorm(levels, FIELD.N)
    ax.contourf(N[name], s, z, levels=levels, cmap=FIELD, norm=norm, extend="both")
    ax.contour(N[name], s, z, levels=levels, colors="k", linewidths=0.4, linestyles="-")
    ax.contour(N[name], s, z, levels=[np.log10(0.05)], colors="w", linewidths=2)
    ax.set(xscale="log", yscale="log", xlabel=r"Degrees of freedom, $N$", ylabel=r"Slenderness, $L/t_p$",
           xlim=(243, 9801))
    ax.xaxis.set_minor_formatter(NullFormatter())
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=FIELD), cax=fig.add_axes([0.25, 0.14, 0.67, 0.028]),
                       orientation="horizontal", ticks=levels[::3])
    bar.ax.set_xticklabels([rf"$10^{{{k}}}$" for k in levels[::3]])
    bar.ax.minorticks_off()
    bar.set_label(r"$|\omega_1-\omega_{1,h}|\,/\,\omega_1$")
    save(fig, file, legend=False)


error_map("q1", "slender1a_map_q1")
error_map("mixed", "slender1b_map_mixed")

# ------------------------------------------------------------------ 2a. error with 16 x 16 elements
fig, ax = new_figure()
for name, label, color, marker, ls in (
        ("q1", r"$Q_1^3\Lambda^0$", PURPLE, "s", "-"), ("mixed_constant", r"Mixed, $\tau_\sigma$ const.", RED, "v", "--"),
        ("mixed_thickness", r"Mixed, $\tau_\sigma\propto h_{\min}$", "0.35", "P", "--"),
        ("solsh_b", r"$Q_1^3E_7^0$ + ANS", AMBER, "o", "-"), ("q2", r"$Q_2^3\Lambda^0$", TEAL, "^", "-"),
        ("mixed", r"Mixed, $\tau_\sigma=0$", ORANGE, "D", "-")):
    ax.loglog(s, error[name][:, list(n).index(16)], color=color, marker=marker, ls=ls, ms=5, label=label,
              markeredgecolor="k" if color == AMBER else color, markeredgewidth=0.6)
ax.set(xlabel=r"Slenderness, $L/t_p$", ylabel=r"$|\omega_1-\omega_{1,h}|\,/\,\omega_1$", ylim=(1e-6, 1e3))
save(fig, "slender2a_error")

# ------------------------------------------------------------------ 2b. size of the model for an error of 5 %
fig, ax = new_figure()
for name, label, color, marker in (("q1", r"$Q_1^3\Lambda^0$", PURPLE, "s"), ("solsh_b", r"$Q_1^3E_7^0$ + ANS", AMBER, "o"),
                                   ("q2", r"$Q_2^3\Lambda^0$", TEAL, "^"), ("mixed", "Mixed", ORANGE, "D")):
    good = error[name] <= 0.05
    good = np.logical_and.accumulate(good[:, ::-1], axis=1)[:, ::-1]             # this mesh and all the finer ones
    found = good.any(axis=1)
    if name == "q2":
        found[-1] = False                                                        # round-off error, see README.md
    size = N[name][good.argmax(axis=1)]
    print(name, [(round(a, 1), int(k)) for a, k in zip(s[found], size[found])])
    ax.loglog(s[found], size[found], color=color, marker=marker, ls="none" if name == "q1" else "-", label=label,
              markeredgecolor="k" if color == AMBER else color, markeredgewidth=0.6)
# Q1: locking of shear, 1/2 G/E' (h/t)^2, and of thickness (0.056, two elements through the thickness)
sides = s * np.sqrt(0.175 / (1.05**2 - 1.056))
ax.loglog(s, 9 * (sides + 1)**2, color=PURPLE, ls="--", label=r"$Q_1^3\Lambda^0$, estimate")
print("Q1 estimate", [(round(a, 1), int(k), f"{9 * (k + 1)**2:.2e}") for a, k in zip(s, sides)])
ax.set(xlabel=r"Slenderness, $L/t_p$", ylabel=r"Degrees of freedom for 5\% of error" if plt.rcParams["text.usetex"] else "Degrees of freedom for 5% of error", ylim=(1e2, 1e10))
save(fig, "slender2b_cost")
