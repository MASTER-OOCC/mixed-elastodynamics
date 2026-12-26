"""
Figures of the Lamé mode. Reads data/ and writes figures/*.png and figures/pdf/*.pdf.

Run:      python 5_figures.py      (after scripts 1 to 4; Firedrake is not needed)
"""
import csv
import sys
import numpy as np
sys.path.append("..")
from style import new_figure, save, FIELD, ORANGE, PURPLE, TEAL, AMBER, RED     # noqa: E402


def read(name):
    with open(f"data/{name}.csv") as f:
        return list(csv.DictReader(f))


def column(rows, key):
    return np.array([float(r[key]) for r in rows])


def slope(ax, x, y, order, text, dx=1.08, dy=1.0):
    """Dashed line of the given order through (x[0], y)."""
    ax.plot(x, y * (np.array(x) / x[0])**order, "k--", lw=0.9)
    ax.text(x[-1] * dx, y * (x[-1] / x[0])**order * dy, text, fontsize=9.5, va="center")


# ------------------------------------------------------------------ 1a. deformed shape
d = np.genfromtxt("data/mixed_mode.csv", delimiter=",", names=True)
d = np.sort(d[d["z"] > d["z"].max() - 1e-9], order=["x", "y"])                  # top face
m = int(np.sqrt(d.size))
X, Y, ux, uy = (d[k].reshape(m, m) for k in ("x", "y", "ux", "uy"))
scale = 0.12
fig, ax = new_figure()
xd, yd = X + scale * ux, Y + scale * uy
field = ax.pcolormesh(xd, yd, np.hypot(ux, uy), cmap=FIELD, shading="gouraud", vmin=0, vmax=1, rasterized=True)
for k in range(m):
    ax.plot(xd[k], yd[k], color="k", lw=0.35)
    ax.plot(xd[:, k], yd[:, k], color="k", lw=0.35)
ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], "k--", lw=0.9)
ax.set(xlim=(-0.16, 1.16), ylim=(-0.16, 1.16), xlabel=r"$x$ [m]", ylabel=r"$y$ [m]", xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
bar = fig.colorbar(field, cax=fig.add_axes([0.25, 0.13, 0.67, 0.028]), orientation="horizontal", ticks=[0, 0.5, 1])
bar.set_label(r"$|\mathbf{u}_h|$ (unit amplitude)")
save(fig, "fig1a_deformed", legend=False)

# ------------------------------------------------------------------ 1b, 2a. convergence in space
forms = [("mixed", r"$Q_1^3Q_1^3\Lambda^0$ (mixed)", ORANGE, "-", "none"),
         ("q1", r"$Q_1^3\Lambda^0$", PURPLE, "-", "s"),
         ("solsh_b", r"$Q_1^3E_7^0$ + ANS", AMBER, "none", "o"),
         ("q2", r"$Q_2^3\Lambda^0$", TEAL, "-", "^")]


def convergence(key, ylabel):
    fig, ax = new_figure()
    for name, label, color, line, marker in forms:
        r = read(name)
        N = column(r, "unknowns")
        if name == "solsh_b":
            N -= 7 * column(r, "n")**2                            # the EAS parameters are condensed
        edge = "k" if color == AMBER else color
        ax.loglog(N, column(r, key), color=color, ls=line, marker=marker, label=label,
                  markeredgecolor=edge, markeredgewidth=0.6)
    ax.set_xticks([1e2, 1e3, 1e4, 1e5])
    ax.set(xlabel=r"Degrees of freedom, $N$", ylabel=ylabel, xlim=(1e2, 1.3e5))
    return fig, ax


fig, ax = convergence("error_u", r"$\|\mathbf{u}-\mathbf{u}_h\|_{L^2}\,/\,\|\mathbf{u}\|_{L^2}$")
slope(ax, [3e3, 3e4], 3e-2, -1, "$-1$", dx=1.15)
slope(ax, [1e3, 7e3], 3e-4, -1.5, "$-1.5$", dx=0.42, dy=0.75)
save(fig, "fig1b_error_u")

fig, ax = convergence("error_omega", r"$|\omega-\omega_h|\,/\,\omega$")
slope(ax, [2e3, 2e4], 9e-3, -1, "$-1$", dx=1.15)
slope(ax, [1e3, 8e3], 3e-5, -2, "$-2$", dx=0.52, dy=0.7)
save(fig, "fig2a_error_omega")

# ------------------------------------------------------------------ 2b, 3a, 3b. integrators
g, al = 0.1, -0.1                                                     # gamma - 1/2 and alpha
#           name          label                      color   marker  period error / W^2       damping
schemes = [("BDF1",        "BDF1",                  AMBER,  "s", 1 / 3,                      lambda W: W / 2),
           ("BDF2",        "BDF2",                  PURPLE, "o", 1 / 3,                      lambda W: W**3 / 4),
           ("Trapezoidal", "Trapezoidal rule",      TEAL,   "^", 1 / 12,                     None),
           ("Newmark",     r"Newmark, $\gamma=0.6$", RED,   "D", (1 + 3 * g**2) / 12,        lambda W: g * W / 2),
           ("HHT",         r"HHT, $\alpha=-0.1$",   ORANGE, "v", (2 - 6 * al - 9 * al**2) / 24,
            lambda W: -al * (1 + al)**2 * W**3 / 8)]
rows = [r for r in read("integrators") if r["formulation"] == "mixed"]
h = np.geomspace(1 / 200, 1 / 8, 50)                                  # dt / T
W = 2 * np.pi * h


def time_axes(ylabel):
    fig, ax = new_figure()
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([1 / 160, 1 / 80, 1 / 40, 1 / 20, 1 / 10], ["1/160", "1/80", "1/40", "1/20", "1/10"])
    ax.minorticks_off()
    ax.set(xlabel=r"$\Delta t/T_\omega$", ylabel=ylabel, xlim=(1 / 210, 1 / 7.5))
    return fig, ax


def points(ax, key, line="none"):
    for name, label, color, marker, _, _ in schemes:
        r = [q for q in rows if q["scheme"] == name]
        x, y = 1 / column(r, "steps_per_period"), column(r, key)
        if key == "damping" and name == "Trapezoidal":
            continue                                                  # zero up to round-off
        ax.plot(x, y, color=color, ls=line, marker=marker, label=label,
                markeredgecolor="k" if color == AMBER else color, markeredgewidth=0.6)


fig, ax = time_axes(r"$\max_n\,|q^n-q(t^n)|$")
points(ax, "error_q", "-")
slope(ax, [1 / 160, 1 / 40], 2.2e-1, 1, "1", dx=1.1, dy=1.05)
slope(ax, [1 / 80, 1 / 20], 1.1e-3, 2, "2", dx=1.1)
save(fig, "fig2b_error_time")

fig, ax = time_axes(r"$T_h/T_\omega-1$")
for name, _, color, _, c, _ in schemes:
    ax.plot(h, c * W**2, color=color, lw=1)
points(ax, "period_error")
save(fig, "fig3a_period_error")

fig, ax = time_axes(r"$\xi_h$")
for name, _, color, _, _, xi in schemes:
    if xi:
        ax.plot(h, xi(W), color=color, lw=1)
points(ax, "damping")
save(fig, "fig3b_damping")

# ------------------------------------------------------------------ 4a. Rayleigh damping
xi = 0.05
t = np.linspace(0, 4, 600)
s = 2 * np.pi * t
wd = np.sqrt(1 - xi**2)
fig, ax = new_figure()
ax.plot(t, np.exp(-xi * s) * (np.cos(wd * s) + xi / wd * np.sin(wd * s)), "k-", lw=1.2, label="Exact")
ax.plot(t, np.exp(-xi * s), "k--", lw=0.8, label=r"$e^{-\xi\omega t}$")
for name, label, color, marker, first in (("mixed", r"$Q_1^3Q_1^3\Lambda^0$ (mixed)", ORANGE, "s", 0),
                                          ("Q1", r"$Q_1^3\Lambda^0$", PURPLE, "o", 2)):
    r = [q for q in read("rayleigh") if q["formulation"] == name][first::4]
    ax.plot(column(r, "t_over_T"), column(r, "q"), color=color, ls="none", marker=marker, ms=4, label=label)
ax.set(xlabel=r"$t/T_\omega$", ylabel=r"$q(t)$", xlim=(0, 4), ylim=(-1.05, 1.05))
save(fig, "fig4a_rayleigh")

# ------------------------------------------------------------------ 4b. energy
fig, ax = new_figure()
for name, label, color, marker, _, _ in schemes:
    r = [q for q in read("energy") if q["scheme"] == name]
    ax.plot(column(r, "t_over_T"), column(r, "energy"), color=color, label=label)
ax.set(xlabel=r"$t/T_\omega$", ylabel=r"$E(t)/E(0)$", xlim=(0, 10), ylim=(0, 1.05))
save(fig, "fig4b_energy")
