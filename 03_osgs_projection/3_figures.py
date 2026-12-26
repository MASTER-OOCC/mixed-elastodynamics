"""
Figures of the projection of the subscale. Reads data/ and writes figures/*.png and figures/pdf/*.pdf.

Run:      python 3_figures.py      (after scripts 1 and 2; Firedrake is not needed)
"""
import csv
import sys
import numpy as np
sys.path.append("..")
from style import plt, new_figure, save, FIELD, ORANGE, PURPLE, TEAL, AMBER     # noqa: E402


def table(name):
    with open(f"data/{name}.csv") as f:
        return list(csv.DictReader(f))


def column(rows, key):
    return np.array([float(r[key]) for r in rows])


# ------------------------------------------------------------------ 1a. mesh and stabilization parameter
x = np.genfromtxt("data/mesh.csv", skip_header=1)
size = (np.diff(x)[:, None] * np.diff(x)[None, :] * 0.025)**(1 / 3)
fig, ax = new_figure()
ax.grid(False)
image = ax.pcolormesh(x, x, size / size.mean(), cmap=FIELD, edgecolor="k", lw=0.3)
ax.set(xlabel=r"$x$ [m]", ylabel=r"$y$ [m]", xticks=[0, 5, 10], yticks=[0, 5, 10], aspect="equal")
bar = fig.colorbar(image, cax=fig.add_axes([0.25, 0.14, 0.67, 0.028]), orientation="horizontal")
bar.set_label(r"$\tau_\sigma\,/\,\bar{\tau}_\sigma$")
save(fig, "osgs1a_mesh", legend=False)

# ------------------------------------------------------------------ 1b. energy of the first mode
rows = table("energy")
fig, ax = new_figure()
for projection, kind, c, label, style in (
        ("consistent", "volume", "0.1", r"Consistent, $0.1$", dict(color=TEAL)),
        ("single pass", "thickness", "0.1", r"Uniform $\tau_\sigma$, $0.1$", dict(color=PURPLE, ls="none", marker="s", ms=4.5, markevery=3)),
        ("single pass", "volume", "0.03", r"Single pass, $0.03$", dict(color=AMBER, ls="--")),
        ("single pass", "volume", "0.1", r"Single pass, $0.1$", dict(color=ORANGE))):
    r = [q for q in rows if (q["projection"], q["tau"], q["c"]) == (projection, kind, c)]
    ax.plot(column(r, "t_over_T"), 100 * (column(r, "energy") - 1), label=label, **style)
ax.set(xlabel=r"$t\,/\,T_1$", ylabel=r"Change of energy [\%]" if plt.rcParams["text.usetex"] else "Change of energy [%]",
       xlim=(0, 50), ylim=(-0.23, 0.02))
save(fig, "osgs1b_energy")

# ------------------------------------------------------------------ 2a, 2b. damping of the single-pass projection
rows = [r for r in table("dissipation") if r["projection"] == "single pass" and r["tau"] == "volume"]


def damping(r, key, xlabel, name, xlim, ylim, order, guide):
    r = sorted(r, key=lambda q: float(q[key]))
    a = column(r, key)
    fig, ax = new_figure()
    ax.loglog(a, column(r, "xi_theory"), "k-", lw=1.2, label="Theory")
    ax.loglog(a, column(r, "xi_measured"), color=ORANGE, ls="none", marker="D", label="Measured")
    x0, x1, y0 = guide
    ax.plot([x0, x1], [y0, y0 * (x1 / x0)**order], "k--", lw=0.9)
    ax.text(x1 * 1.12, y0 * (x1 / x0)**order, f"${order}$", fontsize=9.5, va="center")
    ax.set(xlabel=xlabel, ylabel=r"$\xi_1$", xlim=xlim, ylim=ylim)
    save(fig, name)


damping([r for r in rows if r["steps_per_period"] == "40"], "c", r"$\bar{\tau}_\sigma$", "osgs2a_tau", (5e-4, 2e-1), (1e-10, 1e-5), 2, (2e-3, 1.5e-2, 6e-10))
damping([r for r in rows if r["c"] == "0.1"], "steps_per_period", r"Steps per period, $T_1/\Delta t$", "osgs2b_dt", (7, 230), (2e-7, 2e-5), -1, (30, 100, 4.5e-6))

# ------------------------------------------------------------------ 3a. frequency and value of the parameter
rows = [r for r in table("dissipation") if r["steps_per_period"] in ("0", "40")]
f0 = column([r for r in rows if r["tau"] == "none"], "f1_Hz")[0]
h, middle = np.diff(x), x[:-1] + np.diff(x) / 2
weight = h * np.sin(np.pi * middle / 10)**2
factor = 0.5 * (1 - 0.3**2) / (2 * 1.3) * (weight * h**2).sum() / weight.sum() / 0.05**2      # 1/2 G/E' <h_x^2>/t^2
t = np.logspace(-4, 0, 200)
fig, ax = new_figure()
ax.semilogx(t, np.sqrt(1 + factor * t), "k-", lw=1.2, label="Theory")
for kind, color, marker, label in (("volume", ORANGE, "D", "Variable"), ("thickness", PURPLE, "s", "Uniform")):
    r = [q for q in rows if q["tau"] == kind and q["projection"] == "single pass"]
    ax.plot(column(r, "c"), column(r, "f1_Hz") / f0, color=color, ls="none", marker=marker, label=label)
    print(kind, [(q["c"], round(float(q["f1_Hz"]) / f0, 4), round(float(np.sqrt(1 + factor * float(q["c"]))), 4)) for q in r])
ax.set(xlabel=r"$\bar{\tau}_\sigma$", ylabel=r"$\omega_1^{\tau}\,/\,\omega_1^{\mathrm{mix}}$", xlim=(5e-4, 2e-1), ylim=(0.95, 2))
save(fig, "osgs3a_omega")

# ------------------------------------------------------------------ 3b. iterations of the consistent projection
rows = table("iterations")
fig, ax = new_figure()
for c, color, marker in (("0.1", ORANGE, "D"), ("0.01", PURPLE, "s"), ("0.001", TEAL, "o")):
    r = [q for q in rows if q["c"] == c]
    ax.semilogy(column(r, "iteration"), column(r, "change"), color=color, marker=marker, label=rf"$\bar{{\tau}}_\sigma={c}$")
ax.set(xlabel="Iteration", ylabel=r"Relative change of $P^h(\boldsymbol{r}_h)$" if plt.rcParams["text.usetex"] else r"Relative change of $P^h(r_h)$",
       xlim=(0.5, 13.5), ylim=(1e-13, 1e-1), xticks=range(1, 14, 2))
save(fig, "osgs3b_iterations")
