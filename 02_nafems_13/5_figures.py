"""
Figures of the simply supported thin plate. Reads data/ and writes figures/*.png and figures/pdf/*.pdf.

Run:      python 5_figures.py      (after scripts 0 to 4; Firedrake is not needed)
"""
import sys
import numpy as np
sys.path.append("..")
from style import plt, new_figure, save, FIELD, ORANGE, PURPLE, TEAL, AMBER     # noqa: E402


def read(name):
    return np.genfromtxt(f"data/{name}.csv", delimiter=",", names=True)


ref, modes = read("reference_history"), read("reference_modes")
forms = [("mixed", r"$Q_1^3Q_1^3\Lambda^0$ (mixed)", ORANGE, "D"), ("q1", r"$Q_1^3\Lambda^0$", PURPLE, "s"),
         ("solsh_b", r"$Q_1^3E_7^0$ + ANS", AMBER, "o"), ("q2", r"$Q_2^3\Lambda^0$", TEAL, "^")]

# ------------------------------------------------------------------ 1a. first mode
d = np.sort(read("mixed_mode"), order=["x", "y"])
m = int(np.sqrt(d.size))
x, y, w = (d[k].reshape(m, m) for k in ("x", "y", "w"))
fig = plt.figure(figsize=(3.5, 4.1))
ax = fig.add_axes([0.0, 0.25, 0.93, 0.74], projection="3d")
ax.plot_surface(x, y, w, facecolors=FIELD(np.clip(w, 0, 1)), rstride=1, cstride=1, edgecolor="k", lw=0.25, shade=False)
ax.set(xlabel=r"$x$ [m]", ylabel=r"$y$ [m]", xticks=[0, 5, 10], yticks=[0, 5, 10], zticks=[])
ax.set_box_aspect((1, 1, 0.45)); ax.view_init(28, -55); ax.grid(False)
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.pane.set_visible(False)
ax.zaxis.line.set_visible(False)
bar = fig.colorbar(plt.cm.ScalarMappable(cmap=FIELD), cax=fig.add_axes([0.25, 0.13, 0.67, 0.028]),
                   orientation="horizontal", ticks=[0, 0.5, 1])
bar.set_label(r"$u_{z,h}$ (unit amplitude)")
save(fig, "plate1a_mode", legend=False)


# ------------------------------------------------------------------ 1b, 2b. convergence
def convergence(key, exact, ylabel, slopes, ylim):
    fig, ax = new_figure()
    for name, label, color, marker in forms:
        r = read(name)
        ax.loglog(r["N"], abs(r[key] / exact - 1), color=color, marker=marker, label=label,
                  markeredgecolor="k" if color == AMBER else color, markeredgewidth=0.6)
    for x0, x1, y0, order, text, dx, dy in slopes:
        ax.plot([x0, x1], [y0, y0 * (x1 / x0)**order], "k--", lw=0.9)
        ax.text(x1 * dx, y0 * (x1 / x0)**order * dy, text, fontsize=9.5, va="center")
    ax.set(xlabel=r"Degrees of freedom, $N$", ylabel=ylabel, xlim=(1e2, 1e5), ylim=ylim)
    return fig


save(convergence("f1_Hz", modes["f_Hz"][0], r"$|\omega_1-\omega_{1,h}|\,/\,\omega_1$",
                 [(4e2, 4e3, 7e-2, -1, "$-1$", 1.15, 1), (3e2, 1.5e3, 8e-4, -2, "$-2$", 0.5, 0.6)], (1e-7, 1e2)),
     "plate1b_error_omega")
save(convergence("max_mean_mm", ref["mean_mm"].max(), r"Error of the maximum mean deflection",
                 [(4e2, 4e3, 2e-1, -1, "$-1$", 1.15, 1)], (5e-5, 2)), "plate2b_error_deflection")

# ------------------------------------------------------------------ 2a. sudden load, n = 16
fig, ax = new_figure()
ax.plot(ref["t_s"], ref["w_mm"], "k-", lw=1.2, label="Reference")
for k, (name, label, color, marker) in enumerate(forms):
    r = read(name + "_history")
    if name == "q1":
        ax.plot(r["t_s"], r["w_mm"], color=color, label=label)
    else:
        p = slice(3 * k, None, 13)
        ax.plot(r["t_s"][p], r["w_mm"][p], color=color, ls="none", marker=marker, ms=4.5, label=label,
                markeredgecolor="k" if color == AMBER else color, markeredgewidth=0.6)
ax.set(xlabel=r"$t$ [s]", ylabel=r"$u_z$ at the center [mm]", xlim=(0, 0.6), ylim=(-0.1, 3.8))
save(fig, "plate2a_history")

# ------------------------------------------------------------------ 3a. direct integration and modal superposition
r, s = read("mixed_history"), read("modal_history")
fig, ax = new_figure()
ax.plot(r["t_s"], r["w_mm"], color=ORANGE, label="Direct integration")
ax.plot(s["t_s"][::12], s["four_modes_mm"][::12], color=TEAL, ls="none", marker="o", ms=4.5, label="4 modes")
ax.plot(s["t_s"], s["one_mode_mm"], "k--", lw=0.9, label="1 mode")
ax.set(xlabel=r"$t$ [s]", ylabel=r"$u_z$ at the center [mm]", xlim=(0, 0.6), ylim=(-0.1, 3.8))
save(fig, "plate3a_modal")

# ------------------------------------------------------------------ 3b. harmonic load
r = read("harmonic")
wk, W = 2 * np.pi * modes["f_Hz"], 2 * np.pi * r["f_Hz"][:, None]
exact = abs((modes["static_mm"] * wk**2 / (wk**2 - W**2 + 1j * W * (0.299 + 1.339e-3 * wk**2))).sum(1))
fig, ax = new_figure()
ax.semilogy(r["f_Hz"], exact, "k-", lw=1.2, label="Reference")
ax.semilogy(r["f_Hz"][::14], r["mixed_mm"][::14], color=ORANGE, ls="none", marker="D", ms=4, label=forms[0][1])
ax.semilogy(r["f_Hz"], r["q1_mm"], color=PURPLE, label=forms[1][1])
ax.set(xlabel=r"Frequency of the load [Hz]", ylabel=r"Steady amplitude at the center [mm]", xlim=(0, 16), ylim=(5e-3, 1e2))
save(fig, "plate3b_harmonic")
print(f"reference: resonance {exact.max():.3f} mm")
for name, *_ in forms:
    d = read(name)
    print(name, "omega", abs(d["f1_Hz"] / modes["f_Hz"][0] - 1), "mean", abs(d["max_mean_mm"] / ref["mean_mm"].max() - 1),
          "center", d["max_mm"] / ref["w_mm"].max() - 1)
