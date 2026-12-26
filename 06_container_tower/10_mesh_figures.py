"""
Ten-storey tower made of container modules: FIGURES OF THE MESH AND OF THE ASSEMBLY (paper, Appendix F)
========================================================================================================
    mesh1a_unrolled    unrolled wall of the module with side windows: segments of the section x levels
    mesh1b_fold        section of the wall in a corner and in two folds, with the vectors m (thickness x 10)
    mesh2a_contact     nodes of the lower edges of the walls on the mesh of the slab
    mesh2b_pattern     nonzero blocks of the system of the slabs, mixed formulation

Run:      python 10_mesh_figures.py        (after 0_geometry.py and 2_mixed.py)
"""
import sys
import numpy as np
sys.path.append("..")
from tower import Tower                                               # noqa: E402
from style import new_figure, save, ORANGE, PURPLE, TEAL, AMBER      # noqa: E402

g = np.load("data/mesh_1.npz")
P, m, z, wall = g["P"], g["m"], g["z"], g["wall"]

# -------------------------------------------------------------------- unrolled wall
s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1))]
fig, ax = new_figure()
ax.grid(False)
colors = (TEAL, ORANGE, TEAL, ORANGE)                                 # long walls and ends
for k, j in g["quad_kj_windows"]:
    ax.fill([s[k], s[k + 1], s[k + 1], s[k]], [z[j], z[j], z[j + 1], z[j + 1]], facecolor=colors[wall[k]], alpha=0.45, edgecolor="k", lw=0.3)
for w, name in enumerate(("$y=0$", "$x=L$", "$y=W$", "$x=0$")):
    ax.text(np.mean([s[:-1][wall == w].min(), s[1:][wall == w].max()]), 2.75, name, ha="center", fontsize=9.5)
ax.set(xlabel="Position along the section, $s$ [m]", ylabel="$z$ [m]", xlim=(0, s[-1]), ylim=(0, 3.1))
save(fig, "mesh1a_unrolled", legend=False)

# -------------------------------------------------------------------- corner and folds
fig, ax = new_figure()
ax.grid(False)
factor = 10
for k in range(-2, 4):
    for a, b in ((-0.5, 0.0), (0.0, 0.5)):
        corners = np.array([P[k] + a * factor * m[k], P[k + 1] + a * factor * m[k + 1], P[k + 1] + b * factor * m[k + 1], P[k] + b * factor * m[k]])
        ax.fill(*corners.T, facecolor=TEAL if wall[k] == 0 else ORANGE, alpha=0.45, edgecolor="k", lw=0.6)
for k in range(-1, 4):
    ax.annotate("", P[k] + 0.5 * factor * m[k], P[k] - 0.5 * factor * m[k], arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.6, shrinkA=0, shrinkB=0))
    ax.plot(*P[k], "ko", ms=3)
ax.text(0.040, 0.045, r"$\boldsymbol{m}_0$", color=PURPLE, fontsize=11)
ax.text(0.060, -0.045, r"$\boldsymbol{m}_1$", color=PURPLE, fontsize=11)
ax.text(0.205, 0.115, r"$\boldsymbol{m}_2$", color=PURPLE, fontsize=11)
ax.text(0.15, 0.34, "End, $6$ mm", fontsize=9.5, ha="center")
ax.text(0.27, -0.045, "Long wall, $3$ mm", fontsize=9.5, ha="center")
ax.set(xlabel="$x$ [m]", ylabel="$y$ [m]", xlim=(-0.05, 0.40), ylim=(-0.07, 0.38))
save(fig, "mesh1b_fold", legend=False)

# -------------------------------------------------------------------- contact of the walls with the slab
fig, ax = new_figure()
ax.grid(False)
for x in np.linspace(0, float(g["length"]), int(g["slab_nx"]) + 1):
    ax.plot([x, x], [0, float(g["slab_width"])], color="0.6", lw=0.7)
for y in np.linspace(0, float(g["slab_width"]), int(g["slab_ny"]) + 1):
    ax.plot([0, float(g["length"])], [y, y], color="0.6", lw=0.7)
for name, y0, color, label in (("windows", 0.0, TEAL, "Module with side windows"), ("blind", 2.5, ORANGE, "Module without side windows")):
    k, j = g[f"nodes_{name}"].T
    ax.plot(P[k[j == 0], 0], P[k[j == 0], 1] + y0, ls="none", marker="o", ms=2.2, color=color, label=label)
ax.set(xlabel="$x$ [m]", ylabel="$y$ [m]", xlim=(-0.3, 6.3), ylim=(-0.85, 5.75))
fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.53, 0.19), ncol=1, frameon=False)
save(fig, "mesh2a_contact", legend=False)

# -------------------------------------------------------------------- pattern of the system of the slabs
tower = Tower("mixed")
n, storeys = tower.n_slab, tower.storeys
own = (abs(tower.slab["K"]) + abs(tower.slab["M"])).tocoo()
rows, columns, kind = [], [], []
for f in range(storeys):
    rows.append(own.row + f * n), columns.append(own.col + f * n)
    for b in tower.modules:
        low, high = b["touched"][b["touched"] < n], b["touched"][b["touched"] >= n] - n
        at = np.r_[low + (f - 1) * n, high + f * n] if f else high     # slabs below and above the storey f
        r, c = np.meshgrid(at, at, indexing="ij")
        rows.append(r.ravel()), columns.append(c.ravel())
rows, columns = np.concatenate(rows), np.concatenate(columns)
size = 33                                                             # unknowns per pixel
image = np.zeros((n * storeys // size,) * 2)
image[rows // size, columns // size] = 1
fig, ax = new_figure()
ax.grid(False)
from matplotlib.colors import ListedColormap                          # noqa: E402
ax.imshow(image, cmap=ListedColormap(["white", PURPLE]), extent=(0.5, storeys + 0.5, storeys + 0.5, 0.5), interpolation="none", aspect="auto")
for q in np.arange(1.5, storeys):
    ax.axhline(q, color="0.7", lw=0.4), ax.axvline(q, color="0.7", lw=0.4)
ax.set(xlabel="Slab", ylabel="Slab", xticks=range(1, storeys + 1), yticks=range(1, storeys + 1))
save(fig, "mesh2b_pattern", legend=False)

# -------------------------------------------------------------------- numbers of the text
for b in tower.modules:
    low = b["touched"] < n
    print(f"{b['name']}: {b['n']} unknowns, {len(b['tied'])} of the edges, {len(b['free'])} interior, {low.sum()} + {(~low).sum()} coupled of the slabs")
print(f"slabs: {n} x {storeys} = {n * storeys} unknowns;  tower: {tower.size}")
k, j = g["quad_kj_blind"].T
volume = np.sum((s[k + 1] - s[k]) * np.where((wall[k] == 1) | (wall[k] == 3), 0.006, 0.003) * (z[j + 1] - z[j]))
print(f"blind module: volume of the unrolled sheet {volume:.8f} m3, mass {7.85 * volume:.6f} t")
for b, y0 in zip(tower.modules, (0, 2.5)):                            # the tie reproduces rigid motions and linear fields
    X = tower.slab_X
    field = np.zeros(2 * n)
    A = np.random.default_rng(0).random((3, 2))
    for q, zq in ((0, 0), (n, 0)):
        field[q:q + 3 * len(X)] = (X[:, :2] @ A.T).ravel()
    edge = (b["X"][b["tied"][::3] // 3][:, :2] + [0, y0]) @ A.T
    print("   linear field, largest error of the tie", np.abs(b["T"] @ field[b["touched"]] - edge.ravel()).max())
