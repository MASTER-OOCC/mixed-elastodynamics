"""
Ten-storey tower made of container modules: GEOMETRY AND MESH
=============================================================
Each storey has two modules of 6.0 x 2.4 x 2.5 m and a slab of 0.2 m that covers both of them.

A module is a closed tube. Its section (plan view) is a polyline: the two long walls are corrugated and
the two ends are flat. The mesh is generated in three steps:
    1. the section is divided into segments, with a node in every fold;
    2. the unrolled wall, (node of the section k) x (level j), is a mesh of quadrilaterals.
       The windows and the doors are the quadrilaterals that are removed;
    3. the quadrilaterals are extruded through the thickness. A node of the section at P(k) gives the points
            X = [ P(k) + (zeta - 1/2) m(k) ,  z(j) ] ,      0 <= zeta <= 1 ,
       where the vector m(k) reaches both faces of the sheet:  m . n = thickness  for the two walls that
       meet at the node (n: normal of each wall). The thickness is then exact also in the folds.

This script does the first two steps. The third one is done by the scripts 2 to 4.

Run:      python 0_geometry.py          (only NumPy)
Output:   data/mesh_1.npz ... data/mesh_4.npz     (level of refinement: 1, 2, 3, 4)
          data/mesh_reference.npz                 (level 2, graded toward the openings, the corners and the slabs)
Units:    m
"""
import os
import numpy as np

# ------------------------------------------------------------------ dimensions
length, width, gap = 6.0, 2.4, 0.1                 # module, and separation between the two modules
height, slab_thickness = 2.5, 0.2                  # height of the walls and thickness of the slab
pitch, depth, n_waves = 0.6, 0.08, 10              # corrugation: 10 waves of 0.6 m, four flats of 0.15 m each
t_corrugated, t_flat = 0.003, 0.006                # thickness of the long walls and of the flat ends

# openings: (wall, from, to, lower level, upper level). The coordinate is x in the long walls and y in the ends
LONG_1, END_1, LONG_2, END_2 = 0, 1, 2, 3          # y = 0,  x = 6.0,  y = 2.4,  x = 0
door = (END_2, 0.3, 2.1, 0.0, 2.1875)              # front: 1.8 x 2.19 m
back = (END_1, 0.3, 2.1, 0.625, 2.1875)            # back window: 1.8 x 1.56 m
side = [(LONG_1, 0.825, 2.025, 0.9375, 2.1875), (LONG_1, 3.975, 5.175, 0.9375, 2.1875)]      # 1.2 x 1.25 m
modules = {"windows": [door, back] + side, "blind": [door, back]}


def section(n):
    """Nodes of the section and wall of each segment (from node k to node k + 1), with n segments per flat."""
    flat = pitch / 4
    end = (length - (n_waves - 1) * pitch - 3 * flat) / 2          # first and last flats of a long wall
    steps = []                                                     # (dx, dy) of each flat of a long wall
    for wave in range(n_waves):
        steps += [(flat if wave else end, 0), (flat, depth), (flat, 0), (flat, -depth)]
    steps.append((end, 0))
    long_1 = np.vstack([[0, 0], np.cumsum(steps, axis=0)])
    long_2 = [length, width] - long_1                              # the opposite wall, rotated 180 degrees
    corners = np.vstack([long_1, long_2])
    divisions = [n] * len(steps) + [8 * n] + [n] * len(steps) + [8 * n]
    walls = [LONG_1] * len(steps) + [END_1] + [LONG_2] * len(steps) + [END_2]
    P, wall = [], []
    for a, b, d, w in zip(corners, np.roll(corners, -1, axis=0), divisions, walls):
        P += [a + (b - a) * i / d for i in range(d)]
        wall += [w] * d
    return np.array(P), np.array(wall)


def offset_vectors(P, wall):
    """Vector m of each node of the section, which reaches both faces of the sheet."""
    tangent = np.roll(P, -1, axis=0) - P
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    thickness = np.where((wall == END_1) | (wall == END_2), t_flat, t_corrugated)
    m = normal * thickness[:, None]
    for k in range(len(P)):                                        # nodes where two directions meet
        N = np.array([normal[k - 1], normal[k]])
        if abs(np.linalg.det(N)) > 1e-9:
            m[k] = np.linalg.solve(N, [thickness[k - 1], thickness[k]])
    return m


def grade(x, marked):
    """Adds nodes next to the marked ones, at 0.3 and 0.09 of the length of the neighbouring intervals."""
    new = [x[i] + r * (x[i + side] - x[i]) for i in marked for r in (0.3, 0.09) for side in (-1, 1) if 0 <= i + side < len(x)]
    return np.unique(np.concatenate([x, new]))


def graded_section(P, wall):
    """Section refined next to the corners of the module and to the vertical edges of the openings."""
    marked = set(np.flatnonzero(wall != np.roll(wall, 1)))
    for w, a, b, _, _ in modules["windows"]:
        along = P[:, 0] if w in (LONG_1, LONG_2) else P[:, 1]
        marked |= set(np.flatnonzero((np.minimum(abs(along - a), abs(along - b)) < 1e-9) & ((wall == w) | (np.roll(wall, 1) == w))))
    n = len(P)
    s = grade(np.arange(n + 1.0), marked | {n})[:-1]               # position in the section: s = k in the node k
    closed = np.vstack([P, P[:1]])
    return np.column_stack([np.interp(s, np.arange(n + 1), closed[:, i]) for i in (0, 1)]), wall[s.astype(int)]


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    for level in (1, 2, 3, 4, "reference"):
        n, n_slab, n_small = (2, 2, 4) if level == "reference" else (level, level, level)
        (P, wall), z = section(n), np.linspace(0, height, 8 * n + 1)
        if level == "reference":
            P, wall = graded_section(P, wall)
            levels = {0, height} | {v for opening in modules["windows"] for v in opening[3:]}
            z = grade(z, [int(np.argmin(abs(z - v))) for v in levels])
        m = offset_vectors(P, wall)
        ns, nz = len(P), len(z) - 1
        middle = (P + np.roll(P, -1, axis=0)) / 2
        z_middle = (z[1:] + z[:-1]) / 2
        data = dict(P=P, m=m, z=z, wall=wall, length=length, slab_thickness=slab_thickness, height=height,
                    offsets=[0, width + gap], slab_width=2 * width + gap, slab_width_small=width,
                    slab_nx=10 * n_slab, slab_ny=8 * n_slab, slab_nx_small=10 * n_small, slab_ny_small=4 * n_small)
        for name, openings in modules.items():
            exists = np.ones((ns, nz), bool)
            for w, a, b, z0, z1 in openings:
                along = middle[:, 0] if w in (LONG_1, LONG_2) else middle[:, 1]
                exists[np.ix_((wall == w) & (along > a) & (along < b), (z_middle > z0) & (z_middle < z1))] = False
            k, j = np.nonzero(exists)
            corner = lambda k, j: (k % ns) * (nz + 1) + j          # the last segment ends at the first node
            quads = np.column_stack([corner(k, j), corner(k + 1, j), corner(k + 1, j + 1), corner(k, j + 1)])
            used, quads = np.unique(quads, return_inverse=True)
            data[f"nodes_{name}"] = np.column_stack([used // (nz + 1), used % (nz + 1)])            # (k, j)
            data[f"quads_{name}"] = quads.reshape(-1, 4)
            data[f"quad_kj_{name}"] = np.column_stack([k, j])
        np.savez_compressed(f"data/mesh_{level}.npz", **data)
        print(f"level {level}: {ns} segments x {nz} levels; quadrilaterals per module: "
              + ", ".join(f"{name} {len(data[f'quads_{name}'])}" for name in modules))
    developed = np.linalg.norm(np.diff(section(1)[0][:42], axis=0), axis=1).sum()
    print(f"developed length of a long wall: {developed:.3f} m")
