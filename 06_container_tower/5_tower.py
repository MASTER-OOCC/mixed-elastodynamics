"""
Ten-storey tower made of container modules: MODES
=================================================
        K(w, phi_k) = omega_k^2 (w, rho phi_k) ,       (phi_k, rho phi_k) = 1          (paper, Section 6)
The tower is assembled module by module (tower.py), and the modes are computed with the Lanczos method applied
to K^-1 M. The equivalent mass of each mode is  M_k = (phi_k, rho d)^2 , for the directions d = x and d = y.

Run:      python 5_tower.py                   (modes of the tower, for the four elements)
          python 5_tower.py mixed             (only one element: mixed, q1, q2 or solsh_b)
          python 5_tower.py reference         (ten modes with Q2 in the graded mesh: 5 million unknowns, 10 GB)
          python 5_tower.py convergence       (first frequency of a building with 2 storeys and 1 module per storey,
                                               with all the meshes computed by the scripts 2 to 4)
Output:   data/modes_<element>.csv            frequencies and equivalent masses
          data/modes_<element>.npz            values of the modes used by 7_modal.py and 8_figures.py
          data/convergence.csv
Units:    m, s, GPa (mass in 10^9 kg, forces in GN)
"""
import csv
import os
import resource
import sys
import time
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh
from tower import Tower


def modes(tower, number, store=True):
    """Lowest frequencies [rad/s] and modes, normalized with respect to the mass."""
    n = (tower.size, tower.size)
    solve = tower.factorize(0, 1, store)
    K, M, inverse = (LinearOperator(n, matvec=f, dtype=float) for f in
                     (lambda x: tower.multiply("K", x), lambda x: tower.multiply("M", x), solve))
    start = solve(tower.multiply("M", tower.unit(0) + tower.unit(1)))
    values, phi = eigsh(K, k=number, M=M, sigma=0, OPinv=inverse, v0=start, tol=1e-9)
    phi /= np.sqrt(np.einsum("ij,ij->j", phi, tower.multiply("M", phi)))
    order = np.argsort(values)
    return np.sqrt(values[order]), phi[:, order], solve.memory


def study(name):
    element, level, number = ("q2", "reference", 10) if name == "reference" else (name, 1, 120)
    start = time.time()
    tower = Tower(element, level)
    omega, phi, memory = modes(tower, number, store=level == 1)
    storeys = tower.storeys
    total = tower.unit(0) @ tower.multiply("M", tower.unit(0))

    # forces of inertia above the base of each storey, for a unit acceleration of each mode: (direction, storey, mode)
    above = np.stack([np.stack([tower.multiply("M", tower.unit(d, f)) for f in range(storeys)]) for d in (0, 1)])
    shear = above @ phi
    gamma = shear[:, 0]                                             # participation factors (direction, mode)
    mass = gamma**2 / total

    # displacement of the slabs: at the center and at the middle of the two ends, x = 0 and x = L
    X, top = tower.slab_X, tower.thickness
    point = lambda x: np.argmin(np.linalg.norm(X - [x, tower.width / 2, top], axis=1))
    center, end_0, end_1 = point(tower.length / 2), point(0.0), point(tower.length)
    slabs = tower.block(phi, 0).reshape(tower.n_slab, storeys, number)
    motion = np.stack([slabs[3 * center], slabs[3 * center + 1],
                       (slabs[3 * end_1 + 1] - slabs[3 * end_0 + 1]) / tower.length])        # ux, uy and rotation about z

    f = omega / (2 * np.pi)
    with open(f"data/modes_{name}.csv", "w", newline="") as file:
        table = csv.writer(file)
        table.writerow(["mode", "f_Hz", "T_s", "mass_x", "mass_y", "roof_ux", "roof_uy", "roof_rotation"])
        table.writerows([k + 1, f"{f[k]:.6g}", f"{1 / f[k]:.6g}", *(f"{v:.6g}" for v in (*mass[:, k], *motion[:, -1, k]))] for k in range(number))
    reached = [int(np.argmax(np.cumsum(mass[d]) >= 0.9)) + 1 if mass[d].sum() >= 0.9 else None for d in (0, 1)]
    print(f"\n{name}: {tower.size} unknowns, {1e6 * total:.1f} t; factorizations {memory:.0f} MB, "
          f"memory of the process {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB, {time.time() - start:.0f} s")
    print(f"   {number} modes up to {f[-1]:.1f} Hz, with {100 * mass[0].sum():.1f} % of the mass in x and {100 * mass[1].sum():.1f} % in y; 90 % is reached with {reached} modes")
    for k in np.flatnonzero((mass.max(axis=0) > 0.01) | (np.arange(number) < 6)):
        print(f"   mode {k + 1:3d}   T = {1 / f[k]:.3f} s   f = {f[k]:7.3f} Hz   mass x {100 * mass[0, k]:5.1f} %   y {100 * mass[1, k]:5.1f} %", flush=True)
    if level == 1:                                                  # deformed shapes of the first modes, for the pictures
        shapes, slab_shapes = zip(*[tower.surface(phi[:, k]) for k in range(8)])
        np.savez_compressed(f"data/modes_{name}.npz", omega=omega, gamma=gamma, shear=shear, motion=motion, total=total, slab_X=X,
                            slab_shapes=np.float32(slab_shapes), **{f"shapes_{b}": np.float32([s[b] for s in shapes]) for b in range(2)})


if __name__ == "__main__":
    elements = ["q1", "solsh_b", "q2", "mixed"]
    if "convergence" not in sys.argv:
        for name in sys.argv[1:] or elements:
            study(name)
    else:
        rows = [["element", "level", "N", "f1_Hz", "f2_Hz", "f3_Hz", "memory_MB"]]
        for element in elements:
            for level in (1, 2, 3, 4, "reference"):
                if os.path.exists(f"data/matrices/{element}_{level}.npz"):
                    tower = Tower(element, level, storeys=2, plan=("windows",))
                    omega, _, memory = modes(tower, 6, store=False)
                    rows.append([element, level, tower.size, *(f"{w / (2 * np.pi):.6g}" for w in omega[:3]), f"{memory:.0f}"])
                    print("   ".join(f"{name} {value}" for name, value in zip(rows[0], rows[-1])), flush=True)
        with open("data/convergence.csv", "w", newline="") as file:
            csv.writer(file).writerows(rows)
