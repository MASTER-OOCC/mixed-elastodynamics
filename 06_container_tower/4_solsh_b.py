"""
Ten-storey tower made of container modules: matrices of the solid-shell element SOLSH-B (ANS + EAS7)
===================================================================================================
For each of the two modules and for the slab this script computes
        K :  (E(w, beta), C : E(u, alpha)) , without the internal parameters alpha      (paper, Appendix D)
        M :  (w, rho u)
        S :  mean stress of each quadrilateral of the walls, as a function of the unknowns
The tower is built with them in 5_tower.py. The unknowns are the displacements of the nodes (x, y, z of the
first node, x, y, z of the second one, ...).

The elements next to a fold are not rectangular: the direction of their edges through the thickness is that
of the joint. The general formulas of the element are therefore used, and not those of regular elements of
the previous examples. They are written with NumPy for all the elements at once, and Firedrake is not needed.

Run:      python 4_solsh_b.py            (level 1, the mesh of the tower)
          python 4_solsh_b.py 2          (level 2, 3 or 4: refined meshes for the study of convergence)
Output:   data/matrices/solsh_b_1.npz
Units:    m, s, GPa (mass in 10^9 kg, forces in GN)
"""
import os
import sys
import numpy as np
import scipy.sparse as sp

# ------------------------------------------------------------------ data of the problem
steel = (210.0, 0.3, 7.85e-6)                      # E, nu, rho of the walls
concrete = (25.0, 0.2, 3.0e-6)                     # slab: 3000 kg/m^3, which includes finishes and live load
level = sys.argv[1] if len(sys.argv) > 1 else "1"
g = np.load(f"data/mesh_{level}.npz")              # made by 0_geometry.py

corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
nodes = np.vstack([np.column_stack([corners, np.full(4, zeta)]) for zeta in (-1, 1)])      # local coordinates of the 8 nodes


def shape(xi):
    """Shape functions of the trilinear element and their derivatives (8, 3) at a point."""
    f = (1 + nodes * xi) / 2
    return f.prod(axis=1), np.column_stack([nodes[:, i] / 2 * np.delete(f, i, axis=1).prod(axis=1) for i in range(3)])


def covariant(x, xi):
    """Covariant basis J = [g1, g2, g3] of each element, and strain eps_ij as a function of the 24 displacements."""
    dN = shape(xi)[1]
    J = np.einsum("eai,aj->eij", x, dN)
    product = np.einsum("eci,aj->eijac", J, dN).reshape(len(x), 3, 3, 24)                  # g_i . du/dxi_j
    return J, (product + product.transpose(0, 2, 1, 3)) / 2


def element_matrices(x, E, nu, rho):
    """Stiffness (without the internal parameters), mass and mean stress of all the elements, with nodes x (elements, 8, 3)."""
    mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
    n = len(x)
    K, Kua, Kaa = np.zeros((n, 24, 24)), np.zeros((n, 24, 7)), np.zeros((n, 7, 7))
    M, stress, volume = np.zeros((n, 24, 24)), np.zeros((n, 3, 3, 24)), np.zeros(n)
    J0 = covariant(x, np.zeros(3))[0]
    j0, inverse0 = np.linalg.det(J0), np.linalg.inv(J0)
    # strains at the sampling points of the ANS method
    e13 = {s: covariant(x, np.array([0, s, 0]))[1][:, 0, 2] for s in (-1, 1)}
    e23 = {s: covariant(x, np.array([s, 0, 0]))[1][:, 1, 2] for s in (-1, 1)}
    e33 = {tuple(c): covariant(x, np.array([*c, 0]))[1][:, 2, 2] for c in corners}
    trace = lambda B: np.einsum("eiik->ek", B)

    for point in np.stack(np.meshgrid(*[[-1, 1]] * 3), axis=-1).reshape(-1, 3) / np.sqrt(3):       # Gauss, 2 x 2 x 2
        xi, eta, zeta = point
        N = shape(point)[0]
        J, B = covariant(x, point)
        j, inverse = np.linalg.det(J), np.linalg.inv(J)
        # assumed natural strains (Appendix D.1)
        B[:, 0, 2] = B[:, 2, 0] = sum((1 + s * eta) / 2 * e13[s] for s in e13)
        B[:, 1, 2] = B[:, 2, 1] = sum((1 + s * xi) / 2 * e23[s] for s in e23)
        B[:, 2, 2] = sum((1 + a * xi) * (1 + b * eta) / 4 * e33[a, b] for a, b in e33)
        B = np.einsum("eki,eklm,elj->eijm", inverse, B, inverse)
        # enhanced assumed strains with seven parameters (Appendix D.2)
        modes = np.zeros((3, 3, 7))
        modes[2, 2, :3] = zeta, xi * zeta, eta * zeta
        modes[0, 0, 3], modes[1, 1, 4] = xi, eta
        modes[0, 1, 5:] = modes[1, 0, 5:] = xi, eta
        G = np.einsum("e,eki,klm,elj->eijm", j0 / j, inverse0, modes, inverse0)

        energy = lambda A, B: lam * np.einsum("ek,el->ekl", trace(A), trace(B)) + 2 * mu * np.einsum("eijk,eijl->ekl", A, B)
        K += j[:, None, None] * energy(B, B)
        Kua += j[:, None, None] * energy(B, G)
        Kaa += j[:, None, None] * energy(G, G)
        M += rho * j[:, None, None] * np.kron(np.outer(N, N), np.eye(3))
        stress += j[:, None, None, None] * (lam * np.eye(3)[None, :, :, None] * trace(B)[:, None, None] + 2 * mu * B)
        volume += j
    K -= Kua @ np.linalg.solve(Kaa, Kua.transpose(0, 2, 1))          # elimination of the parameters (Appendix D.4)
    return K, M, stress / volume[:, None, None, None]                # the enhanced strain has zero mean


def part(name, E, nu, rho):
    """Matrices of a module or of a slab, with one element through the thickness."""
    if name.startswith("slab"):
        end = "_small" if name == "slab_small" else ""
        nx, ny = int(g["slab_nx" + end]), int(g["slab_ny" + end])
        x, y = np.meshgrid(np.linspace(0, g["length"], nx + 1), np.linspace(0, g["slab_width" + end], ny + 1), indexing="ij")
        faces = [np.column_stack([x.ravel(), y.ravel(), np.full(x.size, z)]) for z in (0.0, float(g["slab_thickness"]))]
        first = (np.arange(nx)[:, None] * (ny + 1) + np.arange(ny)).ravel()
        quads = np.column_stack([first, first + ny + 1, first + ny + 2, first + 1])
    else:
        k, j = g[f"nodes_{name}"].T
        faces = [np.column_stack([g["P"][k] + side / 2 * g["m"][k], g["z"][j]]) for side in (-1, 1)]
        quads = g[f"quads_{name}"]
    X = np.vstack(faces)
    elements = np.hstack([quads, quads + len(faces[0])])
    x = X[elements]
    if np.linalg.det(covariant(x[:1], np.zeros(3))[0])[0] < 0:       # the volume must be positive
        elements = elements[:, [1, 0, 3, 2, 5, 4, 7, 6]]
        x = X[elements]
    K, M, stress = element_matrices(x, E, nu, rho)

    unknowns = (3 * elements[:, :, None] + np.arange(3)).reshape(len(elements), 24)
    rows, columns = np.repeat(unknowns, 24, axis=1).ravel(), np.tile(unknowns, 24).ravel()
    assembled = lambda A: sp.csr_matrix((A.ravel(), (rows, columns)), shape=(3 * len(X),) * 2)
    matrices = {"K": assembled(K), "M": assembled(M)}
    if not name.startswith("slab"):
        six = np.stack([stress[:, i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))], axis=1)
        matrices["S"] = sp.csr_matrix((six.ravel(), (np.repeat(np.arange(6 * len(elements)), 24), np.repeat(unknowns, 6, axis=0).ravel())),
                                      shape=(6 * len(elements), 3 * len(X)))
    return matrices, X


os.makedirs("data/matrices", exist_ok=True)
out = {}
parts = {"windows": steel, "blind": steel, "slab": concrete, "slab_small": concrete}
if level != "1":                                # the refined meshes are used only in the small building
    parts = {"windows": steel, "slab_small": concrete}
for name, material in parts.items():
    matrices, X = part(name, *material)
    out[f"{name}_X"] = X
    for key, A in matrices.items():
        A.sum_duplicates(), A.eliminate_zeros()
        out.update({f"{name}_{key}_data": A.data, f"{name}_{key}_indices": A.indices, f"{name}_{key}_indptr": A.indptr, f"{name}_{key}_shape": A.shape})
    print(f"SOLSH-B  level {level}  {name:10s}  nodes {len(X):7d}   unknowns {matrices['K'].shape[0]:7d}   mass {1e6 * matrices['M'].sum() / 3:8.3f} t", flush=True)
np.savez(f"data/matrices/solsh_b_{level}.npz", **out)
