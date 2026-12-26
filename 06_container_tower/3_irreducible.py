"""
Ten-storey tower made of container modules: matrices of the IRREDUCIBLE formulation (u), Q1 and Q2
=================================================================================================
For each of the two modules and for the slab this script assembles
        K :  (eps(w), C : eps(u))                           (paper, Eq. 21)
        M :  (w, rho u)
        S :  mean stress of each quadrilateral of the walls, as a function of the unknowns
The tower is built with them in 5_tower.py. The displacements of the nodes are the first unknowns
(x, y, z of the first node, x, y, z of the second one, ...).

Run:      python 3_irreducible.py            (level 1, the mesh of the tower)
          python 3_irreducible.py 2          (level 2, 3 or 4: refined meshes for the study of convergence)
          python 3_irreducible.py reference  (Q2 in the graded mesh, for the reference solutions)
Output:   data/matrices/q1_1.npz, data/matrices/q2_1.npz
Units:    m, s, GPa (mass in 10^9 kg, forces in GN)
"""
import os
import sys
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from firedrake import *
from firedrake.mesh import plex_from_cell_list

# ------------------------------------------------------------------ data of the problem
steel = (210.0, 0.3, 7.85e-6)                      # E, nu, rho of the walls
concrete = (25.0, 0.2, 3.0e-6)                     # slab: 3000 kg/m^3, which includes finishes and live load
level = sys.argv[1] if len(sys.argv) > 1 else "1"
g = np.load(f"data/mesh_{level}.npz")              # made by 0_geometry.py


def module_mesh(name, layers):
    """The unrolled wall (node of the section k, level j) is extruded through the thickness and folded."""
    plex = plex_from_cell_list(2, g[f"quads_{name}"].astype(np.int32), g[f"nodes_{name}"].astype(float), comm=COMM_WORLD)
    flat = ExtrudedMesh(Mesh(plex, reorder=False), layers=layers, layer_height=1.0 / layers)
    k, j, zeta = flat.coordinates.dat.data_ro.T
    k, j = np.rint(k).astype(int), np.rint(j).astype(int)
    X = Function(flat.coordinates.function_space())
    X.dat.data[:, :2] = g["P"][k] + (zeta - 0.5)[:, None] * g["m"][k]
    X.dat.data[:, 2] = g["z"][j]
    return Mesh(X)


def slab_mesh(small, layers):
    end = "_small" if small else ""
    base = RectangleMesh(int(g["slab_nx" + end]), int(g["slab_ny" + end]), float(g["length"]), float(g["slab_width" + end]), quadrilateral=True)
    return ExtrudedMesh(base, layers=layers, layer_height=float(g["slab_thickness"]) / layers)


def eps(u):                                       # strain
    return sym(grad(u))


def sparse(form):
    i, j, v = assemble(form, mat_type="aij").petscmat.getValuesCSR()
    return sp.csr_matrix((v, j, i), shape=(len(i) - 1, form_columns(form)))


def form_columns(form):
    return form.arguments()[1].function_space().dim()


def mean_stress(name, mesh, sigma, dx):
    """Matrix that gives the mean stress (xx, yy, zz, xy, xz, yz) of each quadrilateral of a module."""
    t = TestFunction(VectorFunctionSpace(mesh, "DG", 0, dim=6))
    integral = sparse(inner(as_vector([sigma[i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]), t) * dx)
    volume = assemble(TestFunction(FunctionSpace(mesh, "DG", 0)) * dx).dat.data_ro
    center = Function(VectorFunctionSpace(mesh, "DG", 0)).interpolate(SpatialCoordinate(mesh)).dat.data_ro
    k, j = g[f"quad_kj_{name}"].T
    P, z = g["P"], g["z"]
    quads = np.column_stack([(P[k] + P[(k + 1) % len(P)]) / 2, (z[j] + z[j + 1]) / 2])
    quad = cKDTree(quads).query(center)[1]         # quadrilateral of each cell (one or two layers)
    total = np.bincount(quad, weights=volume)
    group = sp.csr_matrix((np.ones(len(quad)), (quad, np.arange(len(quad)))))
    return sp.kron(sp.diags(1 / total) @ group, sp.identity(6), format="csr") @ integral


def part(name, E, nu, rho, degree):
    """Matrices of a module or of a slab: two linear elements or one quadratic element through the thickness."""
    mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
    mesh = slab_mesh(name == "slab_small", 3 - degree) if name.startswith("slab") else module_mesh(name, 3 - degree)
    dx = Measure("dx", mesh, metadata={"quadrature_degree": 2 * degree + 1})
    V = VectorFunctionSpace(mesh, "CG", degree)
    u, w = TrialFunction(V), TestFunction(V)

    def elastic(e):                                                  # C : e
        return lam * tr(e) * Identity(3) + 2 * mu * e

    matrices = {"K": sparse(inner(elastic(eps(u)), eps(w)) * dx), "M": sparse(rho * inner(u, w) * dx)}
    if not name.startswith("slab"):
        matrices["S"] = mean_stress(name, mesh, elastic(eps(u)), dx)
    return matrices, Function(V).interpolate(SpatialCoordinate(mesh)).dat.data_ro.copy()


os.makedirs("data/matrices", exist_ok=True)
for degree in (2,) if level == "reference" else (1, 2):
    out = {}
    parts = {"windows": steel, "blind": steel, "slab": concrete, "slab_small": concrete}
    if level in ("2", "3", "4"):                     # these meshes are used only in the small building
        parts = {"windows": steel, "slab_small": concrete}
    for name, material in parts.items():
        matrices, X = part(name, *material, degree)
        out[f"{name}_X"] = X
        for key, A in matrices.items():
            A.sum_duplicates(), A.eliminate_zeros()
            out.update({f"{name}_{key}_data": A.data, f"{name}_{key}_indices": A.indices, f"{name}_{key}_indptr": A.indptr, f"{name}_{key}_shape": A.shape})
        print(f"Q{degree}  level {level}  {name:10s}  nodes {len(X):7d}   unknowns {matrices['K'].shape[0]:7d}   mass {1e6 * matrices['M'].sum() / 3:8.3f} t", flush=True)
    np.savez(f"data/matrices/q{degree}_{level}.npz", **out)
