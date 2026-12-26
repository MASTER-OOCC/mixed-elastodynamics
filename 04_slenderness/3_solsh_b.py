"""
Influence of the slenderness: solid-shell element SOLSH-B (ANS + EAS7)
======================================================================
        (E(w, beta), C : E(u, alpha))  =  omega^2 (w, u)               (paper, Appendix D)
The mesh is regular, and the formulas of Section D.3 of the paper are used.

For each slenderness L/t and each mesh the script computes the first natural frequency by inverse
iteration, K phi_new = M phi_old. The result is dimensionless, omega L^2/t sqrt(rho/E), so that the
relative error does not depend on the material: side L = 1, E = 1, rho = 1.

Run:      python 3_solsh_b.py
Output:   data/solsh_b.csv
"""
import csv
import numpy as np
from firedrake import *

# ------------------------------------------------------------------ data of the problem
nu = 0.3                                          # E = 1, rho = 1, side L = 1
mu = 1 / (2 * (1 + nu))
lam = nu / ((1 + nu) * (1 - 2 * nu))
slenderness = 10**np.arange(1, 4.01, 0.5)         # L/t = 10 ... 10000
meshes = [2, 3, 4, 6, 8, 12, 16, 24, 32]          # elements per side

solver = {"mat_type": "aij", "ksp_type": "preonly",
          "pc_type": "cholesky", "pc_factor_mat_solver_type": "mumps", "mat_mumps_icntl_14": 200}

cases = [("solsh_b", None)]


def elastic(e):                                   # C : e
    return lam * tr(e) * Identity(3) + 2 * mu * e


def symmetric(e11, e22, e33, e12, e13, e23):
    return as_matrix([[e11, e12, e13], [e12, e22, e23], [e13, e23, e33]])


def first_frequency(n, t, _):
    """Degrees of freedom (without the internal parameters) and omega L^2/t with n x n x 1 elements."""
    mesh = BoxMesh(n, n, 1, 1, 1, t, hexahedral=True)
    X = SpatialCoordinate(mesh)
    dx = Measure("dx", mesh, metadata={"quadrature_degree": 3})
    V = VectorFunctionSpace(mesh, "CG", 1)
    Z = V * VectorFunctionSpace(mesh, "DG", 0, dim=7)                 # displacement and enhanced parameters

    # distance to the center of the element, d = (dx, dy, dz), and local coordinates in [-1, 1]
    d = X - Function(VectorFunctionSpace(mesh, "DG", 0)).interpolate(X)
    h, thickness = Constant(1 / n), Constant(t)
    xi, eta, zeta = 2 * d[0] / h, 2 * d[1] / h, 2 * d[2] / thickness

    def strain(u, alpha):
        """Strain of SOLSH-B: compatible (with ANS) plus enhanced (EAS7)."""
        D = lambda i, j: u[i].dx(j)                                  # du_i/dx_j
        # ANS: gamma_xz at the middle of x and z, gamma_yz at the middle of y and z
        g13 = (D(0, 2) - d[0] * D(0, 2).dx(0)) + (D(2, 0) - d[2] * D(2, 0).dx(2))
        g23 = (D(1, 2) - d[1] * D(1, 2).dx(1)) + (D(2, 1) - d[2] * D(2, 1).dx(2))
        compatible = symmetric(D(0, 0), D(1, 1), D(2, 2), (D(0, 1) + D(1, 0)) / 2, g13 / 2, g23 / 2)
        # EAS7: thickness strain (3 parameters) and membrane strains (4 parameters)
        enhanced = symmetric(alpha[3] * xi, alpha[4] * eta,
                             (alpha[0] + alpha[1] * xi + alpha[2] * eta) * zeta,
                             alpha[5] * xi + alpha[6] * eta, 0, 0)
        return compatible + enhanced

    def mass(U, W):                                                  # (w, u)
        return inner(split(U)[0], split(W)[0]) * dx

    def stiffness(U, W):
        return inner(elastic(strain(*split(U))), strain(*split(W))) * dx

    # support: vertical and tangential displacements are zero on the four lateral faces
    bcs = [DirichletBC(Z.sub(0).sub(2), 0, (1, 2, 3, 4)), DirichletBC(Z.sub(0).sub(1), 0, (1, 2)),
           DirichletBC(Z.sub(0).sub(0), 0, (3, 4))]

    trial, W = TrialFunction(Z), TestFunction(Z)
    phi, sol = Function(Z), Function(Z)
    phi.subfunctions[0].interpolate(as_vector([0, 0, sin(pi * X[0]) * sin(pi * X[1])]))
    problem = LinearVariationalProblem(stiffness(trial, W), mass(phi, W), sol, bcs=bcs, constant_jacobian=True)
    iteration = LinearVariationalSolver(problem, solver_parameters=solver)
    for k in range(6):
        iteration.solve()
        omega = np.sqrt(assemble(mass(phi, sol)) / assemble(mass(sol, sol)))
        phi.assign(sol / float(abs(sol.subfunctions[0].dat.data_ro).max()))
    return V.dim(), omega / t


if __name__ == "__main__":
    for name, _ in cases:
        rows = [["slenderness", "n", "N", "omega"]]
        for s in slenderness:
            for n in meshes:
                rows.append([s, n, *first_frequency(n, 1 / s, None)])
            print(f"{name:12s} L/t = {s:8.1f}   omega L^2/t: " + " ".join(f"{r[3]:.5g}" for r in rows[-len(meshes):]), flush=True)
        with open(f"data/{name}.csv", "w", newline="") as f:
            csv.writer(f).writerows(rows)
