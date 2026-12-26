"""
Influence of the slenderness: IRREDUCIBLE formulation (u), Q1 and Q2
====================================================================
        (eps(w), C : eps(u))  =  omega^2 (w, u)                        (paper, Eq. 21)

For each slenderness L/t and each mesh the script computes the first natural frequency by inverse
iteration, K phi_new = M phi_old. The result is dimensionless, omega L^2/t sqrt(rho/E), so that the
relative error does not depend on the material: side L = 1, E = 1, rho = 1.

Run:      python 2_irreducible.py
Output:   data/q1.csv, data/q2.csv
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

cases = [("q1", 1), ("q2", 2)]


def eps(u):                                       # strain
    return sym(grad(u))


def elastic(e):                                   # C : e
    return lam * tr(e) * Identity(3) + 2 * mu * e


def first_frequency(n, t, degree):
    """Degrees of freedom and omega L^2/t with n x n x 2 elements (Q1) or n x n x 1 (Q2)."""
    mesh = BoxMesh(n, n, 3 - degree, 1, 1, t, hexahedral=True)
    X = SpatialCoordinate(mesh)
    dx = Measure("dx", mesh, metadata={"quadrature_degree": 2 * degree + 1})
    Z = VectorFunctionSpace(mesh, "CG", degree)

    def mass(U, W):                                                  # (w, u)
        return inner(U, W) * dx

    def stiffness(U, W):
        return inner(elastic(eps(U)), eps(W)) * dx

    # support: vertical and tangential displacements are zero on the four lateral faces
    bcs = [DirichletBC(Z.sub(2), 0, (1, 2, 3, 4)), DirichletBC(Z.sub(1), 0, (1, 2)),
           DirichletBC(Z.sub(0), 0, (3, 4))]

    trial, W = TrialFunction(Z), TestFunction(Z)
    phi, sol = Function(Z), Function(Z)
    phi.subfunctions[0].interpolate(as_vector([0, 0, sin(pi * X[0]) * sin(pi * X[1])]))
    problem = LinearVariationalProblem(stiffness(trial, W), mass(phi, W), sol, bcs=bcs, constant_jacobian=True)
    iteration = LinearVariationalSolver(problem, solver_parameters=solver)
    for k in range(6):
        iteration.solve()
        omega = np.sqrt(assemble(mass(phi, sol)) / assemble(mass(sol, sol)))
        phi.assign(sol / float(abs(sol.subfunctions[0].dat.data_ro).max()))
    return Z.dim(), omega / t


if __name__ == "__main__":
    for name, degree in cases:
        rows = [["slenderness", "n", "N", "omega"]]
        for s in slenderness:
            for n in meshes:
                rows.append([s, n, *first_frequency(n, 1 / s, degree)])
            print(f"{name:12s} L/t = {s:8.1f}   omega L^2/t: " + " ".join(f"{r[3]:.5g}" for r in rows[-len(meshes):]), flush=True)
        with open(f"data/{name}.csv", "w", newline="") as f:
            csv.writer(f).writerows(rows)
