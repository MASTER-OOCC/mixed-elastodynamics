"""
Influence of the slenderness: MIXED formulation (u, sigma)
==========================================================
        (eps(w), s + s~)                      =  omega^2 (w, u)        (paper, Eq. 33)
        (g, eps(u)) - (g, C^-1 : (s + s~))    =  0
with the stress subscale  s~ = tau P'(C : eps(u) - s).  Three choices of tau are compared:
        tau = 0               without stabilization
        tau = c               constant, c = 0.001
        tau = c h_min / L0    proportional to the thickness of the element, c = 0.001 and L0 = L/10
If tau is uniform, the residual of the exact solution is already orthogonal and  s~ = tau (C : eps(u) - s).

For each slenderness L/t and each mesh the script computes the first natural frequency by inverse
iteration, K phi_new = M phi_old. The result is dimensionless, omega L^2/t sqrt(rho/E), so that the
relative error does not depend on the material: side L = 1, E = 1, rho = 1.

Run:      python 1_mixed.py
Output:   data/mixed.csv, data/mixed_constant.csv, data/mixed_thickness.csv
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

cases = [("mixed", lambda t: 0.0), ("mixed_constant", lambda t: 1e-3), ("mixed_thickness", lambda t: 1e-3 * (t / 2) / 0.1)]


def eps(u):                                       # strain
    return sym(grad(u))


def elastic(e):                                   # C : e
    return lam * tr(e) * Identity(3) + 2 * mu * e


def compliance(s):                                # C^-1 : s
    return (s - nu / (1 + nu) * tr(s) * Identity(3)) / (2 * mu)


def first_frequency(n, t, tau):
    """Degrees of freedom and omega L^2/t with n x n x 2 elements."""
    mesh = BoxMesh(n, n, 2, 1, 1, t, hexahedral=True)
    X = SpatialCoordinate(mesh)
    dx = Measure("dx", mesh, metadata={"quadrature_degree": 3})
    Z = VectorFunctionSpace(mesh, "CG", 1) * TensorFunctionSpace(mesh, "CG", 1, symmetry=True)
    tau = Constant(tau)

    def mass(U, W):                                                  # (w, u)
        return inner(split(U)[0], split(W)[0]) * dx

    def stiffness(U, W):
        (u, s), (w, g) = split(U), split(W)
        subscale = tau * (elastic(eps(u)) - s)
        return (inner(s, eps(w)) + inner(eps(u), g) - inner(compliance(s), g)
                + inner(subscale, eps(w) - compliance(g))) * dx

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
    return Z.dim(), omega / t


if __name__ == "__main__":
    for name, tau in cases:
        rows = [["slenderness", "n", "N", "omega"]]
        for s in slenderness:
            for n in meshes:
                rows.append([s, n, *first_frequency(n, 1 / s, tau(1 / s))])
            print(f"{name:12s} L/t = {s:8.1f}   omega L^2/t: " + " ".join(f"{r[3]:.5g}" for r in rows[-len(meshes):]), flush=True)
        with open(f"data/{name}.csv", "w", newline="") as f:
            csv.writer(f).writerows(rows)
