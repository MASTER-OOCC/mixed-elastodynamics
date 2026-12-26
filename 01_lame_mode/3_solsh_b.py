"""
Lamé mode with the solid-shell element SOLSH-B (ANS + EAS7)
===========================================================
Q1 displacement plus two corrections of the strain, both local to the element:

    ANS    the transverse shear strains are evaluated at the center of the element in the
           directions in which linear shape functions cannot represent bending;
    EAS7   seven discontinuous parameters alpha per element enrich the thickness strain (3)
           and the membrane strains (4).

Find (u, alpha) such that, for every test function (w, beta):
        (w, rho u'')  +  (E(w, beta), C : E(u, alpha))  = 0            (paper, Appendix D)

The mesh is regular and aligned with the axes, and the formulas are those of Section D.3 of the
paper. For distorted elements the general expressions of Sections D.1 and D.2 are needed. In this
problem there is no bending: the ANS correction is present but not active.

Run:      python 3_solsh_b.py
Output:   data/solsh_b.csv, data/paraview/solsh_b.pvd
Units:    m, ms, GPa, t/m^3
"""
import csv
import numpy as np
from firedrake import *

# ------------------------------------------------------------------ data of the problem
a, b = 1.0, 0.1                                   # side and thickness of the plate
E, nu, rho = 200.0, 0.3, 7.85                     # steel
mu = E / (2 * (1 + nu))
lam = E * nu / ((1 + nu) * (1 - 2 * nu))
omega = float(np.sqrt(2) * np.pi / a * np.sqrt(mu / rho))   # exact frequency [rad/ms]
T = 2 * np.pi / omega                                       # exact period [ms]

meshes = [4, 8, 16, 32, 64]                       # elements per side
dt, n_steps = T / 3200, 400                       # final time: T/8

solver = {"mat_type": "aij", "ksp_type": "preonly",            # factorization, computed once
          "pc_type": "cholesky", "pc_factor_mat_solver_type": "mumps"}


def symmetric(e11, e22, e33, e12, e13, e23):
    return as_matrix([[e11, e12, e13], [e12, e22, e23], [e13, e23, e33]])


results = []
for n in meshes:
    # -------------------------------------------------------------- mesh and spaces
    mesh = BoxMesh(n, n, 1, a, a, b, hexahedral=True)
    X = SpatialCoordinate(mesh)
    dx = Measure("dx", mesh, metadata={"quadrature_degree": 3})      # 2 x 2 x 2 Gauss points

    V = VectorFunctionSpace(mesh, "CG", 1)                           # displacement
    A = VectorFunctionSpace(mesh, "DG", 0, dim=7)                    # enhanced parameters
    Z = V * A
    u, alpha = TrialFunctions(Z)
    w, beta = TestFunctions(Z)

    # distance to the center of the element, d = (dx, dy, dz), and local coordinates in [-1, 1]
    center = Function(VectorFunctionSpace(mesh, "DG", 0)).interpolate(X)
    d = X - center
    xi, eta, zeta = 2 * d[0] / (a / n), 2 * d[1] / (a / n), 2 * d[2] / b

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

    def stress(e):                                                   # C : e
        return lam * tr(e) * Identity(3) + 2 * mu * e

    def system(c):
        """Symmetric form  c (w, rho u) + (E(w, beta), C : E(u, alpha))."""
        return (c * rho * inner(u, w) + inner(stress(strain(u, alpha)), strain(w, beta))) * dx

    mode = as_vector([cos(pi * X[0] / a) * sin(pi * X[1] / a),       # exact mode
                      -sin(pi * X[0] / a) * cos(pi * X[1] / a), 0])

    # -------------------------------------------------------------- 1. frequency
    # Inverse iteration: (K - omega^2 M) phi_new = M phi_old. The exact mode is the first guess.
    phi = Function(V).interpolate(mode)
    sol = Function(Z)
    iteration = LinearVariationalSolver(
        LinearVariationalProblem(system(-omega**2), rho * inner(phi, w) * dx, sol,
                                 constant_jacobian=True), solver_parameters=solver)
    for k in range(4):
        iteration.solve()
        phi_h, alpha_h = sol.subfunctions
        phi.assign(phi_h * (a * a * b / 2) / assemble(inner(phi_h, mode) * dx))    # unit amplitude
    strain_h = strain(phi_h, alpha_h)
    omega_h = np.sqrt(assemble(inner(stress(strain_h), strain_h) * dx)
                      / assemble(rho * inner(phi_h, phi_h) * dx))

    # -------------------------------------------------------------- 2. free vibration
    # Trapezoidal rule (Newmark, beta = 1/4, gamma = 1/2):  u'' = 4/dt^2 (u_new - u_pred)
    U = Function(Z)                                                  # (u, alpha) at the new time
    u_n = Function(V).interpolate(mode)
    v_n = Function(V)
    a_n = Function(V).interpolate(-omega**2 * mode)
    u_pred = Function(V)
    step = LinearVariationalSolver(
        LinearVariationalProblem(system(4 / dt**2), 4 / dt**2 * rho * inner(u_pred, w) * dx, U,
                                 constant_jacobian=True), solver_parameters=solver)
    for k in range(n_steps):
        u_pred.assign(u_n + dt * v_n + dt**2 / 4 * a_n)
        step.solve()
        a_new = Function(V).assign(4 / dt**2 * (U.subfunctions[0] - u_pred))
        v_n.assign(v_n + dt / 2 * (a_n + a_new))
        u_n.assign(U.subfunctions[0])
        a_n.assign(a_new)

    # -------------------------------------------------------------- errors
    u_exact = float(np.cos(omega * n_steps * dt)) * mode
    dxe = Measure("dx", mesh, metadata={"quadrature_degree": 9})
    err_u = np.sqrt(assemble(inner(u_n - u_exact, u_n - u_exact) * dxe)
                    / assemble(inner(u_exact, u_exact) * dxe))
    err_w = abs(omega_h / omega - 1)
    results.append([n, Z.dim(), err_u, err_w])
    print(f"n = {n:3d}   unknowns = {Z.dim():6d}   error of u = {err_u:.3e}   error of omega = {err_w:.3e}",
          flush=True)

    if n == 16:
        phi.rename("mode")
        VTKFile("data/paraview/solsh_b.pvd").write(phi)

with open("data/solsh_b.csv", "w", newline="") as f:
    csv.writer(f).writerows([["n", "unknowns", "error_u", "error_omega"]] + results)
