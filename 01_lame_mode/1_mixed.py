"""
Lamé mode with the MIXED displacement-stress formulation (u, sigma)
===================================================================
Linear interpolation of both fields on hexahedra, continuous stress, no stabilization.

Find (u, s) such that, for every test function (w, g):
        (w, rho u'')  +  (eps(w), s)             = 0        momentum       (paper, Eq. 23)
        (g, eps(u))   -  (g, C^-1 : s)           = 0        constitutive   (paper, Eq. 24)

For each mesh the script computes
    1. the natural frequency, by inverse iteration;
    2. the free vibration up to t = T/8, with the trapezoidal rule and a very small time step,
       so that only the error of the spatial discretization is seen.

Run:      python 1_mixed.py
Output:   data/mixed.csv, data/mixed_mode.csv (deformed shape), data/paraview/mixed.pvd
Units:    m, ms, GPa, t/m^3
"""
import csv
import numpy as np
from firedrake import *

# ------------------------------------------------------------------ data of the problem
a, b = 1.0, 0.1                                   # side and thickness of the plate
E, nu, rho = 200.0, 0.3, 7.85                     # steel
mu = E / (2 * (1 + nu))
omega = float(np.sqrt(2) * np.pi / a * np.sqrt(mu / rho))   # exact frequency [rad/ms]
T = 2 * np.pi / omega                                       # exact period [ms]

meshes = [4, 8, 16, 32, 64]                       # elements per side
dt, n_steps = T / 3200, 400                       # final time: T/8

solver = {"mat_type": "aij", "ksp_type": "preonly",            # LDL^T factorization, computed once
          "pc_type": "cholesky", "pc_factor_mat_solver_type": "mumps"}


def eps(u):                                       # strain
    return sym(grad(u))


def compliance(s):                                # C^-1 : s
    return (s - nu / (1 + nu) * tr(s) * Identity(3)) / (2 * mu)


results = []
for n in meshes:
    # -------------------------------------------------------------- mesh and spaces
    mesh = BoxMesh(n, n, 1, a, a, b, hexahedral=True)
    x, y, z = SpatialCoordinate(mesh)
    dx = Measure("dx", mesh, metadata={"quadrature_degree": 3})      # 2 x 2 x 2 Gauss points

    V = VectorFunctionSpace(mesh, "CG", 1)                           # displacement
    S = TensorFunctionSpace(mesh, "CG", 1, symmetry=True)            # stress
    Z = V * S
    u, s = TrialFunctions(Z)
    w, g = TestFunctions(Z)

    mode = as_vector([cos(pi * x / a) * sin(pi * y / a),             # exact mode
                      -sin(pi * x / a) * cos(pi * y / a), 0])

    def system(c):
        """Symmetric form  c (w, rho u) + (eps(w), s) + (g, eps(u)) - (g, C^-1 : s)."""
        return (c * rho * inner(u, w) + inner(s, eps(w))
                + inner(eps(u), g) - inner(compliance(s), g)) * dx

    # -------------------------------------------------------------- 1. frequency
    # Inverse iteration: (K - omega^2 M) phi_new = M phi_old. The exact mode is the first guess.
    phi = Function(V).interpolate(mode)
    sol = Function(Z)
    iteration = LinearVariationalSolver(
        LinearVariationalProblem(system(-omega**2), rho * inner(phi, w) * dx, sol,
                                 constant_jacobian=True), solver_parameters=solver)
    for k in range(4):
        iteration.solve()
        phi_h, psi_h = sol.subfunctions
        phi.assign(phi_h * (a * a * b / 2) / assemble(inner(phi_h, mode) * dx))    # unit amplitude
    omega_h = np.sqrt(assemble(inner(psi_h, compliance(psi_h)) * dx)
                      / assemble(rho * inner(phi_h, phi_h) * dx))

    # -------------------------------------------------------------- 2. free vibration
    # Trapezoidal rule (Newmark, beta = 1/4, gamma = 1/2):  u'' = 4/dt^2 (u_new - u_pred)
    U = Function(Z)                                                  # (u, s) at the new time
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

    if n == 16:                                                      # deformed shape, for the figure
        nodes = Function(V).interpolate(SpatialCoordinate(mesh)).dat.data_ro
        np.savetxt("data/mixed_mode.csv", np.hstack([nodes, phi.dat.data_ro]), delimiter=",",
                   header="x,y,z,ux,uy,uz", comments="")
        phi.rename("mode"); stress = Function(S, name="stress").assign(psi_h)
        VTKFile("data/paraview/mixed.pvd").write(phi, stress)

with open("data/mixed.csv", "w", newline="") as f:
    csv.writer(f).writerows([["n", "unknowns", "error_u", "error_omega"]] + results)
