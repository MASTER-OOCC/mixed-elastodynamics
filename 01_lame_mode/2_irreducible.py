"""
Lamé mode with the IRREDUCIBLE formulation (u), linear (Q1) and quadratic (Q2) hexahedra
========================================================================================
Find u such that, for every test function w:
        (w, rho u'')  +  (eps(w), C : eps(u))  = 0                     (paper, Eq. 21)

The two computations of 1_mixed.py are repeated here: natural frequency by inverse iteration and
free vibration up to t = T/8 with the trapezoidal rule.

Run:      python 2_irreducible.py
Output:   data/q1.csv, data/q2.csv, data/paraview/q1.pvd, data/paraview/q2.pvd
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

meshes = {1: [4, 8, 16, 32, 64],                  # elements per side for each degree
          2: [4, 8, 16, 32]}
dt, n_steps = T / 3200, 400                       # final time: T/8

solver = {"mat_type": "aij", "ksp_type": "preonly",            # factorization, computed once
          "pc_type": "cholesky", "pc_factor_mat_solver_type": "mumps"}


def eps(u):                                       # strain
    return sym(grad(u))


def stress(u):                                    # C : eps(u)
    return lam * tr(eps(u)) * Identity(3) + 2 * mu * eps(u)


for degree in (1, 2):
    results = []
    for n in meshes[degree]:
        # ---------------------------------------------------------- mesh and space
        mesh = BoxMesh(n, n, 1, a, a, b, hexahedral=True)
        x, y, z = SpatialCoordinate(mesh)
        dx = Measure("dx", mesh, metadata={"quadrature_degree": 2 * degree + 1})

        V = VectorFunctionSpace(mesh, "CG", degree)
        u, w = TrialFunction(V), TestFunction(V)

        mode = as_vector([cos(pi * x / a) * sin(pi * y / a),         # exact mode
                          -sin(pi * x / a) * cos(pi * y / a), 0])

        def system(c):
            """Symmetric form  c (w, rho u) + (eps(w), C : eps(u))."""
            return (c * rho * inner(u, w) + inner(stress(u), eps(w))) * dx

        # ---------------------------------------------------------- 1. frequency
        # Inverse iteration: (K - omega^2 M) phi_new = M phi_old. The exact mode is the first guess.
        phi = Function(V).interpolate(mode)
        phi_h = Function(V)
        iteration = LinearVariationalSolver(
            LinearVariationalProblem(system(-omega**2), rho * inner(phi, w) * dx, phi_h,
                                     constant_jacobian=True), solver_parameters=solver)
        for k in range(4):
            iteration.solve()
            phi.assign(phi_h * (a * a * b / 2) / assemble(inner(phi_h, mode) * dx))    # unit amplitude
        omega_h = np.sqrt(assemble(inner(stress(phi), eps(phi)) * dx)
                          / assemble(rho * inner(phi, phi) * dx))

        # ---------------------------------------------------------- 2. free vibration
        # Trapezoidal rule (Newmark, beta = 1/4, gamma = 1/2):  u'' = 4/dt^2 (u_new - u_pred)
        u_new = Function(V)
        u_n = Function(V).interpolate(mode)
        v_n = Function(V)
        a_n = Function(V).interpolate(-omega**2 * mode)
        u_pred = Function(V)
        step = LinearVariationalSolver(
            LinearVariationalProblem(system(4 / dt**2), 4 / dt**2 * rho * inner(u_pred, w) * dx, u_new,
                                     constant_jacobian=True), solver_parameters=solver)
        for k in range(n_steps):
            u_pred.assign(u_n + dt * v_n + dt**2 / 4 * a_n)
            step.solve()
            a_new = Function(V).assign(4 / dt**2 * (u_new - u_pred))
            v_n.assign(v_n + dt / 2 * (a_n + a_new))
            u_n.assign(u_new)
            a_n.assign(a_new)

        # ---------------------------------------------------------- errors
        u_exact = float(np.cos(omega * n_steps * dt)) * mode
        dxe = Measure("dx", mesh, metadata={"quadrature_degree": 9})
        err_u = np.sqrt(assemble(inner(u_n - u_exact, u_n - u_exact) * dxe)
                        / assemble(inner(u_exact, u_exact) * dxe))
        err_w = abs(omega_h / omega - 1)
        results.append([n, V.dim(), err_u, err_w])
        print(f"Q{degree}   n = {n:3d}   unknowns = {V.dim():6d}   error of u = {err_u:.3e}   "
              f"error of omega = {err_w:.3e}", flush=True)

        if n == 16:
            phi.rename("mode")
            VTKFile(f"data/paraview/q{degree}.pvd").write(phi)

    with open(f"data/q{degree}.csv", "w", newline="") as f:
        csv.writer(f).writerows([["n", "unknowns", "error_u", "error_omega"]] + results)
