"""
Simply supported thin plate, L/t = 200: MIXED formulation (u, sigma)
======================================================================
Linear interpolation of both fields, continuous stress, no stabilization:
        (w, rho u'') + C(w, u') + (eps(w), s)  =  F(w)                 (paper, Eq. 55)
        (g, eps(u)) - (g, C^-1 : s)            =  0                    (paper, Eq. 24)
with the damping  C(w, u') = aR (w, rho u') + bR (eps(w), s').

For each mesh the script computes
    1. the first natural frequency, by inverse iteration;
    2. the response to a sudden uniform load with Rayleigh damping, by the trapezoidal rule.

Run:      python 1_mixed.py
Output:   data/mixed.csv, data/mixed_history.csv, data/mixed_mode.csv, data/paraview/mixed.pvd
Units:    m, s, GPa
"""
import csv
import numpy as np
from firedrake import *

# ------------------------------------------------------------------ data of the problem
L, b = 10.0, 0.05                                 # side and thickness of the plate
E, nu, rho = 200.0, 0.3, 8.0e-6                   # 200 GPa, 8000 kg/m^3
q = 1.0e-7                                        # pressure, 100 Pa
aR, bR = 0.299, 1.339e-3                          # Rayleigh coefficients: 2 % in the first mode
mu = E / (2 * (1 + nu))
lam = E * nu / ((1 + nu) * (1 - 2 * nu))

meshes = [4, 8, 16, 32]                           # elements per side
dt, n_steps = 1 / 2.376515 / 200, 285             # T1/200, final time 0.6 s

solver = {"mat_type": "aij", "ksp_type": "preonly",            # factorization, computed once
          "pc_type": "cholesky", "pc_factor_mat_solver_type": "mumps", "mat_mumps_icntl_14": 200}


def eps(u):                                       # strain
    return sym(grad(u))


def compliance(s):                                # C^-1 : s
    return (s - nu / (1 + nu) * tr(s) * Identity(3)) / (2 * mu)


results = []
for n in meshes:
    # -------------------------------------------------------------- mesh and spaces
    mesh = BoxMesh(n, n, 2, L, L, b, hexahedral=True)
    X = SpatialCoordinate(mesh)
    dx = Measure("dx", mesh, metadata={"quadrature_degree": 3})
    V = VectorFunctionSpace(mesh, "CG", 1)                           # displacement
    S = TensorFunctionSpace(mesh, "CG", 1, symmetry=True)            # stress
    Z = V * S

    def mass(U, W):                                                  # (w, rho u)
        return rho * inner(split(U)[0], split(W)[0]) * dx

    def internal(U, W):                                              # (eps(w), s)
        return inner(split(U)[1], eps(split(W)[0])) * dx

    def constitutive(U, W):                                          # (g, eps(u)) - (g, C^-1 : s)
        return inner(eps(split(U)[0]) - compliance(split(U)[1]), split(W)[1]) * dx

    # support: vertical and tangential displacements are zero on the four lateral faces
    bcs = [DirichletBC(Z.sub(0).sub(2), 0, (1, 2, 3, 4)), DirichletBC(Z.sub(0).sub(1), 0, (1, 2)),
           DirichletBC(Z.sub(0).sub(0), 0, (3, 4))]

    trial, W = TrialFunction(Z), TestFunction(Z)
    load = q / b * split(W)[0][2] * dx                                  # pressure, as a uniform body force

    # nodes of the vertical line through the center of the plate
    nodes = Function(V).interpolate(X).dat.data_ro
    center = np.hypot(nodes[:, 0] - L / 2, nodes[:, 1] - L / 2) < 1e-6

    # -------------------------------------------------------------- 1. frequency
    # Inverse iteration, K phi_new = M phi_old, from the mode of the thin plate theory
    phi, sol = Function(Z), Function(Z)
    phi.subfunctions[0].interpolate(as_vector([0, 0, sin(pi * X[0] / L) * sin(pi * X[1] / L)]))
    iteration = LinearVariationalSolver(
        LinearVariationalProblem(internal(trial, W) + constitutive(trial, W), mass(phi, W), sol, bcs=bcs,
                                 constant_jacobian=True), solver_parameters=solver)
    for k in range(6):
        iteration.solve()
        omega = np.sqrt(assemble(mass(phi, sol)) / assemble(mass(sol, sol)))
        phi.assign(sol / float(sol.subfunctions[0].dat.data_ro[center, 2].mean()))
    f1 = omega / (2 * np.pi)

    # -------------------------------------------------------------- 2. sudden load
    # Trapezoidal rule:  A_new = 4/dt^2 U_new - h_a ,   V_new = 2/dt U_new - h_v
    U_new, U_n, V_n, A_n = Function(Z), Function(Z), Function(Z), Function(Z)
    ha, hv = Function(Z), Function(Z)
    c1, c2 = 4 / dt**2 + 2 * aR / dt, 1 + 2 * bR / dt
    step = LinearVariationalSolver(
        LinearVariationalProblem(c1 * mass(trial, W) + c2 * (internal(trial, W) + constitutive(trial, W)),
                                 load + mass(ha, W) + aR * mass(hv, W) + bR * internal(hv, W),
                                 U_new, bcs=bcs, constant_jacobian=True), solver_parameters=solver)
    a_0 = Function(V)                                                # initial acceleration
    solve(rho * inner(TrialFunction(V), TestFunction(V)) * dx == q / b * TestFunction(V)[2] * dx, a_0,
          bcs=[DirichletBC(V.sub(2), 0, (1, 2, 3, 4))], solver_parameters=solver)
    A_n.subfunctions[0].assign(a_0)

    vertical = as_vector([0, 0, 1])
    w, mean = [0.0], [0.0]                                           # center and average over the plate
    for k in range(n_steps):
        ha.assign(4 / dt**2 * U_n + 4 / dt * V_n + A_n)
        hv.assign(2 / dt * U_n + V_n)
        step.solve()
        A_n.assign(4 / dt**2 * U_new - ha)
        V_n.assign(2 / dt * U_new - hv)
        U_n.assign(U_new)
        w.append(1e3 * U_n.subfunctions[0].dat.data_ro[center, 2].mean())        # [mm]
        mean.append(1e3 * assemble(inner(U_n.subfunctions[0], vertical) * dx) / (L * L * b))

    N = Z.dim()
    results.append([n, N, f1, max(w), max(mean)])
    print(f"n = {n:3d}   N = {N:6d}   f1 = {f1:.6f} Hz   maximum = {max(w):.5f} mm   mean = {max(mean):.5f} mm", flush=True)

    if n == 16:                                                      # history and mode for the figures
        np.savetxt("data/mixed_history.csv", np.column_stack([np.arange(n_steps + 1) * dt, w]),
                   delimiter=",", header="t_s,w_mm", comments="")
        top = nodes[:, 2] > b - 1e-9
        np.savetxt("data/mixed_mode.csv", np.column_stack([nodes[top, :2], phi.subfunctions[0].dat.data_ro[top, 2]]),
                   delimiter=",", header="x,y,w", comments="")
        VTKFile("data/paraview/mixed.pvd").write(phi.subfunctions[0], phi.subfunctions[1])

with open("data/mixed.csv", "w", newline="") as f:
    csv.writer(f).writerows([["n", "N", "f1_Hz", "max_mm", "max_mean_mm"]] + results)
