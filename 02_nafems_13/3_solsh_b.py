"""
Simply supported thin plate, L/t = 200: solid-shell element SOLSH-B (ANS + EAS7)
=================================================================================
        (w, rho u'') + C(w, u') + (E(w, beta), C : E(u, alpha))  =  F(w)     (paper, Appendix D)
with the damping  C(w, u') = aR (w, rho u') + bR (E(w, beta), C : E(u', alpha')).

The mesh is regular, and the formulas of Section D.3 of the paper are used. Here the ANS correction
of the shear is active: it removes the locking of the linear element in bending.

For each mesh the script computes
    1. the first natural frequency, by inverse iteration;
    2. the response to a sudden uniform load with Rayleigh damping, by the trapezoidal rule.

Run:      python 3_solsh_b.py
Output:   data/solsh_b.csv, data/solsh_b_history.csv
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


def stress(e):                                    # C : e
    return lam * tr(e) * Identity(3) + 2 * mu * e


def symmetric(e11, e22, e33, e12, e13, e23):
    return as_matrix([[e11, e12, e13], [e12, e22, e23], [e13, e23, e33]])


results = []
for n in meshes:
    # -------------------------------------------------------------- mesh and spaces
    mesh = BoxMesh(n, n, 1, L, L, b, hexahedral=True)
    X = SpatialCoordinate(mesh)
    dx = Measure("dx", mesh, metadata={"quadrature_degree": 3})
    V = VectorFunctionSpace(mesh, "CG", 1)                           # displacement
    A = VectorFunctionSpace(mesh, "DG", 0, dim=7)                    # enhanced parameters
    Z = V * A

    # distance to the center of the element, d = (dx, dy, dz), and local coordinates in [-1, 1]
    middle = Function(VectorFunctionSpace(mesh, "DG", 0)).interpolate(X)
    d = X - middle
    xi, eta, zeta = 2 * d[0] / (L / n), 2 * d[1] / (L / n), 2 * d[2] / b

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


    def mass(U, W):                                                  # (w, rho u)
        return rho * inner(split(U)[0], split(W)[0]) * dx

    def internal(U, W):                                              # (E(w, beta), C : E(u, alpha))
        return inner(stress(strain(*split(U))), strain(*split(W))) * dx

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
        LinearVariationalProblem(internal(trial, W), mass(phi, W), sol, bcs=bcs,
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
        LinearVariationalProblem(c1 * mass(trial, W) + c2 * internal(trial, W),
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

    N = V.dim()
    results.append([n, N, f1, max(w), max(mean)])
    print(f"n = {n:3d}   N = {N:6d}   f1 = {f1:.6f} Hz   maximum = {max(w):.5f} mm   mean = {max(mean):.5f} mm", flush=True)

    if n == 16:                                                      # history and mode for the figures
        np.savetxt("data/solsh_b_history.csv", np.column_stack([np.arange(n_steps + 1) * dt, w]),
                   delimiter=",", header="t_s,w_mm", comments="")

with open("data/solsh_b.csv", "w", newline="") as f:
    csv.writer(f).writerows([["n", "N", "f1_Hz", "max_mm", "max_mean_mm"]] + results)
