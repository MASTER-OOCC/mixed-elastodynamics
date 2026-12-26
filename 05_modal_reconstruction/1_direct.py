"""
Clamped strip under a sudden load: DIRECT time integration
==========================================================
A strip of 10 x 1 x 0.1 m, clamped at one end, receives at t = 0 a uniform load that remains constant.
        (w, rho u'') + C(w, u') + K(w, u)  =  F(w)                     (paper, Eq. 55)
with Rayleigh damping, 2 % in the first and in the fifth bending modes. The trapezoidal rule is used with
2000 steps per period of the first mode, about 35 steps in the period of the fifth one.

The mixed (u, s) and the irreducible Q1 formulations are computed on the same mesh. The results are the
deflection of the tip, the bending moment and the elastic shear force at the support.

Run:      python 1_direct.py
Output:   data/direct_mixed.csv, data/direct_q1.csv
Units:    m, s, GPa (forces in GN)
"""
import csv
import numpy as np
from firedrake import *

# ------------------------------------------------------------------ data of the problem
L, width, b = 10.0, 1.0, 0.1                      # strip clamped at x = 0
E, nu, rho = 200.0, 0.0, 8.0e-6                   # 200 GPa, 8000 kg/m^3
q = 1.0e-7                                        # pressure, 100 Pa
mu = E / (2 * (1 + nu))
lam = E * nu / ((1 + nu) * (1 - 2 * nu))
beta = np.array([1.87510407, 4.69409113, 7.85475744, 10.99554073, 14.13716839])
beam = (beta / L)**2 * np.sqrt(E * b**2 / (12 * rho))                 # frequencies of the beam theory [rad/s]
T1 = float(2 * np.pi / beam[0])
aR = float(2 * 0.02 * beam[0] * beam[4] / (beam[0] + beam[4]))             # Rayleigh: 2 % in modes 1 and 5
bR = float(2 * 0.02 / (beam[0] + beam[4]))

mesh = BoxMesh(40, 1, 2, L, width, b, hexahedral=True)
X = SpatialCoordinate(mesh)
quadrature = {"quadrature_degree": 3}
dx, ds = Measure("dx", mesh, metadata=quadrature), Measure("ds", mesh, metadata=quadrature)
V = VectorFunctionSpace(mesh, "CG", 1)
S = TensorFunctionSpace(mesh, "CG", 1, symmetry=True)
nodes = Function(V).interpolate(X).dat.data_ro
tip = nodes[:, 0] > L - 1e-9


def eps(u):                                       # strain
    return sym(grad(u))


def elastic(e):                                   # C : e
    return lam * tr(e) * Identity(3) + 2 * mu * e


def compliance(s):                                # C^-1 : s
    return (s - nu / (1 + nu) * tr(s) * Identity(3)) / (2 * mu)


def formulation(name):
    """Space, support, mass and stiffness of the mixed (u, s) and of the irreducible (u) formulations."""
    if name == "mixed":
        Z = V * S
        mass = lambda U, W: rho * inner(split(U)[0], split(W)[0]) * dx
        stiffness = lambda U, W: (inner(split(U)[1], eps(split(W)[0])) + inner(eps(split(U)[0]), split(W)[1])
                                  - inner(compliance(split(U)[1]), split(W)[1])) * dx
        return Z, DirichletBC(Z.sub(0), 0, 1), mass, stiffness
    return (V, DirichletBC(V, 0, 1), lambda U, W: rho * inner(U, W) * dx,
            lambda U, W: inner(elastic(eps(U)), eps(W)) * dx)


# virtual displacement of the support: vertical and equal to 1 in the clamped nodes, zero in the others
support = Function(V)
support.dat.data[nodes[:, 0] < 1e-9, 2] = 1.0


def response(U):
    """Deflection of the tip, base moment and base shear of a solution or of a mode."""
    u = U.subfunctions[0]
    s = U.subfunctions[1] if len(U.subfunctions) == 2 else elastic(eps(u))     # mixed: the stress is an unknown
    return [u.dat.data_ro[tip, 2].mean(), assemble(-(X[2] - b / 2) * s[0, 0] * ds(1)),
            -assemble(inner(s, eps(support)) * dx)]


solver = {"mat_type": "aij", "ksp_type": "preonly",            # factorization, computed once
          "pc_type": "cholesky", "pc_factor_mat_solver_type": "mumps", "mat_mumps_icntl_14": 200}
dt, n_steps = T1 / 2000, 3000                                  # final time 1.5 T1

for name in ("mixed", "q1"):
    Z, bc, mass, stiffness = formulation(name)
    trial, W = TrialFunction(Z), TestFunction(Z)
    w = split(W)[0] if name == "mixed" else W
    U_new, U_n, V_n, A_n = Function(Z), Function(Z), Function(Z), Function(Z)
    ha, hv = Function(Z), Function(Z)

    # Trapezoidal rule:  A_new = 4/dt^2 U_new - h_a ,   V_new = 2/dt U_new - h_v
    c1, c2 = 4 / dt**2 + 2 * aR / dt, 1 + 2 * bR / dt
    step = LinearVariationalSolver(
        LinearVariationalProblem(c1 * mass(trial, W) + c2 * stiffness(trial, W),
                                 q / b * w[2] * dx + mass(ha, W) + aR * mass(hv, W) + bR * stiffness(hv, W),
                                 U_new, bcs=bc, constant_jacobian=True), solver_parameters=solver)
    a_0 = Function(V)                                                # initial acceleration
    solve(rho * inner(TrialFunction(V), TestFunction(V)) * dx == q / b * TestFunction(V)[2] * dx, a_0,
          bcs=DirichletBC(V, 0, 1), solver_parameters=solver)
    A_n.subfunctions[0].assign(a_0)

    history = [[0.0, 0.0, 0.0, 0.0]]
    for k in range(1, n_steps + 1):
        ha.assign(4 / dt**2 * U_n + 4 / dt * V_n + A_n)
        hv.assign(2 / dt * U_n + V_n)
        step.solve()
        A_n.assign(4 / dt**2 * U_new - ha)
        V_n.assign(2 / dt * U_new - hv)
        U_n.assign(U_new)
        history.append([k * dt / T1, *response(U_n)])
    np.savetxt(f"data/direct_{name}.csv", history, delimiter=",", header="t_over_T1,tip_m,moment_GNm,shear_GN", comments="")
    print(name, "maxima (tip, moment, shear):", np.abs(np.array(history)[:, 1:]).max(axis=0), flush=True)
