"""
Lamé mode: time integrators and viscous damping, mixed and irreducible (Q1) formulations
========================================================================================
The vibration starts from the mode of the DISCRETE model, computed by inverse iteration. The
solution is then a single oscillator, u_h(x, t) = q(t) phi_h(x), and any difference with the exact
q(t) is produced by the time integrator. The mesh does not matter.

Every implicit scheme gives the acceleration and the velocity at the new time as
        A_new = C/dt^2 U_new - h_a ,       V_new = Cv/dt U_new - h_v              (paper, Eq. 37)
where h_a and h_v only contain known values. In the mixed formulation U = (u, s) is the complete
vector of unknowns, so the rate of the stress is obtained with the same formulas.

    1. period error and numerical damping of BDF1, BDF2, trapezoidal rule, Newmark and HHT
    2. evolution of the energy, without viscous damping
    3. Rayleigh damping, 5 % at omega and at 3 omega

Run:      python 4_time_integrators.py
Output:   data/integrators.csv, data/energy.csv, data/rayleigh.csv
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

n = 8                                             # elements per side
mesh = BoxMesh(n, n, 1, a, a, b, hexahedral=True)
x, y, z = SpatialCoordinate(mesh)
dx = Measure("dx", mesh, metadata={"quadrature_degree": 3})
mode = as_vector([cos(pi * x / a) * sin(pi * y / a), -sin(pi * x / a) * cos(pi * y / a), 0])

solver = {"mat_type": "aij", "ksp_type": "preonly",            # factorization, computed once
          "pc_type": "cholesky", "pc_factor_mat_solver_type": "mumps"}

#            name          family     parameters
schemes = {"BDF1":        ("BDF",     (1.0, -1.0, 0.0)),
           "BDF2":        ("BDF",     (1.5, -2.0, 0.5)),
           "Trapezoidal": ("Newmark", (0.5, 0.0)),             # gamma, alpha
           "Newmark":     ("Newmark", (0.6, 0.0)),
           "HHT":         ("Newmark", (0.6, -0.1))}


# ------------------------------------------------------------------ the two formulations
def eps(u):
    return sym(grad(u))


def compliance(s):                                # C^-1 : s
    return (s - nu / (1 + nu) * tr(s) * Identity(3)) / (2 * mu)


V = VectorFunctionSpace(mesh, "CG", 1)
S = TensorFunctionSpace(mesh, "CG", 1, symmetry=True)
spaces = {"mixed": V * S, "Q1": V}


def disp(name, U):                                # displacement of the vector of unknowns
    return split(U)[0] if name == "mixed" else U


def stress(name, U):                              # stress: an unknown, or computed from u
    if name == "mixed":
        return split(U)[1]
    return lam * tr(eps(U)) * Identity(3) + 2 * mu * eps(U)


def mass(name, U, W):                             # (w, rho u)
    return rho * inner(disp(name, U), disp(name, W)) * dx


def internal(name, U, W):                         # (eps(w), s)
    return inner(stress(name, U), eps(disp(name, W))) * dx


def constitutive(name, U, W):                     # (g, eps(u)) - (g, C^-1 : s), only in the mixed one
    if name == "mixed":
        s, g = split(U)[1], split(W)[1]
        return inner(eps(split(U)[0]) - compliance(s), g) * dx
    return 0


def discrete_mode(name):
    """Mode of the discrete model with unit amplitude, and its frequency (inverse iteration)."""
    Z = spaces[name]
    U, W, phi = TrialFunction(Z), TestFunction(Z), Function(Z)
    old = Function(V).interpolate(mode)
    form = -omega**2 * mass(name, U, W) + internal(name, U, W) + constitutive(name, U, W)
    for k in range(4):
        solve(form == rho * inner(old, disp(name, W)) * dx, phi, solver_parameters=solver)
        u_h = phi.subfunctions[0]
        scale = float((a * a * b / 2) / assemble(inner(u_h, mode) * dx))
        phi.assign(scale * phi)
        old.assign(phi.subfunctions[0])
    return phi, float(np.sqrt(assemble(internal(name, phi, phi)) / assemble(mass(name, phi, phi))))


# ------------------------------------------------------------------ time integration
def vibrate(name, scheme, steps_per_period, periods, damping=(0.0, 0.0), energy=False):
    """Free vibration from u = phi_h, u' = 0. Returns t/T, q(t) and, if asked, E(t)/E(0)."""
    phi, w_h = modes[name]
    aR, bR = damping
    dt = 2 * np.pi / w_h / steps_per_period
    family, p = schemes[scheme]

    Z = spaces[name]
    W, U_new = TestFunction(Z), Function(Z)
    ha, hv = Function(Z), Function(Z)                                # known values of the scheme
    Un = Function(Z).assign(phi)                                     # state at t_n
    Vn = Function(Z)
    An = Function(Z).assign(-w_h**2 * phi)

    if family == "BDF":
        a0, a1, a2 = p
        C, Cv, alpha = a0**2, a0, 0.0
        Uo = Function(Z).assign(float(np.cos(w_h * dt)) * phi)       # state at t = -dt (exact)
        Vo = Function(Z).assign(float(w_h * np.sin(w_h * dt)) * phi)
    else:
        gamma, alpha = p
        beta = (gamma + 0.5)**2 / 4
        C, Cv = 1 / beta, gamma / beta

    # Equation of motion at the new time (paper, Eqs. 43 and 55); alpha = 0 except in HHT.
    # The constitutive equation is multiplied by c2 to keep the matrix symmetric.
    U = TrialFunction(Z)
    c1 = C / dt**2 + (1 + alpha) * aR * Cv / dt
    c2 = (1 + alpha) * (1 + bR * Cv / dt)
    left = c1 * mass(name, U, W) + c2 * (internal(name, U, W) + constitutive(name, U, W))
    right = (mass(name, ha, W)
             + (1 + alpha) * (aR * mass(name, hv, W) + bR * internal(name, hv, W))
             + alpha * (internal(name, Un, W) + aR * mass(name, Vn, W) + bR * internal(name, Vn, W)))
    step = LinearVariationalSolver(LinearVariationalProblem(left, right, U_new, constant_jacobian=True),
                                   solver_parameters=solver)

    m_phi = assemble(mass(name, phi, phi))
    q = [1.0]
    E_form = 0.5 * mass(name, Vn, Vn) + 0.5 * internal(name, Un, Un)
    Et = [assemble(E_form)]

    for k in range(steps_per_period * periods):
        # 1. known values
        if family == "BDF":
            hv.assign(-(a1 * Un + a2 * Uo) / dt)
            ha.assign(a0 / dt * hv - (a1 * Vn + a2 * Vo) / dt)
        else:
            ha.assign((Un + dt * Vn) / (beta * dt**2) + (1 - 2 * beta) / (2 * beta) * An)
            hv.assign(gamma * dt * ha - Vn - dt * (1 - gamma) * An)
        # 2. solution
        step.solve()
        # 3. update
        if family == "BDF":
            Uo.assign(Un); Vo.assign(Vn)
        An.assign(C / dt**2 * U_new - ha)
        Vn.assign(Cv / dt * U_new - hv)
        Un.assign(U_new)
        q.append(assemble(mass(name, phi, Un)) / m_phi)
        if energy:
            Et.append(assemble(E_form))

    return np.arange(len(q)) / steps_per_period, np.array(q), np.array(Et) / Et[0]


def period_and_damping(q, steps_per_period):
    """Fit q[k+1] = p1 q[k] - p0 q[k-1]. The roots are z = |z| exp(+-i theta)."""
    q = q[len(q) // 2:]                                              # secondary roots have vanished
    p1, p0 = np.linalg.lstsq(np.column_stack([q[1:-1], -q[:-2]]), q[2:], rcond=None)[0]
    theta = np.arccos(p1 / (2 * np.sqrt(p0)))
    return 2 * np.pi / steps_per_period / theta, -0.5 * np.log(p0) / theta


modes = {name: discrete_mode(name) for name in spaces}               # phi_h and omega_h

# ------------------------------------------------------------------ 1. period error and damping
rows = [["formulation", "scheme", "steps_per_period", "period_error", "damping", "error_q"]]
for name in ("mixed", "Q1"):
    for scheme in schemes:
        for N in (10, 20, 40, 80, 160):
            t, q, _ = vibrate(name, scheme, N, periods=2)
            T_ratio, xi = period_and_damping(q, N)
            error_q = np.abs(q - np.cos(2 * np.pi * t))[:N + 1].max()          # first period
            rows.append([name, scheme, N, T_ratio - 1, xi, error_q])
            print(f"{name:6s} {scheme:12s} {N:4d} steps/period   T_h/T - 1 = {T_ratio - 1:.3e}   "
                  f"xi = {xi:.3e}   error of q = {error_q:.3e}", flush=True)
with open("data/integrators.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)

# ------------------------------------------------------------------ 2. energy, 20 steps per period
rows = [["scheme", "t_over_T", "energy"]]
for scheme in schemes:
    t, q, e = vibrate("mixed", scheme, 20, periods=10, energy=True)
    rows += [[scheme, tk, ek] for tk, ek in zip(t, e)]
    print(f"energy   {scheme:12s} E/E0 after 10 periods = {e[-1]:.6f}   max |E/E0 - 1| = {abs(e - 1).max():.1e}",
          flush=True)
with open("data/energy.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)

# ------------------------------------------------------------------ 3. Rayleigh, 40 steps per period
xi = 0.05
rows = [["formulation", "t_over_T", "q"]]
for name in ("mixed", "Q1"):
    w1 = modes[name][1]
    w2 = 3 * w1
    damping = (2 * xi * w1 * w2 / (w1 + w2), 2 * xi / (w1 + w2))               # alpha_R, beta_R
    t, q, _ = vibrate(name, "Trapezoidal", 40, periods=4, damping=damping)
    rows += [[name, tk, qk] for tk, qk in zip(t, q)]
    theory = xi * (1 - (3 - 4 * xi**2) / 12 * (2 * np.pi / 40)**2)
    T_ratio, xi_h = period_and_damping(q, 40)
    xi_h = xi_h / T_ratio                                                      # decay rate over omega
    print(f"Rayleigh {name:6s} xi prescribed = {xi:.4f}   expected (paper, Eq. 58) = {theory:.5f}   "
          f"measured = {xi_h:.5f}", flush=True)
with open("data/rayleigh.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)
