"""
Energy dissipated by the orthogonal projection of the stress subscale (OSGS)
============================================================================
Mixed formulation (u, s) of a simply supported thin plate, stabilized with the stress subscale

        s~ = tau ( r - pi ) ,      r = C : eps(u) - s ,      pi = P^h(r)        (paper, Eq. 32)

    consistent    the time step is repeated until pi is the projection of the present residual;
    single pass   pi is computed with the previous time step, and each step is solved once.

There is no viscous damping, and the trapezoidal rule conserves the energy. Any loss is therefore
produced by the projection. The vibration starts from the first mode of the discrete model.

The plate is meshed with elements of different size in its plane and the same thickness. tau is
        "thickness"   c * h_min / L0       the same in all the elements
        "volume"      c * Vol^(1/3) / L0   different in each element
with L0 such that the mean value of tau is c.

Run:      python 1_dissipation.py
Output:   data/dissipation.csv, data/energy.csv, data/iterations.csv, data/mesh.csv
Units:    m, s, GPa
"""
import csv
import numpy as np
from firedrake import *

# ------------------------------------------------------------------ data of the problem
L, b = 10.0, 0.05                                 # side and thickness of the plate
E, nu, rho = 200.0, 0.3, 8.0e-6                   # 200 GPa, 8000 kg/m^3
mu = E / (2 * (1 + nu))
lam = E * nu / ((1 + nu) * (1 - 2 * nu))
n = 16                                            # elements per side

lu = {"mat_type": "aij", "ksp_type": "preonly",                # factorization, computed once
      "pc_type": "cholesky", "pc_factor_mat_solver_type": "mumps", "mat_mumps_icntl_14": 200}

# ------------------------------------------------------------------ graded mesh and spaces
mesh = BoxMesh(n, n, 2, L, L, b, hexahedral=True)
xyz = mesh.coordinates.dat.data
xyz[:, :2] += 0.6 * L / (2 * np.pi) * np.sin(2 * np.pi * xyz[:, :2] / L)        # sizes up to 4 : 1
X = SpatialCoordinate(mesh)
dx = Measure("dx", mesh, metadata={"quadrature_degree": 3})
V = VectorFunctionSpace(mesh, "CG", 1)
S = TensorFunctionSpace(mesh, "CG", 1, symmetry=True)
Z = V * S
bcs = [DirichletBC(Z.sub(0).sub(2), 0, (1, 2, 3, 4)), DirichletBC(Z.sub(0).sub(1), 0, (1, 2)),
       DirichletBC(Z.sub(0).sub(0), 0, (3, 4))]
(u, s), (w, g) = TrialFunctions(Z), TestFunctions(Z)

volume = CellVolume(mesh)
size = Function(FunctionSpace(mesh, "DG", 0)).interpolate(volume**(1 / 3))
size.assign(size / float(size.dat.data_ro.mean()))                              # Vol^(1/3) / L0


def eps(u):                                       # strain
    return sym(grad(u))


def elastic(e):                                   # C : e
    return lam * tr(e) * Identity(3) + 2 * mu * e


def compliance(s):                                # C^-1 : s
    return (s - nu / (1 + nu) * tr(s) * Identity(3)) / (2 * mu)


# ------------------------------------------------------------------ projection onto the stress space
p = Function(S)


def projector(expression):
    """Solver of  (g, p) = (g, expression)  for all g; p is overwritten."""
    a = inner(TrialFunction(S), TestFunction(S)) * dx
    return LinearVariationalSolver(LinearVariationalProblem(a, inner(expression, TestFunction(S)) * dx, p,
                                                            constant_jacobian=True), solver_parameters=lu)


# ------------------------------------------------------------------ stabilized problem
class Problem:
    """c (w, rho u) + (eps(w), s + s~) + (g, eps(u)) - (g, C^-1 : (s + s~)) = (w, rho h), for a given pi."""

    def __init__(self, tau, c):
        self.U, self.h, self.pi = Function(Z), Function(V), Function(S)
        test = eps(w) - compliance(g)
        a = (c * rho * inner(u, w) + inner(s, eps(w)) + inner(eps(u), g) - inner(compliance(s), g)
             + tau * inner(elastic(eps(u)) - s, test)) * dx
        rhs = (rho * inner(self.h, w) + tau * inner(self.pi, test)) * dx
        self.solver = LinearVariationalSolver(LinearVariationalProblem(a, rhs, self.U, bcs=bcs, constant_jacobian=True),
                                              solver_parameters=lu)
        u_h, s_h = split(self.U)
        self.project = projector(elastic(eps(u_h)) - s_h)

    def solve(self, tolerance=None, history=None):
        """One solution (single pass) or as many as needed until pi does not change (consistent)."""
        for it in range(1, 60):
            self.solver.solve()
            self.project.solve()                                      # p = P^h(r)
            change = norm(p - self.pi) / max(norm(self.U.subfunctions[1]), 1e-300)
            self.pi.assign(p)
            if history is not None:
                history.append(change)
            if tolerance is None or change < tolerance:
                return it


# ------------------------------------------------------------------ energy of the consistent model
u_e, v_e = Function(V), Function(V)
project_e = projector(elastic(eps(u_e)))


def energy(u_n, v_n, tau):
    """1/2 |v|^2_rho + 1/2 K_tau(u, u), with  K_tau = |P^h(C : eps)|^2 + tau |P'(C : eps)|^2."""
    u_e.assign(u_n); v_e.assign(v_n)
    project_e.solve()
    rest = elastic(eps(u_e)) - p
    return 0.5 * assemble((rho * inner(v_e, v_e) + inner(p, compliance(p)) + tau * inner(rest, compliance(rest))) * dx)


def first_mode(tau):
    """First mode of the consistent model, its frequency, and the coefficient chi of the paper (Eq. 67)."""
    problem = Problem(tau, 0.0)
    phi = Function(V).interpolate(as_vector([0, 0, sin(pi * X[0] / L) * sin(pi * X[1] / L)]))
    for k in range(6):
        problem.h.assign(phi)
        problem.solve(1e-13)
        u_h, s_h = problem.U.subfunctions
        omega = float(np.sqrt(assemble(inner(phi, u_h) * dx) / assemble(inner(u_h, u_h) * dx)))
        scale = float(1 / abs(u_h.dat.data_ro[:, 2]).max())
        phi.assign(scale * u_h)
    psi, pi_h = Function(S).assign(scale * s_h), Function(S).assign(scale * problem.pi)
    projector(tau * (elastic(eps(phi)) - psi - pi_h)).solve()         # P^h[ tau P'(C : eps(phi)) ]
    chi = assemble(inner(p, compliance(p)) * dx) / (omega**2 * assemble(rho * inner(phi, phi) * dx))
    return phi, omega, pi_h, chi


def vibrate(tau, mode, steps_per_period, periods, tolerance=None, samples=1):
    """Trapezoidal rule from u = phi. Returns t/T, E/E(0), measured damping and iterations per step."""
    phi, omega, pi_0, _ = mode
    dt = 2 * np.pi / omega / steps_per_period
    problem = Problem(tau, 4 / dt**2)
    problem.pi.assign(pi_0)
    u_n, v_n, a_n = Function(V).assign(phi), Function(V), Function(V).assign(-omega**2 * phi)
    E0, history, iterations = energy(u_n, v_n, tau), [[0.0, 1.0]], []
    for k in range(1, steps_per_period * periods + 1):
        problem.h.assign(4 / dt**2 * u_n + 4 / dt * v_n + a_n)
        iterations.append(problem.solve(tolerance))
        u_new = problem.U.subfunctions[0]
        a_new = Function(V).assign(4 / dt**2 * u_new - problem.h)
        v_n.assign(v_n + dt / 2 * (a_n + a_new))
        u_n.assign(u_new); a_n.assign(a_new)
        if k % (steps_per_period * periods // samples) == 0:
            history.append([k / steps_per_period, energy(u_n, v_n, tau) / E0])
    history = np.array(history)
    xi = -np.log(history[-1, 1]) / (2 * omega * dt * steps_per_period * periods)
    return history, xi, np.mean(iterations)


if __name__ == "__main__":
    np.savetxt("data/mesh.csv", np.unique(np.round(xyz[:, 0], 9)), header="x", comments="")

    # -------------------------------------------------------------- 1. law of the dissipation
    rows = [["tau", "c", "steps_per_period", "projection", "f1_Hz", "chi", "xi_theory", "xi_measured", "iterations"]]

    def case(kind, c, N, tolerance, mode, periods=5):
        tau = c * (size if kind == "volume" else Constant(1.0))
        _, xi, its = vibrate(tau, mode, N, periods, tolerance)
        name = "single pass" if tolerance is None else "consistent"
        theory = 0.5 * mode[3] * 2 * np.pi / N if tolerance is None else 0.0
        rows.append([kind, c, N, name, mode[1] / (2 * np.pi), mode[3], theory, xi, its])
        print(f"{kind:9s} c = {c:6.3f}  {N:3d} steps/period  {name:11s}  f1 = {mode[1] / (2 * np.pi):.4f} Hz   "
              f"xi: theory {theory:.3e}  measured {xi:+.3e}   iterations {its:.2f}", flush=True)

    modes = {}
    _, omega, *_ = first_mode(Constant(0.0))                          # mixed formulation without stabilization
    rows.append(["none", 0, 0, "none", omega / (2 * np.pi), 0, 0, 0, 0])
    print(f"without stabilization  f1 = {omega / (2 * np.pi):.4f} Hz", flush=True)
    for kind in ("thickness", "volume"):
        for c in (0.001, 0.003, 0.01, 0.03, 0.1):
            if kind == "thickness" and c not in (0.001, 0.1):
                continue
            modes[kind, c] = first_mode(c * (size if kind == "volume" else Constant(1.0)))
            case(kind, c, 40, None, modes[kind, c])
            if c in (0.001, 0.01, 0.1):
                case(kind, c, 40, 1e-11, modes[kind, c], periods=2)
    for N in (10, 20, 80, 160):
        case("volume", 0.1, N, None, modes["volume", 0.1])
    with open("data/dissipation.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)

    # -------------------------------------------------------------- 2. long vibration
    rows = [["projection", "tau", "c", "t_over_T", "energy"]]
    for name, kind, c, tolerance in (("single pass", "volume", 0.1, None), ("single pass", "volume", 0.03, None),
                                     ("single pass", "thickness", 0.1, None), ("consistent", "volume", 0.1, 1e-9)):
        tau = c * (size if kind == "volume" else Constant(1.0))
        history, *_ = vibrate(tau, modes[kind, c], 20, 50, tolerance, samples=25)
        rows += [[name, kind, c, t, e] for t, e in history]
        print(f"{name}, tau by {kind}, c = {c}: energy after 50 periods {history[-1, 1]:.6f}", flush=True)
    with open("data/energy.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)

    # -------------------------------------------------------------- 3. convergence of the consistent projection
    rows = [["c", "iteration", "change"]]
    for c in (0.001, 0.01, 0.1):
        phi, omega, *_ = modes["volume", c]
        dt = 2 * np.pi / omega / 40
        problem = Problem(c * size, 4 / dt**2)                       # first step, starting from pi = 0
        problem.h.assign((4 / dt**2 - omega**2) * phi)
        changes = []
        problem.solve(1e-12, changes)
        rows += [[c, k + 1, e] for k, e in enumerate(changes)]
        print(f"c = {c}: change of the projection " + " ".join(f"{e:.1e}" for e in changes), flush=True)
    with open("data/iterations.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)
