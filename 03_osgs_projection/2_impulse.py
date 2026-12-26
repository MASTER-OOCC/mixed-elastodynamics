"""
Local impulse on the plate: does the single-pass projection filter the high modes?
================================================================================
Same plate, mesh and stabilization as 1_dissipation.py. The plate is at rest and a square of 1 x 1 m
at its center receives an initial velocity of 1 m/s, which excites many modes at once. There is no
viscous damping and the trapezoidal rule conserves the energy, so the loss comes from the projection.

Run:      python 2_impulse.py
Output:   data/impulse.csv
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


def impulse(tau, tolerance=None, steps_per_period=40, periods=5):
    """Trapezoidal rule from rest with an initial velocity. Returns t/T1, E/E(0) and u_z at the center [mm]."""
    dt = 1 / 2.3765 / steps_per_period                                # T1: exact first period
    problem = Problem(tau, 4 / dt**2)
    inside = And(lt(abs(X[0] - L / 2), 0.5001), lt(abs(X[1] - L / 2), 0.5001))
    u_n, a_n = Function(V), Function(V)
    v_n = Function(V).interpolate(as_vector([0, 0, conditional(inside, 1.0, 0.0)]))
    center = int(np.argmin(np.linalg.norm(mesh.coordinates.dat.data_ro - [L / 2, L / 2, b / 2], axis=1)))
    E0, history = energy(u_n, v_n, tau), [[0.0, 1.0, 0.0]]
    for k in range(1, steps_per_period * periods + 1):
        problem.h.assign(4 / dt**2 * u_n + 4 / dt * v_n + a_n)
        problem.solve(tolerance)
        u_new = problem.U.subfunctions[0]
        a_new = Function(V).assign(4 / dt**2 * u_new - problem.h)
        v_n.assign(v_n + dt / 2 * (a_n + a_new))
        u_n.assign(u_new); a_n.assign(a_new)
        history.append([k / steps_per_period, energy(u_n, v_n, tau) / E0, 1e3 * u_n.dat.data_ro[center, 2]])
    return history


if __name__ == "__main__":
    rows = [["projection", "c", "t_over_T1", "energy", "center_mm"]]
    for c in (0.001, 0.01, 0.1):
        for name, tolerance in (("single pass", None), ("consistent", 1e-9)):
            history = impulse(c * size, tolerance)
            rows += [[name, c, *h] for h in history]
            print(f"c = {c}  {name:11s}  energy after 1, 5 periods: {history[40][1]:.6f} {history[-1][1]:.6f}   "
                  f"largest deflection {max(abs(h[2]) for h in history):.3f} mm", flush=True)
    with open("data/impulse.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)
