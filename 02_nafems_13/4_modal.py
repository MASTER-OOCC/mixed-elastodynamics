"""
Simply supported thin plate, L/t = 200: MODAL SUPERPOSITION
===========================================================
With classical damping each mode is an independent oscillator (paper, Section 6.3):
        q_k'' + 2 xi_k w_k q_k' + w_k^2 q_k = f_k ,       f_k = F(phi_k),   (phi_k, rho phi_k) = 1

    1. sudden load, mixed formulation: exact solution of each oscillator, with 1 and 4 modes.
       It is compared with the time integration of 1_mixed.py, on the same mesh;
    2. harmonic load: steady amplitude at the center, mixed (4 modes) and Q1 (first mode).

By symmetry only modes with an odd number of half-waves (m, n) respond to a uniform load. If m and n
are different, the combination (m, n) + (n, m) is the one that responds.

Run:      python 4_modal.py              (after 1_mixed.py)
Output:   data/modal_history.csv, data/harmonic.csv
Units:    m, s, GPa
"""
import numpy as np
from firedrake import *

# ------------------------------------------------------------------ data of the problem
L, b = 10.0, 0.05                                 # side and thickness of the plate
E, nu, rho = 200.0, 0.3, 8.0e-6                   # 200 GPa, 8000 kg/m^3
q = 1.0e-7                                        # pressure, 100 Pa
aR, bR = 0.299, 1.339e-3                          # Rayleigh coefficients: 2 % in the first mode
mu = E / (2 * (1 + nu))
lam = E * nu / ((1 + nu) * (1 - 2 * nu))

n = 16                                            # elements per side
mesh = BoxMesh(n, n, 2, L, L, b, hexahedral=True)
X = SpatialCoordinate(mesh)
dx = Measure("dx", mesh, metadata={"quadrature_degree": 3})
V = VectorFunctionSpace(mesh, "CG", 1)
S = TensorFunctionSpace(mesh, "CG", 1, symmetry=True)

solver = {"mat_type": "aij", "ksp_type": "preonly",
          "pc_type": "cholesky", "pc_factor_mat_solver_type": "mumps", "mat_mumps_icntl_14": 200}
nodes = Function(V).interpolate(X).dat.data_ro
center = np.hypot(nodes[:, 0] - L / 2, nodes[:, 1] - L / 2) < 1e-6


def eps(u):
    return sym(grad(u))


def compliance(s):                                # C^-1 : s
    return (s - nu / (1 + nu) * tr(s) * Identity(3)) / (2 * mu)


def mode(formulation, m, k):
    """Frequency [rad/s], modal load F(phi) and displacement of the center of the mode (m, k)."""
    Z = V * S if formulation == "mixed" else V
    U, W = TrialFunction(Z), TestFunction(Z)
    if formulation == "mixed":
        (u, s), (w, g) = split(U), split(W)
        stiffness = (inner(s, eps(w)) + inner(eps(u), g) - inner(compliance(s), g)) * dx
        Vu = Z.sub(0)
    else:
        u, w, Vu = U, W, V
        stiffness = inner(lam * tr(eps(u)) * Identity(3) + 2 * mu * eps(u), eps(w)) * dx
    bcs = [DirichletBC(Vu.sub(2), 0, (1, 2, 3, 4)), DirichletBC(Vu.sub(1), 0, (1, 2)),
           DirichletBC(Vu.sub(0), 0, (3, 4))]

    # inverse iteration from the mode of the thin plate theory
    wave = sin(m * pi * X[0] / L) * sin(k * pi * X[1] / L) + sin(k * pi * X[0] / L) * sin(m * pi * X[1] / L)
    phi, sol = Function(V).interpolate(as_vector([0, 0, wave])), Function(Z)
    shift = float((m**2 + k**2) * np.pi**2 / L**2 * np.sqrt(E * b**2 / (12 * (1 - nu**2) * rho)))**2
    if formulation == "Q1":
        shift = 0.0                               # its frequencies are far from the theory
    for i in range(6):
        solve(stiffness - shift * rho * inner(u, w) * dx == rho * inner(phi, w) * dx, sol, bcs=bcs,
              solver_parameters=solver)
        u_h = sol.subfunctions[0]
        norm2 = assemble(rho * inner(u_h, u_h) * dx)
        omega2 = shift + assemble(rho * inner(phi, u_h) * dx) / norm2
        phi.assign(u_h / float(np.sqrt(norm2)))
    load = assemble(q / b * inner(phi, as_vector([0, 0, 1])) * dx)
    return np.sqrt(omega2), load, phi.dat.data_ro[center, 2].mean()


mixed = [mode("mixed", m, k) for m, k in ((1, 1), (1, 3), (3, 3), (1, 5))]
irreducible = [mode("Q1", 1, 1)]
for name, modes in (("mixed", mixed), ("Q1", irreducible)):
    print(name, "frequencies [Hz]:", ", ".join(f"{w / (2 * np.pi):.4f}" for w, _, _ in modes), flush=True)


def damping(w):
    return 0.5 * (aR / w + bR * w)


# ------------------------------------------------------------------ 1. sudden load
t = np.arange(286) / 2.376515 / 200
terms = []
for w, load, c in mixed:
    xi = damping(w)
    wd = w * np.sqrt(1 - xi**2)
    terms.append(1e3 * c * load / w**2 * (1 - np.exp(-xi * w * t) * (np.cos(wd * t) + xi * w / wd * np.sin(wd * t))))
one, four = terms[0], sum(terms)
np.savetxt("data/modal_history.csv", np.column_stack([t, one, four]), delimiter=",",
           header="t_s,one_mode_mm,four_modes_mm", comments="")
direct = np.genfromtxt("data/mixed_history.csv", delimiter=",", names=True)["w_mm"]
print(f"sudden load, maximum: 1 mode {one.max():.4f}   4 modes {four.max():.4f}   direct {direct.max():.4f} mm")
print(f"largest difference with the direct solution: 1 mode {abs(one - direct).max() / direct.max():.2e}   "
      f"4 modes {abs(four - direct).max() / direct.max():.2e}")

# ------------------------------------------------------------------ 2. harmonic load
f = np.unique(np.r_[np.linspace(0.05, 16, 600), [w / (2 * np.pi) for w, _, _ in mixed + irreducible]])
W = 2 * np.pi * f
amplitude = lambda modes: 1e3 * abs(sum(c * load / (w**2 - W**2 + 2j * damping(w) * w * W) for w, load, c in modes))
np.savetxt("data/harmonic.csv", np.column_stack([f, amplitude(mixed), amplitude(irreducible)]), delimiter=",",
           header="f_Hz,mixed_mm,q1_mm", comments="")
print(f"harmonic load, maximum: mixed {amplitude(mixed).max():.3f} mm   Q1 {amplitude(irreducible).max():.4f} mm")
