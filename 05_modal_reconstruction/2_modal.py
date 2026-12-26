"""
Clamped strip under a sudden load: reconstruction with the MODES
================================================================
        K(w, phi_k) = omega_k^2 (w, rho phi_k) ,       (phi_k, rho phi_k) = 1          (paper, Section 6)
        q_k'' + 2 xi_k omega_k q_k' + omega_k^2 q_k = F(phi_k) ,       U = sum q_k(t) phi_k
In the mixed formulation each mode contains its own stress, so the moment and the shear are obtained
from the modes without computing derivatives of the displacement.

The contribution of a mode to a uniform load is measured with its effective mass
        m_k = (e_z, rho phi_k)^2 / M .
The modes with m_k < 0.1 % (torsion, lateral bending, axial and oscillatory ones) are discarded.

Run:      python 2_modal.py
Output:   data/modes_mixed.csv, data/mass_mixed.csv, data/modal_mixed.csv,
          data/error_mixed.csv, and the same for q1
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

n_eigen = {"mixed": 200, "q1": 120}
t = np.arange(3001) / 2000 * T1
counts = (1, 2, 3, 4, 5, 6, 8, 10)

for name in ("mixed", "q1"):
    Z, bc, mass, stiffness = formulation(name)
    trial, W = TrialFunction(Z), TestFunction(Z)
    # shift and invert around zero: the lowest frequencies. The mass has no entries for the stress.
    problem = LinearEigenproblem(stiffness(trial, W), mass(trial, W), bcs=bc)
    solver = LinearEigensolver(problem, n_eigen[name], solver_parameters={
        "eps_gen_non_hermitian": None, "eps_target": 0, "eps_ncv": 2 * n_eigen[name] + 40, "eps_tol": 1e-10,
        "st_type": "sinvert", "st_ksp_type": "preonly", "st_pc_type": "lu",
        "st_pc_factor_mat_solver_type": "mumps", "st_mat_mumps_icntl_14": 200})
    converged = solver.solve()

    vertical, total = as_vector([0, 0, 1]), rho * L * width * b
    phi, modes = Function(Z), []
    for k in range(min(converged, n_eigen[name])):
        value = solver.eigenvalue(k)
        phi.assign(solver.eigenfunction(k)[0])
        phi.assign(phi / float(np.sqrt(assemble(mass(phi, phi)))))
        participation = assemble(rho * inner(phi.subfunctions[0], vertical) * dx)
        load = assemble(q / b * inner(phi.subfunctions[0], vertical) * dx)
        modes.append([np.sqrt(value.real), participation**2 / total, load, *response(phi)])
    modes = np.array(modes)
    modes = modes[np.argsort(modes[:, 0])]
    np.savetxt(f"data/modes_{name}.csv", modes[:, :2] * [1 / beam[0], 1], delimiter=",",
               header="omega_over_beam1,effective_mass", comments="")

    # modes that contribute, in order of frequency; two modes closer than 2 % are counted as one
    active = modes[modes[:, 1] > 1e-3]
    group = np.cumsum(np.r_[0, np.diff(active[:, 0]) > 0.02 * active[1:, 0]])
    active, group = active[group < max(counts)], group[group < max(counts)]
    print(f"{name}: {len(modes)} modes computed, up to {modes[-1, 0] / beam[0]:.0f} omega_1 of the beam theory")
    print(f"   discarded modes below the tenth one: {np.sum(modes[:, 0] <= active[-1, 0]) - len(active)}, "
          f"with {100 * (modes[modes[:, 0] <= active[-1, 0], 1].sum() - active[:, 1].sum()):.3f} % of the mass")
    for k in range(max(counts)):
        g = active[group == k]
        print(f"   mode {k + 1:2d}: omega / omega_1(beam) = {np.round(g[:, 0] / beam[0], 3)}   effective mass = {100 * g[:, 1].sum():.3f} %   "
              f"accumulated = {100 * active[group <= k, 1].sum():.2f} %", flush=True)
    np.savetxt(f"data/mass_{name}.csv", [[k + 1, active[group == k, 1].sum(), active[group <= k, 1].sum()] for k in range(max(counts))],
               delimiter=",", header="modes,mass,accumulated", comments="")

    # ------------------------------------------------- exact response of each mode to the sudden load
    terms = []
    for w, _, load, *values in active:
        xi = 0.5 * (aR / w + bR * w)
        root = w * np.sqrt(complex(1 - xi**2))
        q_k = load / w**2 * (1 - np.exp(-xi * w * t) * (np.cos(root * t) + xi * w / root * np.sin(root * t))).real
        terms.append(np.outer(q_k, values))
    partial = [sum(x for x, g in zip(terms, group) if g <= k) for k in range(max(counts))]
    errors = [["modes", "tip", "moment", "shear"]]
    table = np.column_stack([t / T1] + [partial[c - 1] for c in counts])
    np.savetxt(f"data/modal_{name}.csv", table, delimiter=",", comments="",
               header="t_over_T1," + ",".join(f"tip_{c},moment_{c},shear_{c}" for c in counts))
    direct = np.genfromtxt(f"data/direct_{name}.csv", delimiter=",", skip_header=1)[:, 1:]
    for c in counts:
        p = partial[c - 1]
        peak = abs(p).max(0) / abs(direct).max(0) - 1
        rms = np.linalg.norm(p - direct, axis=0) / np.linalg.norm(direct, axis=0)
        errors.append([c, *rms])
        print(f"   {c:2d} modes   error of the maximum [%] (tip, moment, shear): {np.round(100 * peak, 2)}   rms [%]: {np.round(100 * rms, 2)}", flush=True)
    with open(f"data/error_{name}.csv", "w", newline="") as f:
        csv.writer(f).writerows(errors)
