"""
Reference solution of the simply supported thin plate
=====================================================
The displacement of each mode is  u = [U(z) cos sin, V(z) sin cos, W(z) sin sin].  The profiles
U, V, W are polynomials of degree 3 in the thickness, and the frequency is that of three-dimensional
elasticity with six significant digits (a higher degree only adds round-off error). The response to the sudden load is the sum of 400 modes.

Run:      python 0_reference.py          (only NumPy and SciPy)
Output:   data/reference_modes.csv, data/reference_history.csv
Units:    m, s, GPa
"""
import numpy as np
from numpy.polynomial import legendre
from scipy.linalg import block_diag, eigh

L, b = 10.0, 0.05                                 # side and thickness
E, nu, rho = 200.0, 0.3, 8.0e-6                   # 200 GPa, 8000 kg/m^3
q = 1.0e-7                                        # pressure, 100 Pa
aR, bR = 0.299, 1.339e-3                          # Rayleigh coefficients
mu = E / (2 * (1 + nu))
lam = E * nu / ((1 + nu) * (1 - 2 * nu))


def frequency(m, n, p=3):
    """Lowest frequency [rad/s] of three-dimensional elasticity for the half-waves m, n."""
    al, be = m * np.pi / L, n * np.pi / L
    z, w = legendre.leggauss(p + 3)
    P = legendre.legvander(z, p)
    dP = np.column_stack([legendre.legval(z, legendre.legder(c)) for c in np.eye(p + 1)]) * 2 / b
    w, O = w * b / 2, 0 * P
    B = [np.hstack(r) for r in ([-al * P, O, O], [O, -be * P, O], [O, O, dP],         # normal strains
                                [be * P, al * P, O], [O, dP, be * P], [dP, O, al * P])]  # shear strains
    C = np.diag([2 * mu] * 3 + [mu] * 3)
    C[:3, :3] += lam
    K = sum(C[i, j] * B[i].T @ (w[:, None] * B[j]) for i in range(6) for j in range(6))
    M = rho * block_diag(*[P.T @ (w[:, None] * P)] * 3)
    return np.sqrt(eigh(K, M, eigvals_only=True)[0])


def step_response(omega, t):
    """Solution of  q'' + 2 xi omega q' + omega^2 q = omega^2  from rest."""
    xi = 0.5 * (aR / omega + bR * omega)
    root = np.sqrt(complex(1 - xi**2)) * omega                       # imaginary if overdamped
    return (1 - np.exp((-xi * omega + 1j * root) * t) * (0.5 - 0.5j * xi * omega / root)
            - np.exp((-xi * omega - 1j * root) * t) * (0.5 + 0.5j * xi * omega / root)).real


T1 = 2 * np.pi / frequency(1, 1)
t = np.arange(286) * T1 / 200                                        # times of the simulations
w, mean, modes = 0 * t, 0 * t, []
for m in range(1, 41, 2):
    for n in range(1, 41, 2):
        omega = frequency(m, n)
        static = 16 * q / (np.pi**2 * m * n * rho * b) / omega**2 * np.sin(m * np.pi / 2) * np.sin(n * np.pi / 2)
        w += static * step_response(omega, t)
        mean += abs(static) * 4 / (np.pi**2 * m * n) * step_response(omega, t)      # average over the plate
        modes.append([m, n, omega / (2 * np.pi), static * 1e3])

np.savetxt("data/reference_modes.csv", modes, delimiter=",", header="m,n,f_Hz,static_mm", comments="")
np.savetxt("data/reference_history.csv", np.column_stack([t, w * 1e3, mean * 1e3]), delimiter=",", header="t_s,w_mm,mean_mm", comments="")
print(f"f1 = {1 / T1:.6f} Hz   maximum = {w.max() * 1e3:.4f} mm (mean {mean.max() * 1e3:.4f}) at t = {t[w.argmax()]:.4f} s   "
      f"with one mode: {modes[0][3] * step_response(2 * np.pi / T1, t).max():.4f} mm")
