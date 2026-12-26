"""
First frequency of a simply supported square plate of any thickness
===================================================================
The mode is  u = [U(z) cos sin, V(z) sin cos, W(z) sin sin],  with polynomials of degree 7 in the
thickness. This is the solution of three-dimensional elasticity, without a plate theory. The energies
of stretching and bending differ in a factor (L/t)^2, so the problem is solved with 50 digits.

The frequency is dimensionless:  omega L^2/t sqrt(rho/E).  Side L = 1, E = 1, rho = 1.

Run:      python 0_reference.py          (only NumPy and mpmath)
Output:   data/reference.csv
"""
import numpy as np
import mpmath as mp

mp.mp.dps = 50
nu = mp.mpf(3) / 10
mu = 1 / (2 * (1 + nu))
lam = nu / ((1 + nu) * (1 - 2 * nu))


def frequency(slenderness, p=7):
    """omega L^2/t of the mode (1, 1), by inverse iteration."""
    t, a, size = 1 / mp.mpf(slenderness), mp.pi, p + 1
    # integrals over the thickness of the monomials (2z/t)^i and of their derivatives
    I = lambda k: mp.mpf(0) if k % 2 or k < 0 else t / (k + 1)
    G = mp.matrix(size)                                               # (P_i, P_j)
    D = mp.matrix(size)                                               # (P_i, P_j')
    H = mp.matrix(size)                                               # (P_i', P_j')
    for i in range(size):
        for j in range(size):
            G[i, j] = I(i + j)
            D[i, j] = 2 / t * j * I(i + j - 1)
            H[i, j] = 4 / t**2 * i * j * I(i + j - 2)
    K, M = mp.matrix(3 * size), mp.matrix(3 * size)
    c = lam + 2 * mu
    for i in range(size):
        for j in range(size):
            u, v, w, U, V, W = i, size + i, 2 * size + i, j, size + j, 2 * size + j
            K[u, U] = K[v, V] = (c + mu) * a**2 * G[i, j] + mu * H[i, j]
            K[u, V] = K[v, U] = (lam + mu) * a**2 * G[i, j]
            K[u, W] = K[v, W] = -lam * a * D[i, j] + mu * a * D[j, i]
            K[w, U] = K[w, V] = -lam * a * D[j, i] + mu * a * D[i, j]
            K[w, W] = c * H[i, j] + 2 * mu * a**2 * G[i, j]
            M[u, U] = M[v, V] = M[w, W] = G[i, j]
    x = mp.matrix(3 * size, 1)
    x[2 * size] = 1                                                   # uniform deflection
    for k in range(12):
        y = mp.lu_solve(K, M * x)
        value = (y.T * M * x)[0] / (y.T * M * y)[0]
        x = y / mp.norm(y)
    return float(mp.sqrt(value) / t)


rows = []
for s in (10**1.0, 10**1.5, 10**2.0, 10**2.5, 10**3.0, 10**3.5, 10**4.0):
    rows.append([s, frequency(s)])
    print(f"L/t = {s:8.1f}   omega L^2/t = {rows[-1][1]:.10f}   (degree 5: {frequency(s, 5):.10f})")
print(f"thin plate theory: {float(2 * mp.pi**2 / mp.sqrt(12 * (1 - nu**2))):.10f}")
print(f"case 02, L/t = 200: f1 = {frequency(200) * 0.05 / 100 * (200 / 8e-6)**0.5 / (2 * np.pi):.6f} Hz")
np.savetxt("data/reference.csv", rows, delimiter=",", header="slenderness,omega", comments="")
