"""
Ten-storey tower made of container modules: DIRECT INTEGRATION of the earthquake
=================================================================================
        (w, rho a) + C(w, v) + K(w, u) = -a_g(t) (w, rho d) ,     C = alpha_R M + beta_R K        (paper, Section 5)
with the trapezoidal rule,  a = 4/dt^2 u - h_a  and  v = 2/dt u - h_v .  The matrix is constant and is factorized once:

  [(4/dt^2 + 2 alpha_R/dt) M + (1 + 2 beta_R/dt) K] u = M (h_a + alpha_R h_v) + beta_R K h_v - a_g M d

There are two analyses, one with the record in the direction d = x and another one with the record in d = y. They
have the same matrix and are solved at once, as two right-hand sides. The damping ratio is 5 % in the modes 1 and 5
of the mixed formulation, and the coefficients alpha_R and beta_R are the same for the four elements.

The shear of a storey is  V = K(d_f, u) , where d_f is a unit displacement of all that is above its base. In the
mixed formulation it is an integral of the stress, which is an unknown of the problem:  V = (grad_s d_f, sigma) .

Run:      python 6_direct.py                  (the four elements)
          python 6_direct.py mixed            (only one: mixed, q1, q2 or solsh_b)
          python 6_direct.py mixed 100        (only 100 steps, to measure the time and the memory; nothing is saved)
Needs:    data/modes_mixed.csv, from 5_tower.py
Output:   data/direct_<element>.npz
Units:    m, s, GPa (mass in 10^9 kg, forces in GN)
"""
import resource
import sys
import time
import numpy as np
import scipy.sparse as sp
from tower import Tower, rayleigh

t, ag = np.loadtxt("data/record.csv", delimiter=",", skiprows=1, unpack=True, usecols=(0, 1))
dt = t[1] - t[0]
alpha_R, beta_R = rayleigh()


def study(element, steps):
    tower = Tower(element)
    storeys = tower.storeys
    M, K = (lambda x: tower.multiply("M", x)), (lambda x: tower.multiply("K", x))
    start = time.time()
    solve = tower.factorize(4 / dt**2 + 2 * alpha_R / dt, 1 + 2 * beta_R / dt)
    preparation = time.time() - start

    d = np.column_stack([tower.unit(0), tower.unit(1)])                       # columns: earthquake in x and in y
    Md = M(d)
    Kd = [sp.csr_matrix(np.array([K(tower.unit(i, f)) for f in range(storeys)])) for i in (0, 1)]
    X = tower.slab_X
    point = lambda x: np.argmin(np.linalg.norm(X - [x, tower.width / 2, tower.thickness], axis=1))
    center, end_0, end_1 = point(tower.length / 2), point(0.0), point(tower.length)

    u, v = np.zeros(d.shape), np.zeros(d.shape)
    a = -d * ag[0]
    displacement, shear, rotation = np.zeros((steps + 1, storeys, 2)), np.zeros((steps + 1, storeys, 2)), np.zeros((steps + 1, 2))
    worst, instant = np.zeros(d.shape), np.zeros(2, int)                      # solution when the base shear is maximum
    start = time.time()
    for n in range(1, steps + 1):
        ha = 4 / dt**2 * u + 4 / dt * v + a
        hv = 2 / dt * u + v
        u = solve(M(ha + alpha_R * hv) + beta_R * K(hv) - ag[n] * Md)
        a = 4 / dt**2 * u - ha
        v = 2 / dt * u - hv

        slabs = tower.block(u, 0).reshape(tower.n_slab, storeys, 2)
        for i in (0, 1):
            displacement[n, :, i] = slabs[3 * center + i, :, i]
            shear[n, :, i] = Kd[i] @ u[:, i]
            if abs(shear[n, 0, i]) > np.abs(shear[:n, 0, i]).max():
                worst[:, i], instant[i] = u[:, i], n
        rotation[n] = (slabs[3 * end_1 + 1, -1] - slabs[3 * end_0 + 1, -1]) / tower.length
        if n % 1000 == 0:
            print(f"   {element}: t = {t[n]:.0f} s, {(time.time() - start) / n:.3f} s per step", flush=True)
    seconds = time.time() - start
    memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"{element}: {tower.size} unknowns, factorization {preparation:.0f} s and {solve.memory:.0f} MB, memory of the process {memory:.1f} GB, "
          f"{steps} steps in {seconds / 60:.1f} min, {seconds / steps:.3f} s per step")
    if steps < len(t) - 1:
        return

    fields = {}
    for i, name in enumerate("xy"):
        modules, slabs = tower.surface(worst[:, i])
        fields.update({f"surface_{name}_{b}": np.float32(value) for b, value in enumerate(modules)}, **{f"slabs_{name}": np.float32(slabs)})
        fields.update({f"stress_{name}_{b}": np.float32(value) for b, value in enumerate(tower.stress(worst[:, i]))})
    np.savez_compressed(f"data/direct_{element}.npz", t=t, displacement=np.float32(displacement), shear=np.float32(shear), rotation=np.float32(rotation), instant=instant,
                        **fields)
    height = tower.height + tower.thickness
    drift = np.abs(np.diff(displacement, axis=1, prepend=0)).max(axis=0) / height
    for i, name in enumerate("xy"):
        print(f"   earthquake in {name}:  roof {1e3 * np.abs(displacement[:, -1, i]).max():7.2f} mm   base shear {1e6 * np.abs(shear[:, 0, i]).max():7.1f} kN"
              f" at t = {t[instant[i]]:.3f} s   largest drift {1e3 * drift[:, i].max():.2f} per thousand", flush=True)


if __name__ == "__main__":
    steps = [int(a) for a in sys.argv[1:] if a.isdigit()] or [len(t) - 1]
    print(f"Rayleigh damping: alpha_R = {alpha_R:.4f} 1/s, beta_R = {beta_R:.3e} s;  {steps[0]} steps of {dt:.4g} s")
    for element in [a for a in sys.argv[1:] if not a.isdigit()] or ["q1", "solsh_b", "q2", "mixed"]:
        study(element, steps[0])
