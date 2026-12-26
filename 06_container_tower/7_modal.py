"""
Ten-storey tower made of container modules: MODAL SUPERPOSITION and SPECTRAL ANALYSIS
======================================================================================
Superposition: the equation of each mode,
        q_k'' + 2 xi_k omega_k q_k' + omega_k^2 q_k = -Gamma_k a_g(t) ,
is solved exactly for the record. The displacements and the shear of the storeys are
        u = sum_k phi_k q_k ,        V = K(d_f, u) = sum_k omega_k^2 (d_f, rho phi_k) q_k .
Three cases:   modal      all the modes, and the damping ratios of the Rayleigh damping of 6_direct.py
               modal_90   the same, with the first modes that add up to 90 % of the mass
               modal_5    all the modes, with a damping ratio of 5 % in all of them, as in the design spectrum

Spectral analysis (cqc): the maximum of each mode is obtained from the design spectrum, and the modes are combined
with the complete quadratic combination (paper, Section 6.3),
        R_k = Gamma_k Sa(T_k) / omega_k^2 R(phi_k) .

Run:      python 7_modal.py           (after 5_tower.py and 6_direct.py)
Output:   data/modal_<element>.npz    histories and spectral values of all the storeys
          data/summary.csv            maxima of all the methods
Units:    m, s, GPa (mass in 10^9 kg, forces in GN)
"""
import csv
import os
import runpy
import numpy as np
from tower import rayleigh

record = runpy.run_path("1_record.py")                          # Sa(T) and the exact solution of the oscillator
Sa, oscillator = record["Sa"], record["oscillator"]
t, ag = np.loadtxt("data/record.csv", delimiter=",", skiprows=1, unpack=True, usecols=(0, 1))
alpha_R, beta_R = rayleigh()
storey_height = 2.7


def cqc(R, omega, xi=0.05):
    """Complete quadratic combination. The last axis of R is the mode."""
    r = omega[:, None] / omega
    rho = 8 * xi**2 * r**1.5 / ((1 + r) * (1 - r)**2 + 4 * xi**2 * r * (1 + r))
    return np.sqrt(np.einsum("...j,jk,...k->...", R, rho, R))


def drift(u, axis):
    return np.diff(u, axis=axis, prepend=0) / storey_height


def largest(u, V):
    """Maximum displacement of the roof [mm], base shear [kN] and drift [per thousand] of a history (time, storey)."""
    return tuple(float(np.abs(x).max()) for x in (1e3 * u[:, -1], 1e6 * V[:, 0], 1e3 * drift(u, 1)))


rows = []
for element in ("mixed", "q2", "solsh_b", "q1"):
    if not os.path.exists(f"data/direct_{element}.npz"):
        continue
    modes, direct = np.load(f"data/modes_{element}.npz"), np.load(f"data/direct_{element}.npz")
    omega, gamma, shear, motion, total = (modes[key] for key in ("omega", "gamma", "shear", "motion", "total"))
    q = {xi: oscillator(ag, t[1] - t[0], omega, ratio)[0]       # solution of each mode for Gamma = 1
         for xi, ratio in (("Rayleigh", (alpha_R / omega + beta_R * omega) / 2), ("5 %", 0.05 * np.ones(len(omega))))}
    out = {}
    for i, direction in enumerate("xy"):
        accumulated = np.cumsum(gamma[i]**2) / total
        needed = int(np.argmax(accumulated >= 0.9)) + 1
        superposition = lambda xi, n: ((q[xi] * gamma[i])[:, :n] @ motion[i][:, :n].T, (q[xi] * gamma[i] * omega**2)[:, :n] @ shear[i][:, :n].T)
        history = {"direct": (direct["displacement"][:, :, i], direct["shear"][:, :, i]), "modal": superposition("Rayleigh", len(omega)),
                   "modal_90": superposition("Rayleigh", needed), "modal_5": superposition("5 %", len(omega))}
        maximum = gamma[i] * Sa(2 * np.pi / omega) / omega**2                                 # of q_k, from the spectrum
        spectral = [cqc(R * maximum, omega) for R in (motion[i], shear[i] * omega**2, drift(motion[i], 0))]
        out.update({f"displacement_{direction}": history["modal"][0], f"shear_{direction}": history["modal"][1],
                    **{f"{key}_cqc_{direction}": R for key, R in zip(("displacement", "shear", "drift"), spectral)}})

        row = {"element": element, "direction": direction, "modes": len(omega), "mass_percent": 100 * accumulated[-1], "modes_90": needed}
        for name, (u, V) in history.items():
            row.update({f"{key}_{name}": value for key, value in zip(("roof_mm", "shear_kN", "drift_permil"), largest(u, V))})
        row.update(roof_mm_cqc=1e3 * spectral[0][-1], shear_kN_cqc=1e6 * spectral[1][0], drift_permil_cqc=1e3 * spectral[2].max())
        for key, j, storey in (("roof", 0, -1), ("shear", 1, 0)):                            # relative rms difference with the direct solution
            a, b = history["modal"][j][:, storey], history["direct"][j][:, storey]
            row[f"rms_{key}_percent"] = 100 * np.sqrt(np.mean((a - b)**2) / np.mean(b**2))
        rows.append(row)
        print(f"\n{element}, earthquake in {direction}: {needed} modes for 90 % of the mass, {len(omega)} modes with {row['mass_percent']:.1f} %;"
              f" modal - direct (rms): roof {row['rms_roof_percent']:.2f} %, shear {row['rms_shear_percent']:.2f} %")
        for key in ("roof_mm", "shear_kN", "drift_permil"):
            print(f"   {key:13s}" + "".join(f"  {name} {row[f'{key}_{name}']:8.2f}" for name in ("direct", "modal", "modal_90", "modal_5", "cqc")))
    np.savez_compressed(f"data/modal_{element}.npz", **{key: np.float32(value) for key, value in out.items()})
with open("data/summary.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, rows[0])
    writer.writeheader()
    writer.writerows({key: value if isinstance(value, (str, int)) else f"{value:.6g}" for key, value in row.items()} for row in rows)
