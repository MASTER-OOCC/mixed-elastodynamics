# 05 · Reconstruction with modes

**Purpose.** To reconstruct a dynamic response with its modes, and to show what is gained by adding modes.

## Problem

Strip of 10 × 1 × 0.1 m (L/t = 100) clamped at one end, with E = 200 GPa, ν = 0 and ρ = 8000 kg/m³. A uniform
pressure of 100 Pa is applied at t = 0 and remains constant. Rayleigh damping, 2 % in the first and fifth
bending modes. Mesh of 40 × 1 × 2 elements in the mixed and in the Q1 formulations.

## Scripts

| Script | Content | Time* |
|---|---|---|
| `1_direct.py` | direct time integration, trapezoidal rule | 1 min |
| `2_modal.py` | modes, effective mass and reconstruction with 1 to 10 modes | 20 s |
| `3_figures.py` | figures | |

*Approximate, one process.

## Results

| Deflection of the tip | Shear at the support |
|---|---|
| ![Tip](figures/modal1a_tip.png) | ![Shear](figures/modal1b_shear.png) |

| Error and number of modes | Effective mass |
|---|---|
| ![Error](figures/modal2a_error.png) | ![Effective mass](figures/modal2b_mass.png) |

Error of the maximum with respect to the direct solution, mixed formulation:

| Modes | Tip | Moment | Shear | Accumulated mass |
|---|---|---|---|---|
| 1 | +0.1 % | −7.9 % | −31 % | 61.3 % |
| 2 | −0.1 % | −2.2 % | −13 % | 80.1 % |
| 3 | 0.0 % | −0.8 % | −7.2 % | 86.6 % |
| 5 | 0.0 % | −0.3 % | −4.0 % | 91.9 % |
| 10 | 0.0 % | −0.1 % | −1.7 % | 95.9 % |

- One mode is enough for the deflection, but not for the shear.
- Q1 reconstructs its own direct solution equally well, with a wrong period (2.03 times the frequency).
- The mixed formulation without stabilization has oscillatory modes. One of them (55.9 ω₁) is so close to the
  fifth bending mode (56.8 ω₁) that both share its mass, 0.26 % and 1.74 %. They are counted as one mode.
