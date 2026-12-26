# 04 · Slenderness and locking

**Purpose.** To show how the geometry controls locking: error of the first frequency against the degrees of
freedom and the slenderness L/t.

## Problem

Simply supported square plate with ν = 0.3 and L/t from 10 to 10 000, meshes from 2 × 2 to 32 × 32 elements.
The reference is the solution of three-dimensional elasticity for each thickness (`0_reference.py`, 50 digits).
The frequencies are dimensionless, so the error does not depend on the material.

## Scripts

| Script | Content | Time* |
|---|---|---|
| `0_reference.py` | reference (NumPy and mpmath) | 10 s |
| `1_mixed.py` | mixed formulation with τ = 0, τ constant and τ ∝ h_min | 2 min |
| `2_irreducible.py` | Q1 and Q2 | 1 min |
| `3_solsh_b.py` | solid–shell ANS + EAS7 | 1 min |
| `4_figures.py` | figures | |

*Approximate, one process.

## Results

| Q1 | Mixed |
|---|---|
| ![Q1](figures/slender1a_map_q1.png) | ![Mixed](figures/slender1b_map_mixed.png) |

| 16 × 16 elements | Size of the model for 5 % of error |
|---|---|
| ![Error](figures/slender2a_error.png) | ![Cost](figures/slender2b_cost.png) |

- Vertical contours: the error depends only on the mesh. Diagonal contours: it grows with the slenderness (locking).
- The white line is an error of 5 %. The dashed line of the last figure is an estimate, not a computation.
- For L/t = 10 the error of the mixed formulation is that of two linear elements through the thickness (0.3 %).
- With ν ≠ 0, Q1 also has thickness locking. With two elements through the thickness it does not go below about 3 %.
- With L/t = 10 000 and coarse meshes, the round-off error destroys the results of Q2 (one of them is not a
  number). They are not used. The formulation itself is not responsible: with L/t = 3162 there is no sign of it.
