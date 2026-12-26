# 02 · Simply supported thin plate (NAFEMS 13)

**Purpose.** To show the effect of locking in dynamics, and to compare the modal superposition with the
direct time integration of the same mixed model.

## Problem

Square plate of 10 × 10 × 0.05 m (L/t = 200) with E = 200 GPa, ν = 0.3 and ρ = 8000 kg/m³. The vertical
and the tangential displacements are zero on the four lateral faces. The load is a uniform pressure of
100 Pa. Rayleigh damping: α_R = 0.299 s⁻¹, β_R = 1.339·10⁻³ s (2 % in the first mode).

The reference is a sum of 400 modes with the frequencies of three-dimensional elasticity
(`0_reference.py`): f₁ = 2.3765 Hz, maximum deflection of the center 3.460 mm at 0.210 s.
With only the first mode the maximum would be 3.525 mm.

Published values of the benchmark (NAFEMS R0016, 1993) and values obtained here:

| | Published | Reference, 400 modes | First mode only | Mixed, 16 × 16 |
|---|---|---|---|---|
| f₁ (Test 13) | 2.377 Hz | 2.3765 Hz | | 2.3765 Hz |
| Harmonic amplitude (13H) | 45.42 mm | 45.42 mm | 45.42 mm | 45.79 mm |
| Maximum, sudden load (13T) | 3.523 mm | 3.460 mm | 3.525 mm | 3.490 mm |
| Time of the maximum (13T) | 0.210 s | 0.210 s | | |

The published maximum of Test 13T corresponds to the first mode alone. The finite element solutions
contain all the modes and converge to the sum, which is 1.8 % lower.

## Scripts

| Script | Content | Time* |
|---|---|---|
| `0_reference.py` | reference solution (NumPy and SciPy) | 1 s |
| `1_mixed.py` | mixed formulation, two elements through the thickness | 1 min |
| `2_irreducible.py` | Q1 (two elements through the thickness) and Q2 (one) | 1 min |
| `3_solsh_b.py` | solid–shell ANS + EAS7, one element through the thickness | 2 min |
| `4_modal.py` | modal superposition and harmonic load | 1 min |
| `5_figures.py` | figures | |

*Approximate, one process, up to 1 GB of memory. The first run also compiles the forms.

## Results

| First mode | Error of the frequency |
|---|---|
| ![First mode](figures/plate1a_mode.png) | ![Error of the frequency](figures/plate1b_error_omega.png) |

| Sudden load, 16 × 16 elements | Error of the maximum mean deflection |
|---|---|
| ![History](figures/plate2a_history.png) | ![Error of the deflection](figures/plate2b_error_deflection.png) |

| Direct and modal solutions | Harmonic load |
|---|---|
| ![Modal superposition](figures/plate3a_modal.png) | ![Harmonic load](figures/plate3b_harmonic.png) |

- Q1 locks: with 16 × 16 elements its frequency is 5.3 times the exact one.
- In the finest meshes the error of the mixed frequency is about 10⁻⁵ and no longer decreases: it is
  the error of the two elements through the thickness. The minimum at n = 16 is a change of sign.
- The mixed deflection is close to the L² projection of the exact one. Its mean value is very accurate,
  while the value at the center is above the exact one by a term of order h² (0.8 % with n = 16).
