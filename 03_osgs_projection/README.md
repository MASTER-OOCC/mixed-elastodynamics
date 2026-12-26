# 03 · Orthogonal projection of the subscale

**Purpose.** To measure what the stabilization (OSGS) adds at small strains: the energy dissipated when
the projection is computed in a single pass, the additional stiffness, and the cost of the consistent projection.

## Problem

The plate of case 02 (10 × 10 × 0.05 m, L/t = 200) without viscous damping, with 16 × 16 × 2 elements of
different size in the plane. The trapezoidal rule conserves the energy, so any loss comes from the projection.

- **Consistent:** the step is repeated until the projection is the one of the present residual.
- **Single pass:** the projection of the previous step is used and each step is solved once.

The parameter τ is either uniform (defined with the thickness of the element) or variable (defined with the
cube root of its volume). The values below are its mean.

## Scripts

| Script | Content | Time* |
|---|---|---|
| `1_dissipation.py` | energy, damping ratio, frequency and iterations | 8 min |
| `2_impulse.py` | local impulse: are the high modes filtered? | 2 min |
| `3_figures.py` | figures | |

*Approximate, one process.

## Results

| Mesh and variable τ | Energy of the first mode |
|---|---|
| ![Mesh](figures/osgs1a_mesh.png) | ![Energy](figures/osgs1b_energy.png) |

| Damping and τ | Damping and time step |
|---|---|
| ![Damping and tau](figures/osgs2a_tau.png) | ![Damping and time step](figures/osgs2b_dt.png) |

| First frequency | Iterations of the consistent projection |
|---|---|
| ![Frequency](figures/osgs3a_omega.png) | ![Iterations](figures/osgs3b_iterations.png) |

- The consistent projection conserves the energy. The single pass also does if τ is uniform.
- With a variable τ the single pass dissipates as ½ χ ω Δt. With τ = 0.001 it is a damping ratio of 7·10⁻¹⁰.
- The single pass does not filter the high modes: the impulse loses 0.2 % of its energy in five periods with τ = 0.1.
- The stiffness is more sensitive: τ = 0.001 raises the first frequency by 1.3 %, and τ = 0.1 by 59 to 64 %.
