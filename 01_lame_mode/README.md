# 01 · Free vibration of a Lamé mode

**Purpose.** To check that the four formulations converge with the expected order, and that the time
integrators and the Rayleigh damping behave as predicted by the theory. There is no bending and
therefore no locking: this case does not compare the performance of the elements in thin structures.

## Problem

A square plate of 1 × 1 × 0.1 m vibrates freely in space, without supports or loads. Its motion

$$
u_x=\cos\frac{\pi x}{a}\sin\frac{\pi y}{a}\cos\omega t,\qquad
u_y=-\sin\frac{\pi x}{a}\cos\frac{\pi y}{a}\cos\omega t,\qquad u_z=0,\qquad
\omega=\frac{\sqrt2\,\pi}{a}\sqrt{\frac{\mu}{\rho}}
$$

is an exact solution of three-dimensional elasticity. Its divergence is zero and the tractions vanish
on the six faces, so no boundary condition has to be imposed.

| E | ν | ρ | Frequency | Period |
|---|---|---|---|---|
| 200 GPa | 0.3 | 7850 kg/m³ | 2213.5 Hz | 0.4518 ms |

## Scripts

| Script | Content | Time* |
|---|---|---|
| `1_mixed.py` | mixed formulation (u, σ), linear, without stabilization | 1 min |
| `2_irreducible.py` | displacement formulation, linear and quadratic | 1.5 min |
| `3_solsh_b.py` | solid–shell element with ANS and seven EAS parameters | 2.5 min |
| `4_time_integrators.py` | BDF1, BDF2, trapezoidal rule, Newmark, HHT and Rayleigh damping | 1 min |
| `5_figures.py` | figures | |

*One process. The first run takes longer because Firedrake compiles the forms.

## Convergence in space

Trapezoidal rule with Δt = T/3200, error at t = T/8. One element through the thickness.

| | |
|---|---|
| ![Deformed shape](figures/fig1a_deformed.png) | ![Error of the displacement](figures/fig1b_error_u.png) |

| Order measured in the last refinement | Mixed Q1Q1 | Q1 | ANS + EAS7 | Q2 |
|---|---|---|---|---|
| Displacement, L² norm | 1.99 | 2.00 | 1.99 | 3.00 |
| Frequency | 4.00 | 1.99 | 2.00 | 3.96 |

The figures use the number of degrees of freedom N. The mesh is refined in two directions, so an order
p in the element size is a slope −p/2. The EAS parameters are condensed and not counted.

## Convergence in time

The vibration starts from the mode of the discrete model, so that the only error is that of the time
integrator. In the last two figures the lines are the leading terms of Table 2 of the paper and the
symbols are measured. The mixed and the Q1 formulations give the same values.

| | |
|---|---|
| ![Error of the frequency](figures/fig2a_error_omega.png) | ![Error in time](figures/fig2b_error_time.png) |
| ![Period error](figures/fig3a_period_error.png) | ![Numerical damping](figures/fig3b_damping.png) |

## Damping

Left: Rayleigh damping of 5 % with 40 steps per period; the measured ratio is 4.969 %, equal to the
prediction for the trapezoidal rule. Right: energy without viscous damping, 20 steps per period.

| | |
|---|---|
| ![Rayleigh damping](figures/fig4a_rayleigh.png) | ![Energy](figures/fig4b_energy.png) |
