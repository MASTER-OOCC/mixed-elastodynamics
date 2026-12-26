# mixed-elastodynamics

Verification and application examples of the paper on the **mixed displacement–stress formulation
for the dynamic and modal analysis of thin-walled structures** at small strains.

Each example is a short, independent [Firedrake](https://www.firedrakeproject.org) script, written to
be read together with the paper. The scripts repeat the mesh, the material and the time loop on
purpose: none of them imports another one. The exception is the building of the case 06, whose assembly is in a common file.

| Case | What it verifies | Formulations |
|---|---|---|
| [01_lame_mode](01_lame_mode/README.md) | convergence in space and in time, algorithmic and viscous damping | mixed Q1Q1, Q1, Q2, solid–shell ANS + EAS7 |
| [02_nafems_13](02_nafems_13/README.md) | locking in a thin plate, sudden and harmonic loads, modal superposition | the same |
| [03_osgs_projection](03_osgs_projection/README.md) | dissipation, stiffness and cost of the stabilization (OSGS) | mixed Q1Q1, stabilized |
| [04_slenderness](04_slenderness/README.md) | locking and slenderness, L/t from 10 to 10 000 | mixed Q1Q1, Q1, Q2, solid–shell ANS + EAS7 |
| [05_modal_reconstruction](05_modal_reconstruction/README.md) | response reconstructed with an increasing number of modes | mixed Q1Q1, Q1 |
| [06_container_tower](06_container_tower/README.md) | application: ten-storey building under an earthquake, direct and modal solutions | mixed Q1Q1, Q1, Q2, solid–shell ANS + EAS7 |

## How to run

```bash
cd 01_lame_mode
python 1_mixed.py                # one formulation per script
python 2_irreducible.py
python 3_solsh_b.py
python 4_time_integrators.py
python 5_figures.py              # reads data/ and draws; Firedrake is not needed
```

Every script starts with its equations, its units and its output files. The results of the paper are
already in `data/` and `figures/`, so the figures can be redrawn without running the simulations.

**Requirements:** Firedrake (tested with 2025.10.4) with MUMPS, NumPy, SciPy and Matplotlib; mpmath for the reference solutions, and
vtk for the pictures of the case 06. With LuaLaTeX installed, the text of the figures is typeset by LaTeX.

## Contents of a case

| File or folder | Content |
|---|---|
| `README.md` | problem, exact solution, results and figures |
| `0_…` to `4_…` | reference solution and simulations |
| last script | figures, with the colors and sizes of [`style.py`](style.py) |
| `data/` | results in CSV; fields for ParaView in `data/paraview/` (created when the scripts run) |
| `figures/` | PNG for the repository; PDF for the paper in `figures/pdf/` |

## License

[MIT](LICENSE)
