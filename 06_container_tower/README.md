# 06 · Ten-storey tower made of container modules

**Purpose.** To apply the formulation to a complete building: modes, response to an earthquake by direct integration
and by modal superposition, and the spectral method of the code. The mixed formulation is compared with Q1, Q2 and
the solid–shell element with ANS and EAS7.

## Problem

Ten storeys of 2.7 m. Each one has two steel modules of 6.0 × 2.4 × 2.5 m (corrugated walls of 3 mm, flat ends of
6 mm, doors and windows) and a slab of 0.2 m, which contains 90 % of the mass. The base is fixed. The ground moves with
a synthetic record compatible with the elastic spectrum of NCh433 (zone 2, soil C, R* = 1), in x and in y separately.
Rayleigh damping, 5 % in the modes 1 and 5 of the mixed model.

| Building | Components of a storey |
|---|---|
| ![Building](figures/tower1a_building.png) | ![Storey](figures/tower1b_storey.png) |

## Scripts

| Script | Content | Time* | Memory |
|---|---|---|---|
| `0_geometry.py` | geometry, openings and meshes | 1 s | |
| `1_record.py` | design spectrum and synthetic record | 10 s | |
| `2_mixed.py`, `3_irreducible.py`, `4_solsh_b.py` | matrices of each type of module and of the slab | 1 min each | 1 GB |
| `5_tower.py` | 120 modes of the tower: solid–shell, Q1, mixed, Q2 | 0.3, 0.5, 2, 3 min | 0.8, 0.8, 2.6, 3.7 GB |
| `6_direct.py` | direct integration, 8000 steps, both directions: solid–shell, Q1, mixed, Q2 | 3, 5, 27, 38 min | 0.2, 0.3, 0.8, 1.9 GB |
| `7_modal.py` | modal superposition and spectral analysis | 5 s | |
| `8_figures.py` | figures, and files for ParaView in `data/paraview/` | 1 min | |
| `9_fourier.py` | Fourier spectrum of the base shear: elements, and direct against modal for each element | 1 min | |
| `10_mesh_figures.py` | figures of the mesh and of the assembly | 1 min | 1 GB |

*Approximate, one process.

`tower.py` is not a study. It contains the assembly of the tower and the solution of its systems, which the scripts 5 and
6 share. All the storeys are equal, so the interior of a module is eliminated with one factorization per type of module, and
the memory needed is much lower than with the matrix of the complete tower.

```bash
python 0_geometry.py
python 1_record.py
python 2_mixed.py
python 4_solsh_b.py              # the lightest element
python 5_tower.py mixed solsh_b  # the damping needs the modes of the mixed formulation
python 6_direct.py mixed 100     # only 100 steps, to measure the time
python 6_direct.py solsh_b       # complete earthquake in 3 minutes
python 7_modal.py
```

The matrices are written in `data/matrices/` and are not included in the repository. The pictures need the package `vtk`.

For the study of convergence, run the scripts 2 to 4 with the arguments `2` and `3` (and `4` for the solid–shell), the
scripts 2 and 3 with `reference`, and then `python 5_tower.py convergence`. It needs 5 GB of memory. The reference of the tower,
`python 5_tower.py reference`, has 5 million unknowns and needs 10 GB. Both results are already in `data/`.

## Mesh and assembly

| Unrolled wall | Corner and folds (thickness × 10) |
|---|---|
| ![Unrolled](figures/mesh1a_unrolled.png) | ![Fold](figures/mesh1b_fold.png) |

| Walls on the mesh of the slab | System of the slabs |
|---|---|
| ![Contact](figures/mesh2a_contact.png) | ![Pattern](figures/mesh2b_pattern.png) |

## Results

| Transversal modes | Longitudinal and torsional modes |
|---|---|
| ![Transversal](figures/tower2a_transversal.png) | ![Longitudinal](figures/tower2b_longitudinal.png) |

| Error of the first frequency, small building | Error of the periods of the tower |
|---|---|
| ![Convergence](figures/tower3a_convergence.png) | ![Periods](figures/tower3b_periods.png) |

| Displacement of the roof, y | Base shear, y |
|---|---|
| ![Roof](figures/tower4a_roof.png) | ![Shear](figures/tower4b_shear.png) |

| Shear of the storeys, y | Drift of the storeys, y |
|---|---|
| ![Shear](figures/tower5a_shear.png) | ![Drift](figures/tower5b_drift.png) |

| Fourier spectrum of the base shear, y | Direct and modal, mixed formulation, y |
|---|---|
| ![Elements](figures/tower7_elements_y.png) | ![Methods](figures/tower7_methods_y_mixed.png) |

The folder `figures/` also has the spectra in x, and the comparison of both methods for the other three elements.

| Von Mises stress, first storey | Vertical stress at the base |
|---|---|
| ![Stress](figures/tower6a_stress.png) | ![Base](figures/tower6b_base.png) |

| | Mixed | Q2 | ANS + EAS7 | Q1 | Reference |
|---|---|---|---|---|---|
| Unknowns | 427 590 | 498 870 | 79 740 | 119 610 | 5 014 350 |
| First period, y [s] | 1.006 | 1.000 | 0.945 | 0.772 | 1.038 |
| First period, x [s] | 0.471 | 0.476 | 0.467 | 0.452 | 0.484 |
| Modes for 90 % of the mass, x and y | 118, 3 | 38, 3 | 38, 3 | 17, 4 | |
| Base shear in y, direct [kN] | 703 | 695 | 709 | 893 | |
| Base shear in y, modal [kN] | 703 | 695 | 708 | 894 | |
| Base shear in y, CQC [kN] | 629 | 631 | 670 | 810 | |
| Base shear in x, direct [kN] | 1245 | 1233 | 1241 | 1154 | |
| Base shear in x, modal [kN] | 1234 | 1229 | 1228 | 1156 | |
| Base shear in x, CQC [kN] | 1024 | 1015 | 1032 | 1058 | |

- With the same mesh, the mixed formulation and Q2 have the smallest errors. Q1 locks in the transversal direction, where
  the walls bend, and much less in the longitudinal one, where they work in their plane.
- The superposition of 120 modes reproduces the direct integration of each element, including that of the one that locks.
- In x the CQC base shear is 18 % lower than the direct one. The cause is the damping: Rayleigh gives 3.6 % in the first
  longitudinal mode instead of the 5 % of the spectrum. With 5 % in all the modes, the record gives 1038 kN.
- In this mesh the mixed formulation has many local modes, without mass, in the narrow strips next to the openings. That is why it
  needs 118 modes to reach 90 % of the mass in x.

## Synthetic record

| Spectrum | Acceleration |
|---|---|
| ![Spectrum](figures/record1a_spectrum.png) | ![Acceleration](figures/record1b_acceleration.png) |

| Velocity and displacement | Convergence of the adjustment |
|---|---|
| ![Motion](figures/record2a_motion.png) | ![Matching](figures/record2b_matching.png) |

The largest difference with the design spectrum between 0.02 and 4 s is 6.6 %. The peak acceleration is 0.297 g.
