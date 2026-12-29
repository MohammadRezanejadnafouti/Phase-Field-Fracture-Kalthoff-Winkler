# Phase-Field Fracture: Kalthoff–Winkler Dynamic Shear

A two-dimensional numerical study of dynamic brittle fracture under impact-induced shear loading, based on the Kalthoff–Winkler benchmark in Section 4.3 of Borden et al. (2012). The implementation combines the AT2 phase-field model, a tension–compression spectral energy split, explicit one-corrector HHT-α time integration, and online adaptive mesh refinement (AMR) using FEniCSx.

## Crack evolution

![Animated phase-field crack growth](figures/Winkler_crack_growth.gif)

The animation is reconstructed from the archived numerical damage fields, sampled approximately every 2 μs. The white horizontal line marks the original geometric notch; the colored region represents phase-field damage, with yellow indicating nearly complete damage.

![Crack progression at eight representative times](figures/Winkler_crack_evolution.png)

## 1. Problem definition

The computational domain is the 100 mm × 100 mm symmetric half-specimen. A sharp, 50 mm long horizontal notch at y = 25 mm is represented by disconnected mesh surfaces, not by an initially prescribed damage field. Horizontal velocity is prescribed on the left edge below the notch, and vertical displacement is constrained along the bottom symmetry boundary. The remaining boundaries are traction-free.

| Parameter | Value |
| --- | ---: |
| Young's modulus, E | 190 GPa |
| Poisson's ratio, ν | 0.30 |
| Density, ρ | 8,000 kg/m³ |
| Critical fracture energy, Gc | 22,130 J/m² |
| Borden length scale, ℓ₀ | 0.195 mm |
| AT2 length scale in this implementation, ℓ = 2ℓ₀ | 0.390 mm |
| Prescribed impact velocity | 16.5 m/s |
| Linear velocity ramp duration | 1 μs |
| Phase-field viscosity | 0 |
| Residual stiffness | 0 |
| Final simulation time | 100 μs |

## 2. Numerical formulation

- Small-strain isotropic elasticity under plane-strain conditions.
- Two-dimensional linear triangular finite elements: P1 displacement and damage fields, with a DG0 history field.
- Tension–compression spectral splitting of the elastic energy and quadratic degradation of its tensile contribution.
- AT2 fracture energy, using a history field to resist crack healing.
- Row-sum lumped mass and an explicit HHT-α mechanical update with one corrector, followed by the history and damage solves.
- Adaptive triangular refinement localized near the notch-connected crack front, with transfer of the displacement, velocity, acceleration, damage, and history fields.

The damage parameter is defined so that d = 0 denotes intact material and d = 1 denotes fully damaged material. The Borden phase-field variable is c = 1 − d.

| Integration / refinement setting | Value |
| --- | ---: |
| HHT parameter, α | −0.1 |
| β | 0.3025 |
| γ | 0.6 |
| Target triangle diameter for refinement | 0.195 mm |
| Minimum AMR check interval | 0.20 μs |
| Critical time step (recorded) | 4.969 ns |
| Nominal selected time step (recorded) | 1.988 ns |
| Number of completed time steps | 50,311 |

The local refinement procedure operates during the simulation. It is therefore a different computational strategy from the iterative simulation/refinement approach and spline discretization in the reference paper.

## 3. Archived numerical results

![Final crack pattern and notch-to-tip angle](figures/Winkler_final_crack.png)

| Quantity | Archived result |
| --- | ---: |
| Initial nodal count after startup refinement | 7,159 |
| Final nodal count | 23,571 |
| First saved snapshot with maximum d ≥ 0.75 | 20.999 μs |
| First tracked arrival at the upper boundary | 86.268 μs |
| Notch-to-tip angle at first boundary arrival | 64.82° |
| Final tracked tip position | (85.97, 100.00) mm |
| Final notch-to-tip angle | 64.38° |
| Final elastic energy per unit thickness | 2,217.01 J/m |
| Final fracture energy per unit thickness | 4,298.48 J/m |
| Final kinetic energy per unit thickness | 13,384.63 J/m |
| Final external work per unit thickness | 19,626.41 J/m |
| Final energy-balance residual relative to external work | 1.39% |

These results reproduce the expected single inclined crack. Borden et al. report a boundary-intersection angle somewhat greater than 65°, compared with the experimental angle of approximately 70°. The archived path and angle agree reasonably well with this numerical benchmark, but do not constitute a full independent validation.

**Limitations.** The original run was not repeated while preparing this repository. No independent mesh/time-step convergence study or point-by-point comparison with the reference solution is included. Raw damage values slightly overshoot the nominal interval [0, 1] (observed range approximately −0.000070 to 1.00832). The recorded instantaneous tip-speed history contains isolated tracking jumps; it should not be interpreted quantitatively without further investigation. The phase-field contours use display-only triangulation of nodal coordinates, not the original adaptive element connectivity. The color scale is clipped to [0, 1] solely for visualization; raw values are retained.

## 4. Repository contents

```text
.
├── borden_at2_explicit_adaptive.py          # Original solver
├── kalthoff_winkler_half_coarse_AMR.msh     # Original Gmsh input mesh
├── figures/
│   ├── Winkler_crack_growth.gif
│   ├── Winkler_crack_evolution.png
│   └── Winkler_final_crack.png
├── postprocessing/
│   ├── plot_damage_evolution.py
│   └── csv_damage_to_paraview.py
├── results/
│   ├── damage_snapshots_csv/               # Eight original snapshot CSVs
│   ├── snapshot_manifest.csv
│   ├── global_results.csv.gz               # All original scalar history rows
│   ├── hht_step_diagnostics.csv.gz          # All original step diagnostics
│   ├── global_results_sampled.csv           # Readable, sampled scalar history
│   ├── runtime_summary.csv
│   └── run_log.txt
└── requirements-postprocessing.txt
```

The checked-in PNG and GIF figures are the same visualizations prepared from the originally archived run. Only the eight representative field snapshots are included to keep the repository lightweight. Full scalar histories are preserved losslessly in compressed CSV format; redundant scalar-history views, the complete 101-snapshot field sequence, and derived VTU/PVD and HDF5/XDMF files are not bundled.

## 5. Running the solver

Use a compatible FEniCSx/DOLFINx environment with UFL, MPI/mpi4py, PETSc/petsc4py, NumPy, SciPy, and meshio installed. The archived software versions were not recorded, and dependency compatibility has not been independently validated.

From the repository root, run in **serial** (the original adaptive state-transfer implementation is serial-specific):

```bash
python borden_at2_explicit_adaptive.py
```

The default mesh is the supplied Gmsh file. The original script writes the complete results to `Kalthoff_HHT_TipLocal_AMR_kalthoff_winkler_half_coarse_AMR/`. Environment variables `BORDEN_MESH_FILE` and `BORDEN_OUTPUT` can override the mesh file and output path. The archived run took approximately 4.18 hours; execution time depends on hardware and environment.

## 6. Post-processing

The supplied plotting script does not require FEniCSx.

```bash
python -m pip install -r requirements-postprocessing.txt
python postprocessing/plot_damage_evolution.py
```

This renders new PNGs and an animation from the **included eight** snapshots into `rendered_figures/`. It does not overwrite the checked-in figures. To reconstruct the full temporal sequence after a new simulation, point the script to the solver's output directory:

```bash
python postprocessing/plot_damage_evolution.py \
  --results Kalthoff_HHT_TipLocal_AMR_kalthoff_winkler_half_coarse_AMR
```

The checked-in GIF contains 51 frames created from the full original saved sequence and cannot be reproduced frame-for-frame from only the eight bundled samples. 

For visualization in ParaView:

```bash
python postprocessing/csv_damage_to_paraview.py --output rendered_figures/paraview_damage
```

Open the generated `damage_evolution.pvd` file in ParaView and color by `damage_d`. This converter reconstructs Delaunay connectivity for visualization only; it does **not** reconstruct the true AMR topology or distinguish coincident nodes on opposite notch faces. Do not use these converted files as the basis for mesh convergence or other topology-dependent calculations.

## References

1. Borden, M. J., Verhoosel, C. V., Scott, M. A., Hughes, T. J. R., & Landis, C. M. (2012). A phase-field description of dynamic brittle fracture. *Computer Methods in Applied Mechanics and Engineering*, 217–220, 77–95. [https://doi.org/10.1016/j.cma.2012.01.008](https://doi.org/10.1016/j.cma.2012.01.008)
2. Miehe, C., Hofacker, M., & Welschinger, F. (2010). A phase field model for rate-independent crack propagation: Robust algorithmic implementation based on operator splits. *Computer Methods in Applied Mechanics and Engineering*, 199, 2765–2778. [https://doi.org/10.1016/j.cma.2010.04.011](https://doi.org/10.1016/j.cma.2010.04.011)

## Author

Mohammad Rezanejadnafouti
