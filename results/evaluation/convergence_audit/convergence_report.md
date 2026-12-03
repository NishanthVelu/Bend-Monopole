# Fixed-Geometry Numerical Convergence Audit

## Scope and method

Four requested configurations were run with the same 65 mm vertical + 20 mm horizontal, 90 degree centerline geometry, 1 GHz, 1 mm radius, 1 V delta-gap excitation, and PEC image enabled. Current profiles are compared only after interpolation onto a common arclength grid; arrays from different meshes are not compared directly. This tests numerical sensitivity of the current implementation and does not validate the EFIE or physical model.

## Source provenance

| Source | SHA256 before and after | Unchanged during run |
|---|---|---|
| `data\generate_dataset.py` | `4e7867ae49f4be6b4ea72bb3e2d3190e99ee56b791a4933ba92347337120aef2` | yes |
| `physics\thin_wire_mpiemom.py` | `51f37ba014b16159c3204b0577e9de951a8fcb9d9e3dff199b0a3c8d68be79da` | yes |

The solver and generator had pre-existing local Git changes before this audit. No source files were edited by this experiment.

## Results

| Case | Segment mm | Quadrature | Elements | Matrix | R ohm | X ohm | Feed current A (magnitude, phase in degrees) | Condition | Relative residual | Runtime s | Status / quality |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 2.5 | 32 | 34 | 34x34 | 72.646382 | 57.124861 | 0.01082062, -38.179 degrees | 358.199 | 1.216e-14 | 0.831 | pass |
| 2 | 1.25 | 32 | 68 | 68x68 | 52.488521 | 60.421077 | 0.01249439, -49.019 degrees | 520.8 | 1.783e-14 | 2.559 | pass |
| 3 | 2.5 | 16 | 34 | 34x34 | 72.544884 | 57.14784 | 0.0108283, -38.23 degrees | 358.213 | 1.239e-14 | 0.332 | pass |
| 4 | 2.5 | 64 | 34 | 34x34 | 72.672847 | 57.11883 | 0.01081862, -38.166 degrees | 358.196 | 1.222e-14 | 1.794 | pass |

## Comparison to baseline (case 1)

| Case | Complex impedance difference (ohm) | Relative impedance difference | Relative L2 current profile | Max current difference A |
|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 0 | 0 |
| 2 | 20.425581 | 0.221017 | 0.0297971 | 0.002761477 |
| 3 | 0.10406602 | 0.00112606 | 0.000120511 | 1.21933e-05 |
| 4 | 0.027143391 | 0.000293708 | 3.13872e-05 | 3.177518e-06 |

## Stability assessment

On the baseline mesh, changing quadrature from 16 to 64 changed complex impedance by 0.1041 ohm (0.1126%) and 0.02714 ohm (0.02937%), respectively, with small common-grid current-profile differences. This suggests quadrature sensitivity is low for this mesh and this range.

Halving the segment length at q32 changed complex impedance by 20.43 ohm (22.10%) and the common-grid relative L2 current profile by 2.98%. The 34-to-68 element refinement therefore shows material mesh sensitivity in input impedance. All four linear systems were finite, well-conditioned by the recorded threshold, and solved with relative residuals around 1e-14; this supports numerical solvability, not discretization convergence.

**Conclusion:** the solver appears numerically stable as a linear-system solve for these four cases, but the output is not yet stable with respect to mesh refinement. The result justifies a broader mesh-convergence study to investigate the impedance change; it does not justify treating the 2.5 mm baseline as converged or physically validated.

## Interpretation

The requested four cases provide a small sensitivity check: case 2 changes the mesh at q32; cases 3 and 4 change quadrature at the baseline mesh. These are not a full mesh-by-quadrature interaction study and do not establish asymptotic convergence. A low linear-system residual only indicates that the assembled linear system was solved accurately.

Stability conclusion is limited to the observed four configurations. No physical validation claim is made.

## Warnings, failures, and quality gates

Quality gates shown are condition number <= 1e8 and scaled linear residual <= 1e-9, based on existing generator defaults. They are diagnostic thresholds, not correctness certificates.
- No runtime warnings, errors, or failed numerical quality gates were recorded; source hashes were unchanged.

## Reproducibility notes

The exact settings, per-case measurements, runtime, status, quality checks, and source hashes are recorded in the companion JSON. Solver timing is machine- and environment-dependent. The experiment did not invoke training or alter datasets/checkpoints.
