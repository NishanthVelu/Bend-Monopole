# Matrix Assembly, PEC, and Feed Diagnostic

## Scope and provenance

Fixed settings: 65 mm vertical, 20 mm horizontal, 1 GHz, 1 mm radius, 90 degree bend, q32, 1 V delta-gap. No production source was changed.

Source hashes:
- `physics/thin_wire_mpiemom.py`: `51f37ba014b16159c3204b0577e9de951a8fcb9d9e3dff199b0a3c8d68be79da` (unchanged)
- `data/generate_dataset.py`: `4e7867ae49f4be6b4ea72bb3e2d3190e99ee56b791a4933ba92347337120aef2` (unchanged)

## Assembly decomposition method

`assemble_galerkin_matrix` does not expose separate terms. A diagnostic-only reproduction of its pairwise integrals accumulated direct vector, direct scalar, PEC image vector, and PEC image scalar matrices separately. Their sum and direct-only sum were checked against production PEC-on and PEC-off assembly for both meshes; relative errors are in JSON. No source was changed.

Contribution expressions: direct vector `+j k eta A`; direct scalar `-j eta/k Phi`; image vector uses reflected tangent `(-tx,+ty,-tz)`; image scalar sign is -1. Norm ratios divide by the complete PEC-on matrix; they can exceed 100% due to cancellation.

## PEC-on contributions, h=2.5 mm (34 elements; matrix 34x34)

Zin=72.64638169 + j57.12486136 ohm; condition=358.199; residual=1.284e-14; diagnostic sum vs production error=2.086e-16.

| Term | Frobenius norm | Relative complete norm | Feed-row norm | Feed-column norm | 0-5 mm block norm |
|---|---:|---:|---:|---:|---:|
| direct_vector | 22.65698 | 0.36212% | 1.549348 | 1.549348 | 4.959111 |
| direct_scalar | 6453.782 | 103.15000% | 1265.189 | 1265.189 | 2032.881 |
| image_vector | 3.00484 | 0.04803% | 1.29657 | 1.29657 | 1.905891 |
| image_scalar | 1143.145 | 18.27074% | 942.3297 | 942.3297 | 1138.514 |

Complete matrix norm=6256.697; feed current=0.010820618 A at -38.17944 degrees.

## PEC-on contributions, h=1.25 mm (68 elements; matrix 68x68)

Zin=52.48852117 + j60.42107677 ohm; condition=520.8; residual=1.983e-14; diagnostic sum vs production error=3.863e-16.

| Term | Frobenius norm | Relative complete norm | Feed-row norm | Feed-column norm | 0-5 mm block norm |
|---|---:|---:|---:|---:|---:|
| direct_vector | 12.16534 | 0.18884% | 0.5605841 | 0.5605841 | 2.58473 |
| direct_scalar | 6596.06 | 102.38884% | 1411.017 | 1411.017 | 2150.416 |
| image_vector | 1.638437 | 0.02543% | 0.6506704 | 0.6506704 | 1.106314 |
| image_scalar | 2284.94 | 35.46850% | 1883.982 | 1883.982 | 2283.138 |

Complete matrix norm=6442.167; feed current=0.012494387 A at -49.01876 degrees.

## Near-feed coefficient blocks across meshes

Aligned blocks use common physical nodes y=0, 2.5, 5 mm (3x3). Basis supports differ across meshes, so these are diagnostic coefficient comparisons, not basis-invariant operator errors.

| Term | h2.5 norm | h1.25 norm | Difference norm | Relative difference |
|---|---:|---:|---:|---:|
| direct_vector | 4.959111 | 1.384641 | 3.593935 | 72.47137% |
| direct_scalar | 2032.881 | 1750.613 | 597.8464 | 29.40883% |
| image_vector | 1.905891 | 0.6151444 | 1.343724 | 70.50370% |
| image_scalar | 1138.514 | 1615.83 | 958.8376 | 84.21834% |
| complete | 1314.788 | 1095.172 | 737.7454 | 56.11138% |

## Reciprocity / symmetry

Reciprocity is checked as complex symmetry Z=Z.T, not Hermitian symmetry.
- h=2.5 mm: direct_vector 7.499e-17, direct_scalar 2.150e-16, image_vector 9.389e-17, image_scalar 1.858e-16, complete 2.227e-16
- h=1.25 mm: direct_vector 9.038e-17, direct_scalar 3.744e-16, image_vector 9.530e-17, image_scalar 1.917e-16, complete 3.914e-16

## PEC image ablation

PEC-off is a mathematical ablation, not a physically equivalent monopole model.

| h mm | Image | R ohm | X ohm | Feed current A | Phase deg | Condition | Residual | On-off dR | On-off dX | Profile relative L2 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.5 | on | 72.646382 | 57.124861 | 0.010820618 | -38.179 | 358.199 | 1.284e-14 | n/a | n/a | n/a |
| 2.5 | off | 15.89969 | 43.976285 | 0.021384743 | -70.122 | 766.251 | 2.279e-14 | +56.74669 | +13.14858 | 0.912211 |
| 1.25 | on | 52.488521 | 60.421077 | 0.012494387 | -49.019 | 520.8 | 1.983e-14 | n/a | n/a | n/a |
| 1.25 | off | 16.283936 | 45.964399 | 0.020507083 | -70.492 | 1449.5 | 2.991e-14 | +36.20459 | +14.45668 | 0.879233 |

## Feed convention

Both meshes have feed node 0 at (0,0,0); `delta_gap_excitation` assigns the same 1 V to its column and `solve_mom` extracts that coefficient to compute Zin=V/I_feed. The feed hat support is one first element: 2.5 mm vs 1.25 mm. No finite physical gap length is specified. Point location and nodal RHS remain fixed, but this does not establish convergence of a physical feed port.

Current profiles use nodal interpolation onto a common 1701-point, 0-85 mm arclength grid:
- pec_on_vs_off_h2.5: relative L2=0.912211; max difference=0.0134788 A.
- pec_on_vs_off_h1.25: relative L2=0.879233; max difference=0.0123006 A.
- mesh_fine_vs_coarse_pec_on: relative L2=0.0297888; max difference=0.00276148 A.

## 0.625 mm refinement decision

Not run. The API supports mesh construction, but 0.625 mm is below the 1 mm radius and direct nonadjacent terms use an unregularized centerline kernel. Distinct nonadjacent segments can therefore be at sub-radius separation, a regime not established as reliable. Estimated cost is roughly four times the 68-element q32 pair count plus a 136x136 condition estimate (tens of seconds expected); the kernel limitation, rather than cost, motivates the stop.

## Conclusions and next experiment

The term decomposition reproduces production assembly to relative errors below 4e-16, and all component/complete matrices have complex-symmetry defects below 4e-16. PEC-off is only a mathematical ablation. Still, the ablation localizes most of the mesh sensitivity to the PEC-enabled operator: PEC-on impedance changes by 22.10% from 2.5 to 1.25 mm, while PEC-off changes by 4.33%. Resistance shifts by -20.16 ohm with PEC on, versus +0.384 ohm with PEC off. The image scalar matrix norm rises from 1143.1 to 2284.9; its feed-row norm roughly doubles, and the aligned near-feed coefficient block changes by 84.2%. This makes the unregularized PEC image scalar interaction near the feed the leading numerical suspect. It is a hypothesis supported by ablation and term sensitivity, not a confirmed implementation error; component norms across meshes are affected by changing basis support and dimension.

No implementation correction is established. Next, compare the image and direct operators against an independent reference on a controlled straight-wire/PEC case, and separately validate the feed port. Only then extend mesh refinement into h below radius with a justified kernel. No physical validation is claimed.

## Run status

Both requested mesh cases solved with finite matrices and passed diagnostic residual/condition gates. Production-assembly reproduction errors are recorded in JSON. No source was changed.
