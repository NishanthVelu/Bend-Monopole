# Fine-Mesh Mesh/Quadrature Interaction Audit

## Scope and provenance

Fixed settings: 65 mm vertical, 20 mm horizontal, 90 degree bend, 1 GHz, 1 mm radius, 1 V delta-gap, PEC image enabled. The prior 1.25 mm/q32 case was reused for impedance and solver metrics only after verifying identical settings and matching current generator/solver hashes. The previous JSON did not save nodal profiles; the same q32 configuration was repeated to recover its profile. The 34-element q32/q64 cases were also repeated only to recover profiles. No new mesh or quadrature settings beyond the requested 1.25 mm q16/q64 were run.

Source hashes (before/after):

- `data/generate_dataset.py`: `4e7867ae49f4be6b4ea72bb3e2d3190e99ee56b791a4933ba92347337120aef2` (unchanged)
- `physics/thin_wire_mpiemom.py`: `51f37ba014b16159c3204b0577e9de951a8fcb9d9e3dff199b0a3c8d68be79da` (unchanged)

## Fine mesh results

| Segment mm | q | Elements | Matrix | R ohm | X ohm | Feed current magnitude A | Phase deg | Condition | Residual | Runtime s | Provenance/status |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1.25 | 16 | 68 | 68x68 | 52.446826 | 60.41373 | 0.012499523 | -49.0379 | 520.8102 | 2.107e-14 | 1.269 | new run |
| 1.25 | 32 | 68 | 68x68 | 52.488521 | 60.421077 | 0.012494387 | -49.0188 | 520.8003 | 1.783e-14 | 2.559 | reused existing; provenance verified |
| 1.25 | 64 | 68 | 68x68 | 52.49923 | 60.422962 | 0.012493069 | -49.0139 | 520.7978 | 1.968e-14 | 7.085 | new run |

## Mesh and quadrature comparisons

| Comparison | dR ohm | dX ohm | Complex delta ohm | Relative complex delta |
|---|---:|---:|---:|---:|
| fine_q16_to_q32 | 0.041695074 | 0.0073467773 | 0.042337387 | 0.000529197 |
| fine_q32_to_q64 | 0.010709284 | 0.0018854579 | 0.010873993 | 0.000135864 |
| fine_q16_to_q64 | 0.052404358 | 0.0092322352 | 0.05321138 | 0.000665117 |
| mesh_q32_coarse_to_fine | -20.157861 | 3.2962154 | 20.425581 | 0.221017 |
| mesh_q64_coarse_to_fine | -20.173616 | 3.3041318 | 20.442409 | 0.221159 |

## Shared-arclength current profile comparisons

Profile differences use linear interpolation on the same 1701-point, 0-85 mm conductor-arclength grid. Region shares describe squared difference energy and indicate localization.

| Comparison | Relative L2 | Max difference A | First 5 mm error share | First 10 mm | Remaining vertical | Horizontal arm |
|---|---:|---:|---:|---:|---:|---:|
| fine_q16_vs_q32 | 5.068528e-05 | 6.611994e-06 | 86.346% | 87.805% | 11.635% | 0.560% |
| fine_q64_vs_q32 | 1.302679e-05 | 1.697357e-06 | 86.159% | 87.637% | 11.795% | 0.568% |
| fine_q64_vs_q16 | 6.371115e-05 | 8.309351e-06 | 86.308% | 87.771% | 11.668% | 0.562% |
| mesh_change_q32_fine_vs_coarse | 0.02978881 | 0.002761477 | 49.360% | 55.685% | 41.366% | 2.949% |
| mesh_change_q64_fine_vs_coarse | 0.0297998 | 0.00276295 | 49.400% | 55.721% | 41.333% | 2.946% |

## Source-level numerical audit

Source for all implementation findings: `physics/thin_wire_mpiemom.py`.

- `element_quadrature`: Gauss-Legendre points map to u in [0,1]; local hat functions are 1-u and u, with ds weights. Assembly sums over observation and source hats (Galerkin testing). The open-end node is removed from the unknown/test set.
- `assemble_galerkin_matrix` self pairs: direct Green kernel uses R_eff=sqrt((s-s')^2+a^2). Adjacent pairs use endpoint-clustered t^2 quadrature at order max(16,2q) and R_eff=sqrt(R^2+a^2). Nonadjacent pairs use ordinary centerline R and are not radius-regularized.
- Direct vector potential entry is the double integral of f_m f_n (t_m dot t_n) G, multiplied by +j k eta. Scalar potential entry is the double integral of (df_m/ds)(df_n/ds') G, multiplied by -j eta/k.
- PEC image reflects source y and tangent as (-tx,+ty,-tz); scalar image sign defaults to -1. Image Green function uses R_img directly, without finite-radius regularization, for every pair class.
- `delta_gap_excitation` puts the specified voltage in the feed basis coefficient. `solve_mom` solves ZI=V, extracts `I[mesh.feed_node]`, then computes Zin=V/I_feed. This feed indexing is correct for this `build_mesh` geometry where feed node is zero; a generalized nonzero feed node needs node-to-column mapping.
- The finite-radius treatment is therefore not uniform across self, adjacent, nonadjacent, and image terms. This is a verified formulation choice in the code, not by itself proof of an error. The PEC assembly comment describes its baseline as validated, but the reviewed project reports do not substantiate that claim.

## Conclusions and limitations

At 68 elements, q16-to-q32 relative complex-impedance change is 0.0529%; q32-to-q64 is 0.0136%; q16-to-q64 is 0.0665%. The successive change decreases, which is evidence of quadrature stability over these tested orders, but three orders do not prove asymptotic convergence.
Mesh refinement changes resistance by about -20.16 ohm and reactance by +3.30 ohm at q32 (nearly identical at q64), so the resistance change dominates the impedance shift. For mesh-refinement current differences, about 49.4% of squared error lies in the first 5 mm and 55.7% in the first 10 mm; about 41.3% remains over the rest of the vertical arm and 2.95% over the horizontal arm. The discrepancy is feed-weighted, but it is not confined to the feed region. By contrast, q16/q32/q64 current differences at 68 elements are very small in relative L2 and about 86% of their small error energy lies in the first 5 mm.

No physical validation is claimed. The requested interaction check does not establish mesh convergence or validate image/feed physics. No implementation correction is established by this evidence. A separate controlled follow-up should isolate the PEC image and near-feed contributions (for example, report direct and image matrix/current contributions separately while varying image-kernel treatment in a diagnostic-only branch) and compare against an independently justified reference before proposing a production fix. The current unregularized nonadjacent/image kernels and the unsupported 'validated baseline' code comment are review items, not confirmed bugs.

## Run log and failures

No runtime warnings, failed runs, or failed numerical quality gates were recorded for the profile-recovery/new runs.

The companion JSON contains full case diagnostics, source provenance, comparison metrics, and region-specific profile-error shares.
