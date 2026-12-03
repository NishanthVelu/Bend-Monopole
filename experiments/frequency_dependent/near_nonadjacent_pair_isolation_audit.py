from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

EXPECTED_SHA256 = "cb6818e5680b7ec06ec92d0d853c9032f8a75e96408dc7883ca61c4b79cc2701"
C0 = 299_792_458.0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def segment_distance(p1, q1, p2, q2):
    # Closest distance between two finite 3-D line segments.
    u = q1 - p1
    v = q2 - p2
    w = p1 - p2
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    D = a * c - b * b
    small = 1e-30
    sN, sD = D, D
    tN, tD = D, D
    if D < small:
        sN, sD = 0.0, 1.0
        tN, tD = e, c
    else:
        sN = b * e - c * d
        tN = a * e - b * d
        if sN < 0.0:
            sN, tN, tD = 0.0, e, c
        elif sN > sD:
            sN, tN, tD = sD, e + b, c
    if tN < 0.0:
        tN = 0.0
        if -d < 0.0:
            sN = 0.0
        elif -d > a:
            sN = sD
        else:
            sN, sD = -d, a
    elif tN > tD:
        tN = tD
        if (-d + b) < 0.0:
            sN = 0.0
        elif (-d + b) > a:
            sN = sD
        else:
            sN, sD = (-d + b), a
    sc = 0.0 if abs(sN) < small else sN / sD
    tc = 0.0 if abs(tN) < small else tN / tD
    delta = w + sc * u - tc * v
    return float(np.linalg.norm(delta))


def main():
    ap = argparse.ArgumentParser(
        description="Read-only isolation of near-nonadjacent direct EFIE pair contributions."
    )
    ap.add_argument("--quadrature-order", type=int, default=64)
    ap.add_argument("--meshes-mm", type=float, nargs="+", default=[2.5, 1.25, 0.625])
    ap.add_argument("--geometries-mm", type=float, nargs=2, action="append",
                    metavar=("VERTICAL", "HORIZONTAL"))
    ap.add_argument("--radius-mm", type=float, default=1.0)
    ap.add_argument("--near-radius-multipliers", type=float, nargs="+", default=[1.0, 1.5, 2.0])
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    solver_path = root / "physics" / "thin_wire_mpiemom.py"
    if not solver_path.is_file():
        raise FileNotFoundError(solver_path)
    before = sha256(solver_path)
    if before != EXPECTED_SHA256:
        raise RuntimeError(
            f"Protected solver hash mismatch. Expected {EXPECTED_SHA256}, got {before}. Stop."
        )

    sys.path.insert(0, str(root))
    import physics.thin_wire_mpiemom as solver

    # Instrument a runtime-only copy of the existing diagnostic assembler.
    # This adds per-element-pair direct matrices to its return value. No
    # production source file is edited or monkey-patched.
    source = inspect.getsource(solver.assemble_galerkin_matrix_with_diagnostics)
    required = [
        "Z = np.zeros((n_unknown, n_unknown), dtype=complex)",
        "Z[col_m, col_n] += direct",
        "return Z, d",
    ]
    if not all(token in source for token in required):
        raise RuntimeError("Audited diagnostic assembler source layout changed; refusing instrumentation.")
    source = source.replace(
        required[0],
        required[0] + "\n    pair_matrices = {}",
        1,
    )
    source = source.replace(
        required[1],
        required[1] + """
                    pair_key = (em.index, en.index)
                    if pair_key not in pair_matrices:
                        pair_matrices[pair_key] = np.zeros_like(Z)
                    pair_matrices[pair_key][col_m, col_n] += direct""",
        1,
    )
    source = source.replace(required[2], "return Z, d, pair_matrices", 1)
    namespace = vars(solver).copy()
    exec(compile(source, "<runtime_pair_audit_instrumentation>", "exec"), namespace)
    assemble_instrumented = namespace["assemble_galerkin_matrix_with_diagnostics"]

    geometries = args.geometries_mm or [[60.0, 15.0], [60.0, 30.0]]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = root / "experiments" / "frequency_dependent" / f"near_nonadjacent_pair_isolation_{stamp}"
    out.mkdir(parents=True, exist_ok=False)

    pair_rows, group_rows, case_rows = [], [], []
    for vertical_mm, horizontal_mm in geometries:
        frequency = C0 / (4.0 * vertical_mm * 1e-3)
        for mesh_mm in args.meshes_mm:
            mesh = solver.build_mesh(
                vertical_length_mm=vertical_mm,
                horizontal_length_mm=horizontal_mm,
                bend_angle_deg=90.0,
                segment_length_mm=mesh_mm,
                wire_radius_mm=args.radius_mm,
            )
            xyz = np.asarray([[n.x_m, n.y_m, n.z_m] for n in mesh.nodes], dtype=float)
            for pec in (False, True):
                case = f"V{vertical_mm:g}_H{horizontal_mm:g}_M{mesh_mm:g}_PEC{int(pec)}_Q{args.quadrature_order}"
                print(f"Auditing {case}", flush=True)
                Z, diag, pair_mats = assemble_instrumented(
                    mesh,
                    frequency_hz=frequency,
                    quadrature_order=args.quadrature_order,
                    include_pec_image=pec,
                    image_scalar_sign=-1.0,
                )
                rhs = solver.delta_gap_excitation(mesh, voltage_V=1.0 + 0j)
                baseline_i = np.linalg.solve(Z, rhs)
                baseline_zin = 1.0 / baseline_i[mesh.feed_node]
                direct_total = sum(pair_mats.values(), start=np.zeros_like(Z))
                reconstruction_error = float(
                    abs(np.linalg.norm(direct_total - np.zeros_like(direct_total), "fro")
                        - diag.total_direct)
                    / max(diag.total_direct, np.finfo(float).tiny)
                )
                # Per-pair direct blocks. PEC image terms remain in the full
                # matrix but are intentionally not attributed to direct pairs.
                near_mats = {m: np.zeros_like(Z) for m in args.near_radius_multipliers}
                near_counts = {m: 0 for m in args.near_radius_multipliers}
                for (ei, ej), block in pair_mats.items():
                    em, en = mesh.elements[ei], mesh.elements[ej]
                    if ei == ej or solver._is_adjacent(em, en):
                        continue
                    p1 = xyz[em.start_node]; q1 = xyz[em.end_node]
                    p2 = xyz[en.start_node]; q2 = xyz[en.end_node]
                    dmin = segment_distance(p1, q1, p2, q2)
                    block_norm = float(np.linalg.norm(block, "fro"))
                    block_max = float(np.max(np.abs(block))) if block.size else 0.0
                    block_sum = complex(np.sum(block))
                    row = {
                        "case_id": case,
                        "element_i": ei,
                        "element_j": ej,
                        "topological_separation": abs(ei-ej),
                        "minimum_segment_distance_mm": dmin * 1e3,
                        "wire_radius_mm": args.radius_mm,
                        "distance_over_radius": dmin / (args.radius_mm * 1e-3),
                        "direct_pair_block_frobenius": block_norm,
                        "direct_pair_block_max_abs": block_max,
                        "direct_pair_block_signed_sum_real": block_sum.real,
                        "direct_pair_block_signed_sum_imag": block_sum.imag,
                        "pec_image_enabled_in_full_system": int(pec),
                    }
                    pair_rows.append(row)
                    for mult in args.near_radius_multipliers:
                        if dmin <= mult * args.radius_mm * 1e-3:
                            near_mats[mult] += block
                            near_counts[mult] += 1

                for mult in args.near_radius_multipliers:
                    N = near_mats[mult]
                    # This is an omission sensitivity diagnostic, not a
                    # physically valid alternative EFIE model.
                    Z_omit = Z - N
                    try:
                        i_omit = np.linalg.solve(Z_omit, rhs)
                        zin_omit = 1.0 / i_omit[mesh.feed_node]
                        zin_change = abs(zin_omit - baseline_zin) / max(abs(baseline_zin), 1e-300) * 100
                        feed_change = abs(i_omit[mesh.feed_node] - baseline_i[mesh.feed_node]) / max(abs(baseline_i[mesh.feed_node]), 1e-300) * 100
                        cond_omit = float(np.linalg.cond(Z_omit))
                        solve_status = "ok"
                    except Exception as exc:
                        zin_omit = complex(np.nan, np.nan)
                        zin_change = feed_change = cond_omit = float("nan")
                        solve_status = repr(exc)
                    group_rows.append({
                        "case_id": case,
                        "near_cutoff_radii": mult,
                        "near_cutoff_mm": mult * args.radius_mm,
                        "near_nonadjacent_pair_count": near_counts[mult],
                        "near_direct_matrix_frobenius": float(np.linalg.norm(N, "fro")),
                        "near_direct_matrix_max_abs": float(np.max(np.abs(N))) if N.size else 0.0,
                        "near_direct_matrix_signed_sum_real": float(np.sum(N).real),
                        "near_direct_matrix_signed_sum_imag": float(np.sum(N).imag),
                        "near_direct_to_full_matrix_norm_ratio": float(np.linalg.norm(N, "fro") / max(np.linalg.norm(Z, "fro"), 1e-300)),
                        "baseline_R_ohm": float(baseline_zin.real),
                        "baseline_X_ohm": float(baseline_zin.imag),
                        "omission_R_ohm": float(zin_omit.real),
                        "omission_X_ohm": float(zin_omit.imag),
                        "omission_impedance_change_percent": float(zin_change),
                        "omission_feed_current_change_percent": float(feed_change),
                        "omission_condition_number": float(cond_omit),
                        "omission_solve_status": solve_status,
                        "interpretation": "diagnostic omission only; not a candidate physical model",
                    })
                case_rows.append({
                    "case_id": case,
                    "unknown_count": int(Z.shape[0]),
                    "condition_number": float(np.linalg.cond(Z)),
                    "baseline_R_ohm": float(baseline_zin.real),
                    "baseline_X_ohm": float(baseline_zin.imag),
                    "direct_pair_matrix_count": len(pair_mats),
                    "direct_pair_sum_reconstruction_error": reconstruction_error,
                    "direct_self_frobenius": float(diag.direct_self),
                    "direct_adjacent_frobenius": float(diag.direct_adjacent),
                    "direct_nonadjacent_frobenius": float(diag.direct_nonadjacent),
                    "image_self_frobenius": float(diag.image_self),
                    "image_adjacent_frobenius": float(diag.image_adjacent),
                    "image_nonadjacent_frobenius": float(diag.image_nonadjacent),
                    "pec_image_enabled": int(pec),
                })

    write_csv(out / "near_nonadjacent_pair_contributions.csv", pair_rows)
    write_csv(out / "near_nonadjacent_group_omission_sensitivity.csv", group_rows)
    write_csv(out / "case_summary.csv", case_rows)
    after = sha256(solver_path)
    integrity = {
        "solver_sha256_before": before,
        "solver_sha256_after": after,
        "solver_unchanged": before == after,
        "expected_solver_sha256": EXPECTED_SHA256,
        "quadrature_order": args.quadrature_order,
        "geometries_mm": geometries,
        "mesh_sizes_mm": args.meshes_mm,
        "pec_states": [False, True],
        "wire_radius_mm": args.radius_mm,
        "near_cutoff_radii": args.near_radius_multipliers,
        "scope": "per-pair direct nonadjacent interaction isolation; omission is diagnostic only, not an alternate physical model",
        "case_count": len(case_rows),
        "pair_rows": len(pair_rows),
        "group_rows": len(group_rows),
    }
    (out / "integrity.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")
    print("\nCompleted.")
    print(f"Output: {out}")
    print(f"Cases: {len(case_rows)}")
    print(f"Pair rows: {len(pair_rows)}")
    print(f"Solver unchanged: {before == after}")
    if before != after:
        raise RuntimeError("Protected solver hash changed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
