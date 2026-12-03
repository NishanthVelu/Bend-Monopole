"""
Independent EFIE near-radius interaction isolation and reciprocity audit.

Run from repository root:
python experiments/frequency_dependent/run_near_radius_isolation_audit.py

Diagnostic only. Does not modify production solver or geometry files.
Creates a new timestamped output directory; never overwrites prior results.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physics.thin_wire_mpiemom import (  # noqa: E402
    C0, ETA0, assemble_galerkin_matrix, build_mesh, delta_gap_excitation,
)

FREQ = 1.0e9
VERTICAL_MM = 60.0
HORIZONTAL_MM = 25.0
RADIUS_MM = 1.0
BEND_DEG = 90.0
MESHES_MM = (0.8333333333333334, 0.625, 0.5)
ORDERS = (32, 64, 128, 256)
PEC_IMAGE = True
IMAGE_SCALAR_SIGN = -1.0
VOLTAGE = 1.0 + 0.0j
NEAR_RADIUS_FACTOR = 1.0
EPS = np.finfo(float).eps

OUT_ROOT = ROOT / "experiments" / "frequency_dependent" / "near_radius_isolation_audits"
SOLVER_PATH = ROOT / "physics" / "thin_wire_mpiemom.py"
GEOMETRY_PATH = ROOT / "geometry" / "bend_monopole.py"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gauss01(q: int):
    x, w = np.polynomial.legendre.leggauss(q)
    return 0.5 * (x + 1.0), 0.5 * w


def xyz(node):
    return np.array([node.x_m, node.y_m, node.z_m], dtype=float)


def segment_distance(p1, q1, p2, q2):
    """Robust closest distance between two finite 3-D segments."""
    u, v, w = q1 - p1, q2 - p2, p1 - p2
    a, b, c = float(u @ u), float(u @ v), float(v @ v)
    d, e = float(u @ w), float(v @ w)
    small = 1e-30
    D = a * c - b * b
    sN, sD, tN, tD = D, D, D, D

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
            sN, sD = -d + b, a

    sc = 0.0 if abs(sN) < small else sN / sD
    tc = 0.0 if abs(tN) < small else tN / tD
    return float(np.linalg.norm(w + sc * u - tc * v))


def pair_block(mesh, em, en, q: int, radius_kernel: bool):
    """Independent product-Gauss 2x2 block for one ordered nonadjacent pair."""
    u, w = gauss01(q)
    p0, p1 = xyz(mesh.nodes[em.start_node]), xyz(mesh.nodes[em.end_node])
    q0, q1 = xyz(mesh.nodes[en.start_node]), xyz(mesh.nodes[en.end_node])
    P = p0[None, :] + u[:, None] * (p1 - p0)[None, :]
    Q = q0[None, :] + u[:, None] * (q1 - q0)[None, :]
    Rvec = P[:, None, :] - Q[None, :, :]
    R = np.linalg.norm(Rvec, axis=2)
    if radius_kernel:
        R = np.sqrt(R * R + mesh.radius_m * mesh.radius_m)
    if np.any(R <= 0.0):
        raise ValueError("Nonpositive distance in selected nonadjacent pair.")

    k = 2.0 * np.pi * FREQ / C0
    G = np.exp(-1j * k * R) / (4.0 * np.pi * R)
    W = (w[:, None] * em.length_m) * (w[None, :] * en.length_m) * G
    bm, bn = (1.0 - u, u), (1.0 - u, u)
    dm = (-1.0 / em.length_m, 1.0 / em.length_m)
    dn = (-1.0 / en.length_m, 1.0 / en.length_m)
    tm = np.array([em.tx, em.ty, em.tz], dtype=float)
    tn = np.array([en.tx, en.ty, en.tz], dtype=float)
    tangent_dot = float(tm @ tn)

    A = np.empty((2, 2), dtype=complex)
    Phi = np.empty((2, 2), dtype=complex)
    int_G = np.sum(W)
    for i in range(2):
        for j in range(2):
            A[i, j] = tangent_dot * np.sum(W * bm[i][:, None] * bn[j][None, :])
            Phi[i, j] = int_G * dm[i] * dn[j]
    return 1j * k * ETA0 * A - 1j * ETA0 / k * Phi


def add_block(Z, mesh, em, en, block):
    nodes_m = (em.start_node, em.end_node)
    nodes_n = (en.start_node, en.end_node)
    for i, ni in enumerate(nodes_m):
        if ni >= mesh.open_end_node:
            continue
        for j, nj in enumerate(nodes_n):
            if nj >= mesh.open_end_node:
                continue
            Z[ni, nj] += block[i, j]


def solve_metrics(Z, V):
    I = np.linalg.solve(Z, V)
    residual = float(np.linalg.norm(Z @ I - V) / max(np.linalg.norm(V), EPS))
    zin = complex(V[0] / I[0])
    return I, zin, float(np.linalg.cond(Z)), residual


def relative(a, b):
    return float(abs(a - b) / max(abs(a), EPS))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not SOLVER_PATH.exists() or not GEOMETRY_PATH.exists():
        raise FileNotFoundError("Run from the expected repository checkout.")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = OUT_ROOT / f"audit_{stamp}"
    suffix = 0
    while out.exists():
        suffix += 1
        out = OUT_ROOT / f"audit_{stamp}_{suffix:02d}"
    out.mkdir(parents=False, exist_ok=False)

    hashes_before = {
        "physics/thin_wire_mpiemom.py": sha256(SOLVER_PATH),
        "geometry/bend_monopole.py": sha256(GEOMETRY_PATH),
    }
    pair_rows, entry_rows, full_rows = [], [], []
    metadata = {
        "experiment": "near_radius_interaction_isolation_and_reciprocity_audit",
        "timestamp": out.name,
        "frequency_hz": FREQ,
        "geometry_mm": {"vertical": VERTICAL_MM, "horizontal": HORIZONTAL_MM,
                        "bend_angle_deg": BEND_DEG},
        "wire_radius_mm": RADIUS_MM,
        "meshes_mm": list(MESHES_MM),
        "quadrature_orders": list(ORDERS),
        "pec_image": PEC_IMAGE,
        "image_scalar_sign": IMAGE_SCALAR_SIGN,
        "excitation": "production point-node delta-gap, 1 V",
        "pair_selection": "unordered nonadjacent pairs whose robust finite-segment distance is less than one wire radius",
        "class_rule": "same_arm if abs(tangent dot product)>0.9, otherwise across_bend",
        "reverse_blocks": "independently integrated; not inferred by transpose",
        "candidate": "replace direct centerline R by sqrt(R^2+a^2) for selected pairs only",
        "limitations": [
            "Candidate kernel is diagnostic only and is not asserted to be physically correct.",
            "PEC image and all unselected interactions remain production-assembled and unchanged.",
            "Equivalent-radius wire is not a finite-width strip model.",
            "No independent full-wave or measured reference is included.",
            "Residual measures linear-system solution accuracy, not EFIE physical accuracy."
        ],
        "source_sha256_before": hashes_before,
        "python_version": sys.version,
        "platform": platform.platform(),
    }

    for h in MESHES_MM:
        mesh = build_mesh(
            vertical_length_mm=VERTICAL_MM,
            horizontal_length_mm=HORIZONTAL_MM,
            bend_angle_deg=BEND_DEG,
            segment_length_mm=h,
            wire_radius_mm=RADIUS_MM,
        )
        Zbase = assemble_galerkin_matrix(
            mesh, frequency_hz=FREQ, quadrature_order=32,
            include_pec_image=PEC_IMAGE,
            image_scalar_sign=IMAGE_SCALAR_SIGN,
        )
        V = delta_gap_excitation(mesh, voltage_V=VOLTAGE)
        if V.shape != (Zbase.shape[0],):
            raise RuntimeError(f"Unexpected RHS shape {V.shape}; matrix={Zbase.shape}")
        Ibase, Zbase_in, cbase, rbase = solve_metrics(Zbase, V)

        inventory = []
        for em in mesh.elements:
            for en in mesh.elements:
                if en.index <= em.index:
                    continue
                if {em.start_node, em.end_node} & {en.start_node, en.end_node}:
                    continue
                p1, q1 = xyz(mesh.nodes[em.start_node]), xyz(mesh.nodes[em.end_node])
                p2, q2 = xyz(mesh.nodes[en.start_node]), xyz(mesh.nodes[en.end_node])
                d = segment_distance(p1, q1, p2, q2)
                if d < NEAR_RADIUS_FACTOR * mesh.radius_m:
                    td = float(np.dot([em.tx, em.ty, em.tz],
                                      [en.tx, en.ty, en.tz]))
                    cls = "same_arm" if abs(td) > 0.9 else "across_bend"
                    inventory.append((em, en, d, cls))

        # Each class gets its own matrix delta at every quadrature order.
        for q in ORDERS:
            deltas = {
                "same_arm": np.zeros_like(Zbase),
                "across_bend": np.zeros_like(Zbase),
            }
            for em, en, d, cls in inventory:
                center_mn = pair_block(mesh, em, en, q, False)
                radius_mn = pair_block(mesh, em, en, q, True)
                center_nm = pair_block(mesh, en, em, q, False)
                radius_nm = pair_block(mesh, en, em, q, True)
                delta_mn = radius_mn - center_mn
                delta_nm = radius_nm - center_nm

                reciprocity_center = float(
                    np.linalg.norm(center_nm - center_mn.T) /
                    max(np.linalg.norm(center_mn), EPS)
                )
                reciprocity_radius = float(
                    np.linalg.norm(radius_nm - radius_mn.T) /
                    max(np.linalg.norm(radius_mn), EPS)
                )
                add_block(deltas[cls], mesh, em, en, delta_mn)
                add_block(deltas[cls], mesh, en, em, delta_nm)

                pair_rows.append({
                    "mesh_mm": h, "quadrature_order": q,
                    "element_m": em.index, "element_n": en.index,
                    "classification": cls, "minimum_distance_mm": d * 1000.0,
                    "centerline_forward_reverse_reciprocity_rel": reciprocity_center,
                    "radius_forward_reverse_reciprocity_rel": reciprocity_radius,
                    "centerline_block_rel_difference": float(
                        np.linalg.norm(center_nm - center_mn.T) /
                        max(np.linalg.norm(center_mn), EPS)),
                    "radius_block_rel_difference": float(
                        np.linalg.norm(radius_nm - radius_mn.T) /
                        max(np.linalg.norm(radius_mn), EPS)),
                })

                for i in range(2):
                    for j in range(2):
                        entry_rows.append({
                            "mesh_mm": h, "element_m": em.index,
                            "element_n": en.index, "classification": cls,
                            "quadrature_order": q, "row": i, "column": j,
                            "centerline_forward_real": center_mn[i, j].real,
                            "centerline_forward_imag": center_mn[i, j].imag,
                            "radius_forward_real": radius_mn[i, j].real,
                            "radius_forward_imag": radius_mn[i, j].imag,
                            "centerline_reverse_transpose_real": center_nm[j, i].real,
                            "centerline_reverse_transpose_imag": center_nm[j, i].imag,
                            "radius_reverse_transpose_real": radius_nm[j, i].real,
                            "radius_reverse_transpose_imag": radius_nm[j, i].imag,
                        })

            for cls in ("same_arm", "across_bend"):
                for label, delta in ((cls, deltas[cls]),):
                    I, zin, cond, residual = solve_metrics(Zbase + delta, V)
                    full_rows.append({
                        "mesh_mm": h, "quadrature_order": q,
                        "scenario": label,
                        "selected_pairs": sum(1 for x in inventory if x[3] == cls),
                        "baseline_zin_real_ohm": Zbase_in.real,
                        "baseline_zin_imag_ohm": Zbase_in.imag,
                        "scenario_zin_real_ohm": zin.real,
                        "scenario_zin_imag_ohm": zin.imag,
                        "relative_complex_zin_change": relative(Zbase_in, zin),
                        "relative_current_vector_change": float(
                            np.linalg.norm(I - Ibase) / max(np.linalg.norm(Ibase), EPS)),
                        "baseline_condition_number": cbase,
                        "scenario_condition_number": cond,
                        "baseline_residual": rbase,
                        "scenario_residual": residual,
                        "delta_over_baseline_matrix_frobenius": float(
                            np.linalg.norm(delta, "fro") / max(np.linalg.norm(Zbase, "fro"), EPS)),
                    })

            combined = deltas["same_arm"] + deltas["across_bend"]
            I, zin, cond, residual = solve_metrics(Zbase + combined, V)
            full_rows.append({
                "mesh_mm": h, "quadrature_order": q, "scenario": "combined",
                "selected_pairs": len(inventory),
                "baseline_zin_real_ohm": Zbase_in.real,
                "baseline_zin_imag_ohm": Zbase_in.imag,
                "scenario_zin_real_ohm": zin.real,
                "scenario_zin_imag_ohm": zin.imag,
                "relative_complex_zin_change": relative(Zbase_in, zin),
                "relative_current_vector_change": float(
                    np.linalg.norm(I - Ibase) / max(np.linalg.norm(Ibase), EPS)),
                "baseline_condition_number": cbase,
                "scenario_condition_number": cond,
                "baseline_residual": rbase,
                "scenario_residual": residual,
                "delta_over_baseline_matrix_frobenius": float(
                    np.linalg.norm(combined, "fro") / max(np.linalg.norm(Zbase, "fro"), EPS)),
            })

        counts = {
            "same_arm": sum(1 for x in inventory if x[3] == "same_arm"),
            "across_bend": sum(1 for x in inventory if x[3] == "across_bend"),
        }
        print(f"MESH {h:.6f} mm | elements={mesh.n_elements} | "
              f"pairs={len(inventory)} | same-arm={counts['same_arm']} | "
              f"across-bend={counts['across_bend']} | "
              f"baseline Zin={Zbase_in.real:.8f}{Zbase_in.imag:+.8f}j")

    hashes_after = {
        "physics/thin_wire_mpiemom.py": sha256(SOLVER_PATH),
        "geometry/bend_monopole.py": sha256(GEOMETRY_PATH),
    }
    metadata["source_sha256_after"] = hashes_after
    metadata["solver_and_geometry_unchanged"] = hashes_before == hashes_after
    metadata["pair_records"] = len(pair_rows)
    metadata["entry_records"] = len(entry_rows)
    metadata["full_system_records"] = len(full_rows)
    metadata["all_full_system_results_finite"] = all(
        math.isfinite(float(v)) for row in full_rows for v in row.values()
        if isinstance(v, (int, float))
    )

    (out / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
    )
    write_csv(out / "ordered_pair_reciprocity.csv", pair_rows)
    write_csv(out / "ordered_pair_entry_values.csv", entry_rows)
    write_csv(out / "full_system_class_isolation.csv", full_rows)

    print("\nAUDIT COMPLETE")
    print(f"Solver and geometry unchanged: {metadata['solver_and_geometry_unchanged']}")
    print(f"Saved: {out}")
    print("Files: ordered_pair_reciprocity.csv, ordered_pair_entry_values.csv,")
    print("       full_system_class_isolation.csv, experiment_metadata.json")


if __name__ == "__main__":
    main()
