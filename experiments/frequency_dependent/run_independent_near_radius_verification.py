"""
Independent near-radius EFIE interaction verification.
Diagnostic only: does not modify production solver source.

Run from repository root:
python experiments/frequency_dependent/run_independent_near_radius_verification.py

Outputs are written to a new timestamped directory under:
experiments/frequency_dependent/independent_near_radius_verifications/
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

OUT_ROOT = ROOT / "experiments" / "frequency_dependent" / "independent_near_radius_verifications"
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
    """Minimum distance between two finite 3-D line segments."""
    u = q1 - p1
    v = q2 - p2
    w = p1 - p2
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    den = a * c - b * b
    small = 1e-30
    if den < small:
        s = 0.0
        t = np.clip(e / max(c, small), 0.0, 1.0)
    else:
        s = np.clip((b * e - c * d) / den, 0.0, 1.0)
        t = np.clip((a * e - b * d) / den, 0.0, 1.0)
    # Re-optimise each parameter against the clipped counterpart.
    s = np.clip((b * t - d) / max(a, small), 0.0, 1.0)
    t = np.clip((b * s + e) / max(c, small), 0.0, 1.0)
    return float(np.linalg.norm((p1 + s * u) - (p2 + t * v)))


def pair_block(mesh, em, en, q: int, radius_kernel: bool):
    """
    Independent tensor-Gauss 2x2 Galerkin block for one ordered
    nonadjacent element pair. Uses no production quadrature helpers.
    """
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

    bm = (1.0 - u, u)
    bn = (1.0 - u, u)
    dm = (-1.0 / em.length_m, 1.0 / em.length_m)
    dn = (-1.0 / en.length_m, 1.0 / en.length_m)
    tangent_dot = float(np.dot(
        np.array([em.tx, em.ty, em.tz]),
        np.array([en.tx, en.ty, en.tz]),
    ))
    A = np.empty((2, 2), dtype=complex)
    Phi = np.empty((2, 2), dtype=complex)
    int_G = np.sum(W)
    for i in range(2):
        for j in range(2):
            A[i, j] = tangent_dot * np.sum(
                W * bm[i][:, None] * bn[j][None, :]
            )
            Phi[i, j] = int_G * dm[i] * dn[j]
    return 1j * k * ETA0 * A - 1j * ETA0 / k * Phi


def add_block(Z, mesh, em, en, block):
    """Scatter one ordered element-pair block into the global nodal matrix."""
    nodes_m = (em.start_node, em.end_node)
    nodes_n = (en.start_node, en.end_node)
    for i, ni in enumerate(nodes_m):
        if ni >= mesh.open_end_node:
            continue
        for j, nj in enumerate(nodes_n):
            if nj >= mesh.open_end_node:
                continue
            Z[ni, nj] += block[i, j]


def solve_metrics(Z, V, feed_col=0):
    I = np.linalg.solve(Z, V)
    residual = float(np.linalg.norm(Z @ I - V) /
                     max(np.linalg.norm(V), EPS))
    zin = complex(V[feed_col] / I[feed_col])
    return I, zin, float(np.linalg.cond(Z)), residual


def rel(a, b):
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
        raise FileNotFoundError("Run this script from the expected repository checkout.")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = OUT_ROOT / f"verification_{stamp}"
    suffix = 0
    while out.exists():
        suffix += 1
        out = OUT_ROOT / f"verification_{stamp}_{suffix:02d}"
    out.mkdir(parents=False, exist_ok=False)

    hashes_before = {
        "physics/thin_wire_mpiemom.py": sha256(SOLVER_PATH),
        "geometry/bend_monopole.py": sha256(GEOMETRY_PATH),
    }
    pair_rows, convergence_rows, full_rows = [], [], []
    metadata = {
        "experiment": "independent_near_radius_kernel_verification",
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
        "pair_selection": "all unordered nonadjacent direct pairs with finite-segment centerline distance < 1.0 radius",
        "independent_method": "locally implemented product Gauss-Legendre tensor integration; no production quadrature helpers",
        "kernel_models": {
            "centerline": "G(R)=exp(-j k R)/(4 pi R)",
            "radius_candidate": "R_eff=sqrt(R_centerline^2+a^2)",
        },
        "limitations": [
            "The radius_candidate is a diagnostic alternative, not a validated physical correction.",
            "Independent quadrature verifies numerical integration of each stated kernel, not the physical validity of either kernel.",
            "Only selected direct nonadjacent pairs are changed in copied full matrices; PEC image and all other blocks remain unchanged.",
            "Equivalent-radius wire model is not a finite-width strip solver.",
            "No independent full-wave or measured reference is included.",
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
        # Production full operator and source vector; the operator is never edited.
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
                # Topological adjacency shares a node and is excluded.
                if {em.start_node, em.end_node} & {en.start_node, en.end_node}:
                    continue
                p1, q1 = xyz(mesh.nodes[em.start_node]), xyz(mesh.nodes[em.end_node])
                p2, q2 = xyz(mesh.nodes[en.start_node]), xyz(mesh.nodes[en.end_node])
                d = segment_distance(p1, q1, p2, q2)
                if d < NEAR_RADIUS_FACTOR * mesh.radius_m:
                    td = float(np.dot(
                        [em.tx, em.ty, em.tz], [en.tx, en.ty, en.tz]
                    ))
                    cls = "same_arm" if abs(td) > 0.9 else "across_bend"
                    inventory.append((em, en, d, cls))

        # Pair blocks at every independent order, both kernel assumptions.
        deltas = {q: np.zeros_like(Zbase) for q in ORDERS}
        for em, en, d, cls in inventory:
            prev_center = prev_radius = None
            for q in ORDERS:
                center = pair_block(mesh, em, en, q, radius_kernel=False)
                radius = pair_block(mesh, em, en, q, radius_kernel=True)
                # Reverse ordered pair is transpose for this reciprocal direct kernel.
                delta = radius - center
                add_block(deltas[q], mesh, em, en, delta)
                add_block(deltas[q], mesh, en, em, delta.T)

                center_change = None if prev_center is None else rel(
                    np.linalg.norm(center), np.linalg.norm(prev_center)
                )
                radius_change = None if prev_radius is None else rel(
                    np.linalg.norm(radius), np.linalg.norm(prev_radius)
                )
                convergence_rows.append({
                    "mesh_mm": h, "element_m": em.index, "element_n": en.index,
                    "classification": cls, "minimum_distance_mm": d * 1000.0,
                    "quadrature_order": q,
                    "centerline_block_frobenius": float(np.linalg.norm(center)),
                    "radius_block_frobenius": float(np.linalg.norm(radius)),
                    "centerline_change_vs_previous_order": center_change,
                    "radius_change_vs_previous_order": radius_change,
                })
                if q == ORDERS[-1]:
                    pair_rows.append({
                        "mesh_mm": h, "element_m": em.index, "element_n": en.index,
                        "classification": cls, "minimum_distance_mm": d * 1000.0,
                        "centerline_q256_block_norm": float(np.linalg.norm(center)),
                        "radius_q256_block_norm": float(np.linalg.norm(radius)),
                        "q256_block_difference_norm": float(np.linalg.norm(delta)),
                        "q256_relative_block_difference": float(
                            np.linalg.norm(delta) / max(np.linalg.norm(center), EPS)
                        ),
                    })
                prev_center, prev_radius = center, radius

        for q in ORDERS:
            Zdiag = Zbase + deltas[q]
            Idiag, Zdiag_in, cdiag, rdiag = solve_metrics(Zdiag, V)
            full_rows.append({
                "mesh_mm": h, "elements": mesh.n_elements,
                "near_radius_pairs": len(inventory),
                "quadrature_order": q,
                "baseline_zin_real_ohm": Zbase_in.real,
                "baseline_zin_imag_ohm": Zbase_in.imag,
                "candidate_zin_real_ohm": Zdiag_in.real,
                "candidate_zin_imag_ohm": Zdiag_in.imag,
                "relative_complex_zin_change": rel(Zbase_in, Zdiag_in),
                "relative_current_vector_change": float(
                    np.linalg.norm(Idiag - Ibase) / max(np.linalg.norm(Ibase), EPS)
                ),
                "baseline_condition_number": cbase,
                "candidate_condition_number": cdiag,
                "baseline_residual": rbase,
                "candidate_residual": rdiag,
                "aggregate_delta_over_baseline_matrix_norm": float(
                    np.linalg.norm(deltas[q], "fro") /
                    max(np.linalg.norm(Zbase, "fro"), EPS)
                ),
            })

        print(
            f"MESH {h:.6f} mm | elements={mesh.n_elements} | "
            f"near-radius pairs={len(inventory)} | baseline Zin="
            f"{Zbase_in.real:.9f}{Zbase_in.imag:+.9f}j"
        )

    hashes_after = {
        "physics/thin_wire_mpiemom.py": sha256(SOLVER_PATH),
        "geometry/bend_monopole.py": sha256(GEOMETRY_PATH),
    }
    metadata["source_sha256_after"] = hashes_after
    metadata["solver_unchanged"] = hashes_before == hashes_after
    metadata["pair_count_total"] = len(pair_rows)
    metadata["all_results_finite"] = all(
        all(math.isfinite(float(v)) for k, v in row.items()
            if isinstance(v, (int, float)) and v is not None)
        for row in full_rows
    )
    (out / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
    )
    write_csv(out / "near_radius_pair_reference.csv", pair_rows)
    write_csv(out / "pair_quadrature_convergence.csv", convergence_rows)
    write_csv(out / "full_system_sensitivity.csv", full_rows)

    print("\nINDEPENDENT VERIFICATION COMPLETE")
    print(f"Solver unchanged: {metadata['solver_unchanged']}")
    print(f"Pair records: {len(pair_rows)}")
    print(f"Saved: {out}")
    print("Files: near_radius_pair_reference.csv, pair_quadrature_convergence.csv,")
    print("       full_system_sensitivity.csv, experiment_metadata.json")


if __name__ == "__main__":
    main()
