r"""
Independent PEC image-self endpoint integration audit.

Run from the repository root:
    python .\audit_reports\stage3_validation\stage3_6\pec_image_self_endpoint_audit.py

This script is read-only with respect to the production solver. It:
- verifies the protected solver SHA-256;
- builds V60/H15 and V60/H30 meshes at 0.625 and 1.25 mm;
- independently parameterizes the first vertical element and its PEC image;
- computes the image-self 2x2 local block using:
    (a) ordinary tensor-product Gauss-Legendre quadrature on [0,L]^2;
    (b) a split-triangle endpoint transformation that cancels the 1/(s+s')
       singular factor against the Jacobian;
- compares vector-potential, scalar-potential, and combined complex blocks;
- writes CSV/JSON results in a timestamped output directory.

Scope: this audits the mathematical image-self integral for a straight first
vertical element on y=0. It does NOT validate the full PEC image operator,
the production assembly mapping, the physical thin-wire model, or the feed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

EXPECTED_SOLVER_SHA256 = (
    "cb6818e5680b7ec06ec92d0d853c9032f8a75e96408dc7883ca61c4b79cc2701"
)
FREQUENCY_HZ = 1.249e9
GEOMETRIES_MM = ((60.0, 15.0), (60.0, 30.0))
MESHES_MM = (0.625, 1.25)
RECT_ORDERS = (16, 32, 64, 128, 256, 512)
TRI_ORDERS = (4, 6, 8, 12, 16, 24, 32, 48, 64)
IMAGE_SCALAR_SIGN = -1.0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def gauss01(order: int):
    x, w = np.polynomial.legendre.leggauss(order)
    return 0.5 * (x + 1.0), 0.5 * w


def green(r: np.ndarray, k: float) -> np.ndarray:
    return np.exp(-1j * k * r) / (4.0 * math.pi * r)


def block_from_pairs(
    s: np.ndarray,
    sp: np.ndarray,
    weights: np.ndarray,
    length: float,
    k: float,
    eta: float,
):
    """
    s, sp, weights are broadcast-compatible 2D arrays.
    Local hat basis order is [left/feed node, right node].
    Vertical image-self distance is exactly s + sp.
    """
    r = s + sp
    G = green(r, k)
    phi_obs = (1.0 - s / length, s / length)
    phi_src = (1.0 - sp / length, sp / length)
    dphi = (-1.0 / length, 1.0 / length)

    A = np.zeros((2, 2), dtype=complex)
    P = np.zeros((2, 2), dtype=complex)
    for i in range(2):
        for j in range(2):
            A[i, j] = np.sum(
                weights * phi_obs[i] * phi_src[j] * G
            )
            P[i, j] = np.sum(
                weights * dphi[i] * dphi[j] * G
            )

    # Vertical tangent is +y; reflected source tangent remains +y.
    tangent_dot_image = 1.0
    A *= tangent_dot_image
    Z_A = 1j * k * eta * A
    Z_P = -1j * eta / k * IMAGE_SCALAR_SIGN * P
    return A, P, Z_A, Z_P, Z_A + Z_P


def rectangular_rule(length: float, order: int, k: float, eta: float):
    u, wu = gauss01(order)
    s1 = length * u[:, None]
    s2 = length * u[None, :]
    w = (length * wu[:, None]) * (length * wu[None, :])
    return block_from_pairs(s1, s2, w, length, k, eta)


def endpoint_split_triangle_rule(
    length: float, order: int, k: float, eta: float
):
    """
    Split square into s>=sp and sp>=s.

    Triangle 1: s=L*u, sp=L*u*v, Jacobian=L^2*u.
    Triangle 2: sp=L*u, s=L*u*v, same Jacobian.

    Since r=s+sp=L*u*(1+v), the Jacobian cancels the 1/u
    singular factor in G. The transformed integrand is regular at u=0.
    """
    u, wu = gauss01(order)
    v, wv = gauss01(order)
    U = u[:, None]
    V = v[None, :]
    W = (length * length) * (U * wu[:, None]) * wv[None, :]

    s_a = length * U * np.ones_like(V)
    sp_a = length * U * V
    s_b = length * U * V
    sp_b = length * U * np.ones_like(V)

    # Evaluate each triangle independently, then sum the integral blocks.
    a = block_from_pairs(s_a, sp_a, W, length, k, eta)
    b = block_from_pairs(s_b, sp_b, W, length, k, eta)
    return tuple(a[i] + b[i] for i in range(5))


def rel_matrix(a: np.ndarray, b: np.ndarray) -> float:
    denom = max(float(np.linalg.norm(b)), np.finfo(float).tiny)
    return float(np.linalg.norm(a - b) / denom)


def matrix_record(matrix: np.ndarray, prefix: str):
    out = {}
    for i in range(2):
        for j in range(2):
            out[f"{prefix}_{i}{j}_real"] = float(matrix[i, j].real)
            out[f"{prefix}_{i}{j}_imag"] = float(matrix[i, j].imag)
    out[f"{prefix}_fro"] = float(np.linalg.norm(matrix))
    return out


def main():
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from physics import thin_wire_mpiemom as mom

    solver_path = Path(mom.__file__).resolve()
    before = sha256(solver_path)
    if before != EXPECTED_SOLVER_SHA256:
        raise RuntimeError(
            "Protected solver hash mismatch. Stop without running audit.\n"
            f"Expected: {EXPECTED_SOLVER_SHA256}\nActual:   {before}"
        )

    k = 2.0 * math.pi * FREQUENCY_HZ / mom.C0
    eta = mom.ETA0
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = (
        root / "experiments" / "frequency_dependent"
        / f"pec_image_self_endpoint_audit_{stamp}"
    )
    outdir.mkdir(parents=True, exist_ok=False)

    rows = []
    summary = {
        "frequency_hz": FREQUENCY_HZ,
        "image_scalar_sign": IMAGE_SCALAR_SIGN,
        "rectangular_orders": list(RECT_ORDERS),
        "endpoint_split_triangle_orders": list(TRI_ORDERS),
        "geometries_mm": [list(x) for x in GEOMETRIES_MM],
        "meshes_mm": list(MESHES_MM),
        "method": (
            "Independent first-element straight-wire parameterization; "
            "tensor Gauss-Legendre versus split-triangle endpoint transform"
        ),
        "scope_limit": (
            "Local first-vertical-element PEC image-self integral only; "
            "not full EFIE/PEC operator or physical validation"
        ),
        "cases": [],
    }

    for vertical_mm, horizontal_mm in GEOMETRIES_MM:
        for mesh_mm in MESHES_MM:
            mesh = mom.build_mesh(
                vertical_length_mm=vertical_mm,
                horizontal_length_mm=horizontal_mm,
                bend_angle_deg=90.0,
                segment_length_mm=mesh_mm,
                wire_radius_mm=1.0,
            )
            e = mesh.elements[0]
            p0 = mesh.nodes[e.start_node]
            p1 = mesh.nodes[e.end_node]
            length = float(e.length_m)

            # Guard assumptions used by the independent analytic geometry.
            if not (
                abs(float(p0.x_m)) < 1e-14
                and abs(float(p0.y_m)) < 1e-14
                and abs(float(p0.z_m)) < 1e-14
                and abs(float(p1.x_m)) < 1e-14
                and float(p1.y_m) > 0.0
                and abs(float(p1.z_m)) < 1e-14
                and abs(float(e.tx)) < 1e-12
                and abs(float(e.ty) - 1.0) < 1e-12
                and abs(float(e.tz)) < 1e-12
            ):
                raise RuntimeError(
                    "First element is not the expected feed-to-+y segment; "
                    "independent analytic parameterization is not applicable."
                )

            case_id = (
                f"V{vertical_mm:g}_H{horizontal_mm:g}_M{mesh_mm:g}"
            )
            print(
                f"\n{case_id}: first-element length={length * 1e3:.9f} mm"
            )

            rect_values = {}
            tri_values = {}
            for order in RECT_ORDERS:
                val = rectangular_rule(length, order, k, eta)
                rect_values[order] = val
                row = {
                    "case": case_id,
                    "vertical_mm": vertical_mm,
                    "horizontal_mm": horizontal_mm,
                    "mesh_mm": mesh_mm,
                    "method": "rectangular_tensor_GL",
                    "order": order,
                    "element_length_m": length,
                }
                for name, idx in (
                    ("A", 0), ("Phi", 1), ("Z_A", 2),
                    ("Z_Phi", 3), ("Z_total", 4)
                ):
                    row.update(matrix_record(val[idx], name))
                rows.append(row)
                print(
                    f"  RECT Q{order:3d}: ||Z||={np.linalg.norm(val[4]):.9e}"
                )

            for order in TRI_ORDERS:
                val = endpoint_split_triangle_rule(length, order, k, eta)
                tri_values[order] = val
                row = {
                    "case": case_id,
                    "vertical_mm": vertical_mm,
                    "horizontal_mm": horizontal_mm,
                    "mesh_mm": mesh_mm,
                    "method": "endpoint_split_triangle_GL",
                    "order": order,
                    "element_length_m": length,
                }
                for name, idx in (
                    ("A", 0), ("Phi", 1), ("Z_A", 2),
                    ("Z_Phi", 3), ("Z_total", 4)
                ):
                    row.update(matrix_record(val[idx], name))
                rows.append(row)
                print(
                    f"  TRI  Q{order:3d}: ||Z||={np.linalg.norm(val[4]):.9e}"
                )

            # Use the highest endpoint-transformed order as provisional
            # numerical reference, then report independent cross-method gaps.
            ref = tri_values[max(TRI_ORDERS)]
            case_summary = {
                "case": case_id,
                "element_length_m": length,
                "rectangular_vs_endpoint_reference": {},
                "endpoint_order_convergence": {},
            }
            for order in RECT_ORDERS:
                case_summary["rectangular_vs_endpoint_reference"][str(order)] = {
                    "A_rel": rel_matrix(rect_values[order][0], ref[0]),
                    "Phi_rel": rel_matrix(rect_values[order][1], ref[1]),
                    "Z_A_rel": rel_matrix(rect_values[order][2], ref[2]),
                    "Z_Phi_rel": rel_matrix(rect_values[order][3], ref[3]),
                    "Z_total_rel": rel_matrix(rect_values[order][4], ref[4]),
                }
            for order in TRI_ORDERS[:-1]:
                case_summary["endpoint_order_convergence"][str(order)] = {
                    "next_order": TRI_ORDERS[TRI_ORDERS.index(order) + 1],
                    "A_rel": rel_matrix(
                        tri_values[order][0], tri_values[TRI_ORDERS[TRI_ORDERS.index(order) + 1]][0]
                    ),
                    "Phi_rel": rel_matrix(
                        tri_values[order][1], tri_values[TRI_ORDERS[TRI_ORDERS.index(order) + 1]][1]
                    ),
                    "Z_total_rel": rel_matrix(
                        tri_values[order][4], tri_values[TRI_ORDERS[TRI_ORDERS.index(order) + 1]][4]
                    ),
                }
            summary["cases"].append(case_summary)

    after = sha256(solver_path)
    integrity = {
        "solver_path": str(solver_path),
        "solver_sha256_expected": EXPECTED_SOLVER_SHA256,
        "solver_sha256_before": before,
        "solver_sha256_after": after,
        "solver_unchanged": before == after == EXPECTED_SOLVER_SHA256,
        "production_solver_modified": False,
        "outputs": [
            "pair_integrals.csv",
            "summary.json",
            "integrity.json",
        ],
    }

    with (outdir / "pair_integrals.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    (outdir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (outdir / "integrity.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )

    print("\nCOMPLETE:", outdir)
    print("Solver unchanged:", integrity["solver_unchanged"])
    if not integrity["solver_unchanged"]:
        raise RuntimeError("Protected solver changed during audit.")


if __name__ == "__main__":
    main()
