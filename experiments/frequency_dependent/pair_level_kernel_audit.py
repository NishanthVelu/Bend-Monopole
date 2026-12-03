from __future__ import annotations

"""
Read-only pair-level EFIE kernel audit.

Purpose:
  * Decompose each ordered element-pair contribution into vector-potential
    and scalar-potential terms.
  * Separate direct and PEC-image contributions.
  * Classify direct pairs as self / adjacent / near-nonadjacent / far-nonadjacent.
  * Export pair-level CSV and category summaries.
  * Reconstruct the production matrix and verify the decomposition.

No solver source is edited. No regularization or kernel modification is applied.
The near/far boundary (2a) is descriptive only; it does not alter integration.
"""

from pathlib import Path
import sys
import csv
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from physics.thin_wire_mpiemom import (
    ETA0,
    _adjacent_pair_quadrature,
    _is_adjacent,
    assemble_galerkin_matrix,
    build_mesh,
    element_quadrature,
    green_regularized,
    wavenumber,
)

CASES = [(60.0, 15.0), (60.0, 30.0)]
MESHES_MM = [2.5, 1.25, 0.625]
QUADRATURE_ORDER = 16
WIRE_RADIUS_MM = 1.0
NEAR_CUTOFF_MULTIPLIER = 2.0
PEC_SETTINGS = [False, True]
IMAGE_SCALAR_SIGN = -1.0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def xyz(node):
    return np.array([node.x_m, node.y_m, node.z_m], dtype=float)


def segment_distance(p1, q1, p2, q2):
    """Shortest distance between two finite 3-D line segments."""
    u, v, w = q1 - p1, q2 - p2, p1 - p2
    a, b, c = float(u @ u), float(u @ v), float(v @ v)
    d, e = float(u @ w), float(v @ w)
    D = a * c - b * b
    eps = 1e-30
    if D < eps:
        sN, sD, tN, tD = 0.0, 1.0, e, c
    else:
        sN, sD = b * e - c * d, D
        tN, tD = a * e - b * d, D
        if sN < 0:
            sN, tN, tD = 0.0, e, c
        elif sN > sD:
            sN, tN, tD = sD, e + b, c
    if tN < 0:
        tN = 0.0
        if -d < 0:
            sN = 0.0
        elif -d > a:
            sN = sD
        else:
            sN, sD = -d, a
    elif tN > tD:
        tN = tD
        if -d + b < 0:
            sN = 0.0
        elif -d + b > a:
            sN = sD
        else:
            sN, sD = -d + b, a
    sc = 0.0 if abs(sN) < eps else sN / sD
    tc = 0.0 if abs(tN) < eps else tN / tD
    return float(np.linalg.norm(w + sc * u - tc * v))


def pair_category(mesh, em, en, near_cutoff_m):
    if em.index == en.index:
        return "self", 0.0
    if _is_adjacent(em, en):
        return "adjacent", 0.0
    p1, q1 = xyz(mesh.nodes[em.start_node]), xyz(mesh.nodes[em.end_node])
    p2, q2 = xyz(mesh.nodes[en.start_node]), xyz(mesh.nodes[en.end_node])
    d = segment_distance(p1, q1, p2, q2)
    return ("near_nonadjacent" if d <= near_cutoff_m else "far_nonadjacent"), d


def add_local_block(target, node_to_col, obs_nodes, src_nodes, block):
    for i, ni in enumerate(obs_nodes):
        if ni not in node_to_col:
            continue
        for j, nj in enumerate(src_nodes):
            if nj not in node_to_col:
                continue
            target[node_to_col[ni], node_to_col[nj]] += block[i, j]


def pair_component_blocks(mesh, em, en, q, frequency_hz, image_on):
    """Return exact 2x2 local blocks split by potential and direct/image."""
    self_pair = em.index == en.index
    adjacent = _is_adjacent(em, en)

    if adjacent:
        (xo, wo, bo0, bo1, xs, ws, bs0, bs1) = _adjacent_pair_quadrature(
            mesh, em, en, base_order=q
        )
        so = ss = None
    else:
        xo, wo, bo0, bo1, so = element_quadrature(mesh, em.index, q)
        xs, ws, bs0, bs1, ss = element_quadrature(mesh, en.index, q)

    delta = xo[:, None, :] - xs[None, :, :]
    R = np.linalg.norm(delta, axis=2)
    if self_pair:
        R_kernel = np.sqrt(
            (so[:, None] - ss[None, :]) ** 2 + mesh.radius_m ** 2
        )
    elif adjacent:
        R_kernel = np.sqrt(R ** 2 + mesh.radius_m ** 2)
    else:
        R_kernel = R

    G = green_regularized(
        R_kernel, frequency_hz=frequency_hz, radius_m=mesh.radius_m
    )
    W = wo[:, None] * ws[None, :]
    obs_basis = np.column_stack((bo0, bo1))
    src_basis = np.column_stack((bs0, bs1))
    d_obs = np.array([-1.0 / em.length_m, +1.0 / em.length_m])
    d_src = np.array([-1.0 / en.length_m, +1.0 / en.length_m])
    tm = np.array([em.tx, em.ty, em.tz])
    tn = np.array([en.tx, en.ty, en.tz])
    k = wavenumber(frequency_hz)
    eta = ETA0

    A = np.zeros((2, 2), dtype=complex)
    Phi = np.zeros((2, 2), dtype=complex)
    tangent_dot = float(tm @ tn)

    for i in range(2):
        for j in range(2):
            A_int = np.sum(
                W * obs_basis[:, i, None] * src_basis[None, :, j]
                * tangent_dot * G
            )
            phi_int = np.sum(W * d_obs[i] * d_src[j] * G)
            A[i, j] = 1j * k * eta * A_int
            Phi[i, j] = -1j * eta / k * phi_int

    result = {
        "direct_vector": A,
        "direct_scalar": Phi,
        "image_vector": np.zeros((2, 2), dtype=complex),
        "image_scalar": np.zeros((2, 2), dtype=complex),
        "min_direct_kernel_distance_m": float(np.min(R_kernel)),
        "max_direct_kernel_distance_m": float(np.max(R_kernel)),
        "min_centerline_quadrature_distance_m": float(np.min(R)),
    }

    if image_on:
        xs_img = xs.copy()
        xs_img[:, 1] *= -1.0
        R_img = np.linalg.norm(xo[:, None, :] - xs_img[None, :, :], axis=2)
        G_img = green_regularized(
            R_img, frequency_hz=frequency_hz, radius_m=mesh.radius_m
        )
        W_img = W
        image_tangent_dot = float(
            -tm[0] * tn[0] + tm[1] * tn[1] - tm[2] * tn[2]
        )
        for i in range(2):
            for j in range(2):
                A_img_int = np.sum(
                    W_img * obs_basis[:, i, None] * src_basis[None, :, j]
                    * image_tangent_dot * G_img
                )
                phi_img_int = np.sum(W_img * d_obs[i] * d_src[j] * G_img)
                result["image_vector"][i, j] = 1j * k * eta * A_img_int
                result["image_scalar"][i, j] = (
                    -1j * eta / k * IMAGE_SCALAR_SIGN * phi_img_int
                )
        result["min_image_kernel_distance_m"] = float(np.min(R_img))
    else:
        result["min_image_kernel_distance_m"] = None

    return result


def run_case(v_mm, h_mm, mesh_mm, pec):
    frequency_hz = 299_792_458.0 / (4.0 * v_mm * 1e-3)
    mesh = build_mesh(
        vertical_length_mm=v_mm,
        horizontal_length_mm=h_mm,
        bend_angle_deg=90.0,
        segment_length_mm=mesh_mm,
        wire_radius_mm=WIRE_RADIUS_MM,
    )
    n = mesh.open_end_node
    node_to_col = {node: node for node in range(n)}
    names = [
        "direct_vector", "direct_scalar", "image_vector", "image_scalar"
    ]
    matrices = {name: np.zeros((n, n), dtype=complex) for name in names}
    category_matrices = {
        category: {name: np.zeros((n, n), dtype=complex) for name in names}
        for category in ("self", "adjacent", "near_nonadjacent", "far_nonadjacent")
    }
    pair_rows = []
    near_cutoff_m = NEAR_CUTOFF_MULTIPLIER * mesh.radius_m

    for em in mesh.elements:
        for en in mesh.elements:
            category, min_segment_distance = pair_category(
                mesh, em, en, near_cutoff_m
            )
            blocks = pair_component_blocks(
                mesh, em, en, QUADRATURE_ORDER, frequency_hz, pec
            )
            obs_nodes = [em.start_node, em.end_node]
            src_nodes = [en.start_node, en.end_node]

            for name in names:
                add_local_block(
                    matrices[name], node_to_col, obs_nodes, src_nodes, blocks[name]
                )
                add_local_block(
                    category_matrices[category][name],
                    node_to_col, obs_nodes, src_nodes, blocks[name]
                )

            total_direct = blocks["direct_vector"] + blocks["direct_scalar"]
            total_image = blocks["image_vector"] + blocks["image_scalar"]
            total_pair = total_direct + total_image

            row = {
                "vertical_mm": v_mm,
                "horizontal_mm": h_mm,
                "mesh_mm": mesh_mm,
                "frequency_GHz": frequency_hz / 1e9,
                "pec_image_enabled": pec,
                "obs_element": em.index,
                "src_element": en.index,
                "interaction_class": category,
                "obs_arm": getattr(em, "arm", "not_exposed"),
                "src_arm": getattr(en, "arm", "not_exposed"),
                "min_finite_segment_distance_mm": min_segment_distance * 1e3,
                "min_direct_kernel_distance_mm": blocks["min_direct_kernel_distance_m"] * 1e3,
                "max_direct_kernel_distance_mm": blocks["max_direct_kernel_distance_m"] * 1e3,
                "min_image_kernel_distance_mm": (
                    blocks["min_image_kernel_distance_m"] * 1e3
                    if blocks["min_image_kernel_distance_m"] is not None else ""
                ),
                "direct_vector_block_norm": np.linalg.norm(blocks["direct_vector"], "fro"),
                "direct_scalar_block_norm": np.linalg.norm(blocks["direct_scalar"], "fro"),
                "direct_total_block_norm": np.linalg.norm(total_direct, "fro"),
                "image_vector_block_norm": np.linalg.norm(blocks["image_vector"], "fro"),
                "image_scalar_block_norm": np.linalg.norm(blocks["image_scalar"], "fro"),
                "image_total_block_norm": np.linalg.norm(total_image, "fro"),
                "combined_pair_block_norm": np.linalg.norm(total_pair, "fro"),
                "direct_vector_signed_real_sum": np.sum(blocks["direct_vector"]).real,
                "direct_scalar_signed_real_sum": np.sum(blocks["direct_scalar"]).real,
                "direct_vector_signed_imag_sum": np.sum(blocks["direct_vector"]).imag,
                "direct_scalar_signed_imag_sum": np.sum(blocks["direct_scalar"]).imag,
            }
            pair_rows.append(row)

    reconstructed = sum(matrices.values(), start=np.zeros((n, n), dtype=complex))
    production = assemble_galerkin_matrix(
        mesh,
        frequency_hz=frequency_hz,
        quadrature_order=QUADRATURE_ORDER,
        include_pec_image=pec,
        image_scalar_sign=IMAGE_SCALAR_SIGN,
    )
    reconstruction_error = np.linalg.norm(reconstructed - production, "fro") / max(
        np.linalg.norm(production, "fro"), np.finfo(float).tiny
    )

    out_rows = []
    categories = ["self", "adjacent", "near_nonadjacent", "far_nonadjacent"]
    for category in categories:
        subset = [r for r in pair_rows if r["interaction_class"] == category]
        if not subset:
            continue
        row = {
            "vertical_mm": v_mm,
            "horizontal_mm": h_mm,
            "mesh_mm": mesh_mm,
            "frequency_GHz": frequency_hz / 1e9,
            "pec_image_enabled": pec,
            "interaction_class": category,
            "ordered_pair_count": len(subset),
        }
        for field in (
            "direct_vector_block_norm", "direct_scalar_block_norm",
            "direct_total_block_norm", "image_vector_block_norm",
            "image_scalar_block_norm", "image_total_block_norm",
            "combined_pair_block_norm",
        ):
            vals = np.array([r[field] for r in subset], dtype=float)
            row[f"{field}_sum"] = float(np.sum(vals))
            row[f"{field}_rss"] = float(np.linalg.norm(vals))
            row[f"{field}_max"] = float(np.max(vals))
        row["sum_direct_vector_real"] = sum(
            r["direct_vector_signed_real_sum"] for r in subset
        )
        row["sum_direct_scalar_real"] = sum(
            r["direct_scalar_signed_real_sum"] for r in subset
        )
        row["sum_direct_vector_imag"] = sum(
            r["direct_vector_signed_imag_sum"] for r in subset
        )
        row["sum_direct_scalar_imag"] = sum(
            r["direct_scalar_signed_imag_sum"] for r in subset
        )
        out_rows.append(row)

    summary = {
        "vertical_mm": v_mm,
        "horizontal_mm": h_mm,
        "mesh_mm": mesh_mm,
        "frequency_GHz": frequency_hz / 1e9,
        "pec_image_enabled": pec,
        "elements": mesh.n_elements,
        "unknowns": n,
        "ordered_element_pairs": len(pair_rows),
        "near_cutoff_mm": near_cutoff_m * 1e3,
        "production_matrix_frobenius_norm": float(np.linalg.norm(production, "fro")),
        "reconstructed_matrix_frobenius_norm": float(np.linalg.norm(reconstructed, "fro")),
        "matrix_reconstruction_relative_error": float(reconstruction_error),
        "direct_vector_matrix_norm": float(np.linalg.norm(matrices["direct_vector"], "fro")),
        "direct_scalar_matrix_norm": float(np.linalg.norm(matrices["direct_scalar"], "fro")),
        "image_vector_matrix_norm": float(np.linalg.norm(matrices["image_vector"], "fro")),
        "image_scalar_matrix_norm": float(np.linalg.norm(matrices["image_scalar"], "fro")),
        "direct_total_matrix_norm": float(np.linalg.norm(
            matrices["direct_vector"] + matrices["direct_scalar"], "fro"
        )),
        "image_total_matrix_norm": float(np.linalg.norm(
            matrices["image_vector"] + matrices["image_scalar"], "fro"
        )),
    }

    print(
        f"V={v_mm:g} H={h_mm:g} mesh={mesh_mm:g} PEC={int(pec)} | "
        f"pairs={len(pair_rows)} | reconstruction={reconstruction_error:.3e}"
    )
    for row in out_rows:
        print(
            f"  {row['interaction_class']:18s} n={row['ordered_pair_count']:6d} | "
            f"||A||rss={row['direct_vector_block_norm_rss']:.4e} | "
            f"||Phi||rss={row['direct_scalar_block_norm_rss']:.4e} | "
            f"||direct||rss={row['direct_total_block_norm_rss']:.4e} | "
            f"||image||rss={row['image_total_block_norm_rss']:.4e}"
        )
    return pair_rows, out_rows, summary


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    solver_path = ROOT / "physics" / "thin_wire_mpiemom.py"
    solver_hash_before = sha256(solver_path)
    all_pairs, all_categories, all_summaries = [], [], []

    print("READ-ONLY PAIR-LEVEL EFIE KERNEL AUDIT")
    print(f"Solver SHA256 before: {solver_hash_before}")
    print(f"Q={QUADRATURE_ORDER}; near/far descriptive boundary = {NEAR_CUTOFF_MULTIPLIER}a")
    print("PEC image settings:", PEC_SETTINGS)
    print("No kernel is modified; 2a is classification only.")

    for v_mm, h_mm in CASES:
        for mesh_mm in MESHES_MM:
            for pec in PEC_SETTINGS:
                pairs, cats, summary = run_case(v_mm, h_mm, mesh_mm, pec)
                all_pairs.extend(pairs)
                all_categories.extend(cats)
                all_summaries.append(summary)

    solver_hash_after = sha256(solver_path)
    integrity = {
        "solver_sha256_before": solver_hash_before,
        "solver_sha256_after": solver_hash_after,
        "solver_unchanged": solver_hash_before == solver_hash_after,
        "quadrature_order": QUADRATURE_ORDER,
        "near_far_boundary_multiplier_a": NEAR_CUTOFF_MULTIPLIER,
        "near_far_boundary_is_descriptive_only": True,
        "pec_settings": PEC_SETTINGS,
        "cases": len(all_summaries),
        "pair_rows": len(all_pairs),
        "category_rows": len(all_categories),
    }

    out_dir = ROOT / "experiments" / "frequency_dependent" / "pair_kernel_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "pair_level_contributions.csv", all_pairs)
    write_csv(out_dir / "category_summary.csv", all_categories)
    write_csv(out_dir / "case_summary.csv", all_summaries)
    (out_dir / "integrity.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 100)
    print("AUDIT COMPLETE")
    print(json.dumps(integrity, indent=2))
    print(f"Output directory: {out_dir}")
    print("Inspect matrix reconstruction error before interpreting any contribution.")
    print("Frobenius block norms are magnitudes, not additive signed physical effects.")
    print("This audit does not validate the thin-wire EFIE against an independent solver.")


if __name__ == "__main__":
    main()
