import csv
from datetime import datetime
from pathlib import Path

import numpy as np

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

# ============================================================
# FIXED EXPERIMENT CONFIGURATION
# ============================================================

FREQUENCY_HZ = 1.0e9
QUADRATURE_ORDERS = [16, 32, 64, 96, 128]
MESH_SIZES_MM = [5.0, 2.5, 1.25]

VERTICAL_LENGTH_MM = 60.0
HORIZONTAL_LENGTH_MM = 25.0
BEND_ANGLE_DEG = 90.0
WIRE_RADIUS_MM = 1.0

FEED_NODE = 0
FEED_ELEMENT = 0

OUTPUT_DIR = Path("experiments/frequency_dependent")

CATEGORIES = (
    "feed_self",
    "feed_adjacent",
    "feed_nonadjacent",
    "nonfeed_self",
    "nonfeed_adjacent",
    "nonfeed_same_arm",
    "nonfeed_across_bend",
)


def relative_error(A, B):
    return (
        np.linalg.norm(A - B, ord="fro")
        / max(np.linalg.norm(B, ord="fro"), 1.0e-30)
    )


def matrix_norm(A):
    return float(np.linalg.norm(A, ord="fro"))


def classify_base(em, en):
    if em.index == en.index:
        return "self"

    if _is_adjacent(em, en):
        return "adjacent"

    tm = np.array([em.tx, em.ty, em.tz], dtype=float)
    tn = np.array([en.tx, en.ty, en.tz], dtype=float)

    if abs(float(np.dot(tm, tn))) >= 1.0 - 1.0e-8:
        return "same_arm"

    return "across_bend"


def classify_pair(em, en):
    """Separate interactions involving the feed element."""

    if em.index == FEED_ELEMENT or en.index == FEED_ELEMENT:
        base = classify_base(em, en)

        if base == "self":
            return "feed_self"

        if base == "adjacent":
            return "feed_adjacent"

        return "feed_nonadjacent"

    return "nonfeed_" + classify_base(em, en)


def assemble_image_components(mesh, quadrature_order):
    """
    Independently assemble image vector and scalar matrices,
    separated into feed and non-feed interaction categories.

    The current production image kernel and reflection rule are retained.
    No production source is modified.
    """

    k = wavenumber(FREQUENCY_HZ)
    eta = ETA0

    unknown_nodes = list(range(mesh.open_end_node))
    node_to_col = {
        node: col for col, node in enumerate(unknown_nodes)
    }

    n_unknown = len(unknown_nodes)

    vector_parts = {
        name: np.zeros((n_unknown, n_unknown), dtype=complex)
        for name in CATEGORIES
    }

    scalar_parts = {
        name: np.zeros((n_unknown, n_unknown), dtype=complex)
        for name in CATEGORIES
    }

    pair_counts = {name: 0 for name in CATEGORIES}

    qdata = [
        element_quadrature(mesh, e.index, quadrature_order)
        for e in mesh.elements
    ]

    for em in mesh.elements:

        dphi_m = {
            em.start_node: -1.0 / em.length_m,
            em.end_node: +1.0 / em.length_m,
        }

        tm = np.array([em.tx, em.ty, em.tz])

        for en in mesh.elements:

            category = classify_pair(em, en)
            pair_counts[category] += 1

            if _is_adjacent(em, en):

                (
                    xmo, wmo, bmo_left, bmo_right,
                    xns, wns, bns_left, bns_right,
                ) = _adjacent_pair_quadrature(
                    mesh,
                    em,
                    en,
                    base_order=quadrature_order,
                )

            else:

                xm, wm, bm_left, bm_right, _sm = qdata[em.index]
                xn, wn, bn_left, bn_right, _sn = qdata[en.index]

                xmo, wmo = xm, wm
                bmo_left, bmo_right = bm_left, bm_right

                xns, wns = xn, wn
                bns_left, bns_right = bn_left, bn_right

            obs_basis = [
                (em.start_node, bmo_left),
                (em.end_node, bmo_right),
            ]

            src_basis = [
                (en.start_node, bns_left),
                (en.end_node, bns_right),
            ]

            dphi_n = {
                en.start_node: -1.0 / en.length_m,
                en.end_node: +1.0 / en.length_m,
            }

            tn = np.array([en.tx, en.ty, en.tz])

            # PEC plane: y = 0.
            xn_img = xns.copy()
            xn_img[:, 1] *= -1.0

            R_img = np.linalg.norm(
                xmo[:, None, :] - xn_img[None, :, :],
                axis=2,
            )

            G_img = green_regularized(
                R_img,
                frequency_hz=FREQUENCY_HZ,
                radius_m=mesh.radius_m,
            )

            W = wmo[:, None] * wns[None, :]

            image_tangent_dot = float(
                -tm[0] * tn[0]
                + tm[1] * tn[1]
                - tm[2] * tn[2]
            )

            for node_m, phi_m in obs_basis:

                if node_m not in node_to_col:
                    continue

                row = node_to_col[node_m]

                for node_n, phi_n in src_basis:

                    if node_n not in node_to_col:
                        continue

                    col = node_to_col[node_n]

                    A_img = np.sum(
                        W
                        * phi_m[:, None]
                        * phi_n[None, :]
                        * image_tangent_dot
                        * G_img
                    )

                    phi_img = np.sum(
                        W
                        * dphi_m[node_m]
                        * dphi_n[node_n]
                        * G_img
                    )

                    # Current PEC image vector term.
                    vector_value = 1j * k * eta * A_img

                    # Current production default: image_scalar_sign = -1.
                    scalar_value = (
                        1j * eta / k * phi_img
                    )

                    vector_parts[category][row, col] += vector_value
                    scalar_parts[category][row, col] += scalar_value

    return vector_parts, scalar_parts, pair_counts


def main():

    print("=" * 110)
    print("PEC FEED-REGION SCALAR IMAGE QUADRATURE CONVERGENCE AUDIT")
    print("=" * 110)

    print("Frequency:", FREQUENCY_HZ)
    print("Quadrature orders:", QUADRATURE_ORDERS)
    print("Mesh sizes:", MESH_SIZES_MM)
    print("Feed node:", FEED_NODE)
    print("Feed element:", FEED_ELEMENT)

    all_records = []

    for h_mm in MESH_SIZES_MM:

        print("\n" + "=" * 110)
        print("MESH SIZE:", h_mm, "mm")
        print("=" * 110)

        mesh = build_mesh(
            vertical_length_mm=VERTICAL_LENGTH_MM,
            horizontal_length_mm=HORIZONTAL_LENGTH_MM,
            bend_angle_deg=BEND_ANGLE_DEG,
            segment_length_mm=h_mm,
            wire_radius_mm=WIRE_RADIUS_MM,
        )

        if mesh.elements[FEED_ELEMENT].start_node != FEED_NODE:
            raise RuntimeError(
                "Configured feed element does not start at the feed node."
            )

        print("Elements:", len(mesh.elements))
        print("Unknowns:", mesh.open_end_node)
        print(
            "Feed element endpoints:",
            mesh.elements[FEED_ELEMENT].start_node,
            "->",
            mesh.elements[FEED_ELEMENT].end_node,
        )

        # Store category matrices for every quadrature order.
        scalar_by_q = {}
        vector_by_q = {}
        pair_counts = None

        for q in QUADRATURE_ORDERS:

            print("\nRunning Q =", q)

            vector_parts, scalar_parts, counts = (
                assemble_image_components(mesh, q)
            )

            vector_by_q[q] = vector_parts
            scalar_by_q[q] = scalar_parts

            if pair_counts is None:
                pair_counts = counts
            elif counts != pair_counts:
                raise RuntimeError(
                    "Interaction pair counts changed across quadrature orders."
                )

            # Independently check against production assembly.
            Z_direct = assemble_galerkin_matrix(
                mesh,
                frequency_hz=FREQUENCY_HZ,
                quadrature_order=q,
                include_pec_image=False,
            )

            Z_pec = assemble_galerkin_matrix(
                mesh,
                frequency_hz=FREQUENCY_HZ,
                quadrature_order=q,
                include_pec_image=True,
                image_scalar_sign=-1.0,
            )

            image_production = Z_pec - Z_direct

            vector_total = sum(
                vector_parts.values(),
                start=np.zeros_like(Z_direct),
            )

            scalar_total = sum(
                scalar_parts.values(),
                start=np.zeros_like(Z_direct),
            )

            reconstructed = vector_total + scalar_total

            reconstruction_error = relative_error(
                reconstructed,
                image_production,
            )

            print(
                "Production reconstruction error:",
                f"{reconstruction_error:.6e}",
            )

            if reconstruction_error > 1.0e-10:
                raise RuntimeError(
                    f"Production reconstruction failed at h={h_mm}, Q={q}"
                )

        # Q128 is the reference for each mesh.
        q_reference = max(QUADRATURE_ORDERS)

        print("\nCATEGORY QUADRATURE CONVERGENCE")
        print(
            f"{'Category':<23}"
            f"{'Q128 norm':>17}"
            f"{'Q16 error':>15}"
            f"{'Q32 error':>15}"
            f"{'Q64 error':>15}"
            f"{'Q96 error':>15}"
        )

        for category in CATEGORIES:

            reference = scalar_by_q[q_reference][category]
            reference_norm = matrix_norm(reference)

            errors = {}

            for q in QUADRATURE_ORDERS:
                errors[q] = relative_error(
                    scalar_by_q[q][category],
                    reference,
                )

            print(
                f"{category:<23}"
                f"{reference_norm:>17.8e}"
                f"{errors[16]:>15.6e}"
                f"{errors[32]:>15.6e}"
                f"{errors[64]:>15.6e}"
                f"{errors[96]:>15.6e}"
            )

            for q in QUADRATURE_ORDERS:

                current = scalar_by_q[q][category]
                vector_current = vector_by_q[q][category]

                previous_q = (
                    QUADRATURE_ORDERS[
                        QUADRATURE_ORDERS.index(q) - 1
                    ]
                    if q != QUADRATURE_ORDERS[0]
                    else None
                )

                successive_error = (
                    relative_error(
                        current,
                        scalar_by_q[previous_q][category],
                    )
                    if previous_q is not None
                    else None
                )

                all_records.append({
                    "mesh_mm": h_mm,
                    "frequency_hz": FREQUENCY_HZ,
                    "quadrature_order": q,
                    "reference_quadrature": q_reference,
                    "category": category,
                    "ordered_element_pairs": pair_counts[category],
                    "scalar_image_frobenius_norm": matrix_norm(current),
                    "vector_image_frobenius_norm": matrix_norm(vector_current),
                    "scalar_relative_error_vs_Q128": errors[q],
                    "scalar_relative_change_vs_previous_Q": successive_error,
                    "production_reconstruction_error": relative_error(
                        sum(
                            vector_by_q[q].values(),
                            start=np.zeros_like(current),
                        )
                        + sum(
                            scalar_by_q[q].values(),
                            start=np.zeros_like(current),
                        ),
                        (
                            assemble_galerkin_matrix(
                                mesh,
                                frequency_hz=FREQUENCY_HZ,
                                quadrature_order=q,
                                include_pec_image=True,
                                image_scalar_sign=-1.0,
                            )
                            - assemble_galerkin_matrix(
                                mesh,
                                frequency_hz=FREQUENCY_HZ,
                                quadrature_order=q,
                                include_pec_image=False,
                            )
                        ),
                    ),
                })

        # Total scalar matrix convergence.
        total_reference = sum(
            scalar_by_q[q_reference].values(),
            start=np.zeros((mesh.open_end_node, mesh.open_end_node), dtype=complex),
        )

        print("\nTOTAL SCALAR IMAGE CONVERGENCE")

        for q in QUADRATURE_ORDERS:

            total_current = sum(
                scalar_by_q[q].values(),
                start=np.zeros_like(total_reference),
            )

            print(
                f"Q{q:3d}: "
                f"norm={matrix_norm(total_current):.10e} | "
                f"relative error vs Q128="
                f"{relative_error(total_current, total_reference):.6e}"
            )

    # Unique timestamped CSV.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = (
        OUTPUT_DIR
        / f"pec_feed_region_quadrature_audit_{timestamp}.csv"
    )

    if output_file.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {output_file}"
        )

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(all_records[0].keys()),
        )

        writer.writeheader()
        writer.writerows(all_records)

    print("\n" + "=" * 110)
    print("EXPERIMENT COMPLETED")
    print("=" * 110)
    print("CSV:", output_file)
    print("Rows:", len(all_records))
    print("Meshes:", len(MESH_SIZES_MM))
    print("Quadrature orders:", len(QUADRATURE_ORDERS))
    print("Production solver modified: NO")
    print("Existing results overwritten: NO")


if __name__ == "__main__":
    main()
