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
    delta_gap_excitation,
    element_quadrature,
    green_regularized,
    wavenumber,
)

# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

FREQUENCY_HZ = 1.0e9
MESH_SIZES_MM = [5.0, 2.5, 1.25]
QUADRATURE_ORDERS = [32, 64, 128, 256]

VERTICAL_LENGTH_MM = 60.0
HORIZONTAL_LENGTH_MM = 25.0
BEND_ANGLE_DEG = 90.0
WIRE_RADIUS_MM = 1.0

IMAGE_SCALAR_SIGN = -1.0

OUTPUT_DIR = Path("experiments/frequency_dependent")


def relative_error(A, B):
    return (
        np.linalg.norm(A - B, ord="fro")
        / max(np.linalg.norm(B, ord="fro"), 1.0e-30)
    )


def frobenius_norm(A):
    return float(np.linalg.norm(A, ord="fro"))


def classify_arm(element):
    t = np.array([element.tx, element.ty, element.tz])

    if abs(t[1]) >= 1.0 - 1.0e-8:
        return "vertical"

    if abs(t[0]) >= 1.0 - 1.0e-8:
        return "horizontal"

    raise RuntimeError(
        f"Unexpected element orientation: {t}"
    )


def pair_category(em, en):
    if classify_arm(em) == classify_arm(en):
        return None

    if _is_adjacent(em, en):
        return "adjacent_bend"

    return "nonadjacent_across_bend"


def pair_block(mesh, em, en, q):
    """
    Independently accumulate the local 2x2 direct and PEC-image
    interaction blocks for one ordered element pair.

    Uses the same documented production kernel conventions.
    This tests integration convergence, not physical correctness.
    """

    k = wavenumber(FREQUENCY_HZ)
    eta = ETA0

    if _is_adjacent(em, en):

        (
            xmo, wmo, bmo_left, bmo_right,
            xns, wns, bns_left, bns_right,
        ) = _adjacent_pair_quadrature(
            mesh,
            em,
            en,
            base_order=q,
        )

    else:

        xm, wm, bm_left, bm_right, _ = element_quadrature(
            mesh, em.index, q
        )

        xn, wn, bn_left, bn_right, _ = element_quadrature(
            mesh, en.index, q
        )

        xmo, wmo = xm, wm
        bmo_left, bmo_right = bm_left, bm_right

        xns, wns = xn, wn
        bns_left, bns_right = bn_left, bn_right

    obs_basis = [bmo_left, bmo_right]
    src_basis = [bns_left, bns_right]

    dphi_m = [-1.0 / em.length_m, +1.0 / em.length_m]
    dphi_n = [-1.0 / en.length_m, +1.0 / en.length_m]

    tm = np.array([em.tx, em.ty, em.tz])
    tn = np.array([en.tx, en.ty, en.tz])

    tangent_dot_direct = float(np.dot(tm, tn))

    delta = xmo[:, None, :] - xns[None, :, :]
    R = np.linalg.norm(delta, axis=2)

    # Direct interaction:
    # Adjacent pairs use the production finite-radius treatment.
    if _is_adjacent(em, en):
        R_direct = np.sqrt(R * R + mesh.radius_m * mesh.radius_m)
    else:
        R_direct = R

    G_direct = green_regularized(
        R_direct,
        frequency_hz=FREQUENCY_HZ,
        radius_m=mesh.radius_m,
    )

    W = wmo[:, None] * wns[None, :]

    # PEC image interaction.
    xns_img = xns.copy()
    xns_img[:, 1] *= -1.0

    R_img = np.linalg.norm(
        xmo[:, None, :] - xns_img[None, :, :],
        axis=2,
    )

    G_img = green_regularized(
        R_img,
        frequency_hz=FREQUENCY_HZ,
        radius_m=mesh.radius_m,
    )

    tangent_dot_image = float(
        -tm[0] * tn[0]
        + tm[1] * tn[1]
        - tm[2] * tn[2]
    )

    direct_block = np.zeros((2, 2), dtype=complex)
    image_block = np.zeros((2, 2), dtype=complex)

    for i in range(2):
        for j in range(2):

            A_direct = np.sum(
                W
                * obs_basis[i][:, None]
                * src_basis[j][None, :]
                * tangent_dot_direct
                * G_direct
            )

            Phi_direct = np.sum(
                W * dphi_m[i] * dphi_n[j] * G_direct
            )

            direct_block[i, j] = (
                1j * k * eta * A_direct
                - 1j * eta / k * Phi_direct
            )

            A_image = np.sum(
                W
                * obs_basis[i][:, None]
                * src_basis[j][None, :]
                * tangent_dot_image
                * G_img
            )

            Phi_image = np.sum(
                W * dphi_m[i] * dphi_n[j] * G_img
            )

            image_block[i, j] = (
                1j * k * eta * A_image
                - 1j * eta / k * IMAGE_SCALAR_SIGN * Phi_image
            )

    return direct_block, image_block


def insert_pair_block(Z, mesh, em, en, block, sign=1.0):
    """Map local 2x2 pair block into global matrix."""

    unknown_nodes = list(range(mesh.open_end_node))
    node_to_col = {
        node: col for col, node in enumerate(unknown_nodes)
    }

    obs_nodes = [em.start_node, em.end_node]
    src_nodes = [en.start_node, en.end_node]

    for i, node_m in enumerate(obs_nodes):

        if node_m not in node_to_col:
            continue

        row = node_to_col[node_m]

        for j, node_n in enumerate(src_nodes):

            if node_n not in node_to_col:
                continue

            col = node_to_col[node_n]
            Z[row, col] += sign * block[i, j]

    return Z


def solve_system(Z, V, feed_node):
    current = np.linalg.solve(Z, V)

    feed_col = feed_node

    if abs(current[feed_col]) < 1.0e-14:
        raise RuntimeError("Feed current too small for reliable impedance.")

    zin = V[feed_col] / current[feed_col]

    residual = (
        np.linalg.norm(Z @ current - V)
        / max(np.linalg.norm(V), 1.0e-30)
    )

    return (
        zin,
        float(np.linalg.cond(Z)),
        float(residual),
    )


def main():

    print("=" * 110)
    print("BEND INTERACTION DIRECT / PEC IMAGE QUADRATURE AUDIT")
    print("=" * 110)

    print("Frequency:", FREQUENCY_HZ)
    print("Mesh sizes:", MESH_SIZES_MM)
    print("Quadrature orders:", QUADRATURE_ORDERS)

    records = []

    for h_mm in MESH_SIZES_MM:

        print("\n" + "=" * 110)
        print("MESH:", h_mm, "mm")
        print("=" * 110)

        mesh = build_mesh(
            vertical_length_mm=VERTICAL_LENGTH_MM,
            horizontal_length_mm=HORIZONTAL_LENGTH_MM,
            bend_angle_deg=BEND_ANGLE_DEG,
            segment_length_mm=h_mm,
            wire_radius_mm=WIRE_RADIUS_MM,
        )

        vertical = [
            e for e in mesh.elements
            if classify_arm(e) == "vertical"
        ]

        horizontal = [
            e for e in mesh.elements
            if classify_arm(e) == "horizontal"
        ]

        # Every ordered cross-arm interaction is retained.
        pairs = []

        for em in vertical:
            for en in horizontal:
                pairs.append((em, en))

        for em in horizontal:
            for en in vertical:
                pairs.append((em, en))

        adjacent_pairs = [
            (em, en) for em, en in pairs
            if pair_category(em, en) == "adjacent_bend"
        ]

        nonadjacent_pairs = [
            (em, en) for em, en in pairs
            if pair_category(em, en) == "nonadjacent_across_bend"
        ]

        print("Total ordered cross-arm pairs:", len(pairs))
        print("Adjacent bend pairs:", len(adjacent_pairs))
        print("Nonadjacent across-bend pairs:", len(nonadjacent_pairs))

        if not adjacent_pairs:
            raise RuntimeError("No adjacent bend pair was identified.")

        # Store aggregate category matrices for every Q.
        category_blocks = {}

        for q in QUADRATURE_ORDERS:

            category_blocks[q] = {}

            for category, selected_pairs in (
                ("adjacent_bend", adjacent_pairs),
                ("nonadjacent_across_bend", nonadjacent_pairs),
            ):

                direct_total = np.zeros(
                    (mesh.open_end_node, mesh.open_end_node),
                    dtype=complex,
                )

                image_total = np.zeros_like(direct_total)

                for em, en in selected_pairs:

                    direct, image = pair_block(mesh, em, en, q)

                    insert_pair_block(
                        direct_total, mesh, em, en, direct
                    )

                    insert_pair_block(
                        image_total, mesh, em, en, image
                    )

                category_blocks[q][category] = {
                    "direct": direct_total,
                    "image": image_total,
                    "combined": direct_total + image_total,
                }

            print(
                f"Q{q}: "
                "pair integration completed"
            )

        # ----------------------------------------------------
        # Convergence relative to Q256
        # ----------------------------------------------------

        q_ref = max(QUADRATURE_ORDERS)

        print("\nINTERACTION MATRIX CONVERGENCE VS Q256")

        for category in (
            "adjacent_bend",
            "nonadjacent_across_bend",
        ):

            reference = category_blocks[q_ref][category]

            print("\nCATEGORY:", category)

            for q in QUADRATURE_ORDERS:

                current = category_blocks[q][category]

                direct_error = relative_error(
                    current["direct"], reference["direct"]
                )

                image_error = relative_error(
                    current["image"], reference["image"]
                )

                combined_error = relative_error(
                    current["combined"], reference["combined"]
                )

                print(
                    f"Q{q:3d}: "
                    f"direct={direct_error:.6e}, "
                    f"image={image_error:.6e}, "
                    f"combined={combined_error:.6e}"
                )

                records.append({
                    "mesh_mm": h_mm,
                    "frequency_hz": FREQUENCY_HZ,
                    "quadrature_order": q,
                    "reference_order": q_ref,
                    "category": category,
                    "ordered_pair_count": (
                        len(adjacent_pairs)
                        if category == "adjacent_bend"
                        else len(nonadjacent_pairs)
                    ),
                    "direct_matrix_norm": frobenius_norm(
                        current["direct"]
                    ),
                    "image_matrix_norm": frobenius_norm(
                        current["image"]
                    ),
                    "combined_matrix_norm": frobenius_norm(
                        current["combined"]
                    ),
                    "direct_error_vs_Q256": direct_error,
                    "image_error_vs_Q256": image_error,
                    "combined_error_vs_Q256": combined_error,
                })

        # ----------------------------------------------------
        # Full-system impedance counterfactual
        # ----------------------------------------------------

        print("\nFULL SYSTEM IMPEDANCE SENSITIVITY")

        Z_base = assemble_galerkin_matrix(
            mesh,
            frequency_hz=FREQUENCY_HZ,
            quadrature_order=32,
            include_pec_image=True,
            image_scalar_sign=IMAGE_SCALAR_SIGN,
        )

        V = delta_gap_excitation(
            mesh,
            voltage_V=1.0 + 0.0j,
        )

        baseline_zin, baseline_cond, baseline_residual = solve_system(
            Z_base, V, mesh.feed_node
        )

        print(
            f"Q32 baseline Zin = "
            f"{baseline_zin.real:.9f}"
            f"{baseline_zin.imag:+.9f}j ohm"
        )

        for category in (
            "adjacent_bend",
            "nonadjacent_across_bend",
        ):

            corrected = Z_base.copy()

            q32_blocks = category_blocks[32][category]
            q256_blocks = category_blocks[256][category]

            # Replace only this category's Q32 interaction contribution.
            corrected += (
                q256_blocks["combined"]
                - q32_blocks["combined"]
            )

            corrected_zin, corrected_cond, corrected_residual = (
                solve_system(corrected, V, mesh.feed_node)
            )

            change_percent = (
                abs(corrected_zin - baseline_zin)
                / max(abs(baseline_zin), 1.0e-30)
                * 100.0
            )

            print(
                f"{category}: "
                f"corrected Zin="
                f"{corrected_zin.real:.9f}"
                f"{corrected_zin.imag:+.9f}j ohm | "
                f"dZ={change_percent:.8f}% | "
                f"condition={corrected_cond:.6e} | "
                f"residual={corrected_residual:.3e}"
            )

            records.append({
                "mesh_mm": h_mm,
                "frequency_hz": FREQUENCY_HZ,
                "quadrature_order": 256,
                "reference_order": 256,
                "category": category + "_impedance_counterfactual",
                "ordered_pair_count": (
                    len(adjacent_pairs)
                    if category == "adjacent_bend"
                    else len(nonadjacent_pairs)
                ),
                "direct_matrix_norm": frobenius_norm(
                    q256_blocks["direct"]
                ),
                "image_matrix_norm": frobenius_norm(
                    q256_blocks["image"]
                ),
                "combined_matrix_norm": frobenius_norm(
                    q256_blocks["combined"]
                ),
                "direct_error_vs_Q256": 0.0,
                "image_error_vs_Q256": 0.0,
                "combined_error_vs_Q256": 0.0,
                "baseline_zin_real_ohm": baseline_zin.real,
                "baseline_zin_imag_ohm": baseline_zin.imag,
                "corrected_zin_real_ohm": corrected_zin.real,
                "corrected_zin_imag_ohm": corrected_zin.imag,
                "impedance_change_percent": change_percent,
                "baseline_condition_number": baseline_cond,
                "corrected_condition_number": corrected_cond,
                "baseline_residual": baseline_residual,
                "corrected_residual": corrected_residual,
            })

    # --------------------------------------------------------
    # Save unique output
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_file = OUTPUT_DIR / (
        f"pec_bend_interaction_audit_{timestamp}.csv"
    )

    if output_file.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {output_file}"
        )

    # Use union of fields because counterfactual rows contain extra fields.
    fieldnames = list(dict.fromkeys(
        key for row in records for key in row.keys()
    ))

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(records)

    print("\n" + "=" * 110)
    print("BEND INTERACTION AUDIT COMPLETED")
    print("=" * 110)
    print("Output:", output_file)
    print("Rows:", len(records))
    print("Production solver modified: NO")
    print("Existing results overwritten: NO")


if __name__ == "__main__":
    main()
