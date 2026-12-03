
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from physics.thin_wire_mpiemom import (
    ETA0,
    build_mesh,
    assemble_galerkin_matrix,
    delta_gap_excitation,
    wavenumber,
)

# ============================================================
# CONFIGURATION
# ============================================================

FREQUENCY_HZ = 1.0e9

VERTICAL_LENGTH_MM = 60.0
HORIZONTAL_LENGTH_MM = 25.0
BEND_ANGLE_DEG = 90.0
WIRE_RADIUS_MM = 1.0

MESH_SIZES_MM = [5.0, 2.5, 1.25]

# Independent composite Gauss-Legendre refinement.
# Each element parameter interval is divided into this many panels.
PANEL_LEVELS = [1, 2, 4, 8]

# Fixed Gauss-Legendre order inside each panel.
GAUSS_ORDER = 8

IMAGE_SCALAR_SIGN = -1.0
BASELINE_QUADRATURE_ORDER = 32

OUTPUT_DIR = Path("experiments/frequency_dependent")


# ============================================================
# INDEPENDENT QUADRATURE
# ============================================================

def composite_gauss_legendre(panel_count, order):
    """
    Independently construct composite Gauss-Legendre points
    and weights over [0, 1].

    Does not use the production solver's quadrature functions.
    """

    nodes, weights = np.polynomial.legendre.leggauss(order)

    all_points = []
    all_weights = []

    for panel in range(panel_count):

        left = panel / panel_count
        right = (panel + 1) / panel_count

        points = left + (nodes + 1.0) * (right - left) / 2.0
        mapped_weights = weights * (right - left) / 2.0

        all_points.append(points)
        all_weights.append(mapped_weights)

    return (
        np.concatenate(all_points),
        np.concatenate(all_weights),
    )


def green_function(distance, k):
    """
    Independent implementation of the free-space scalar Green kernel.
    """

    distance = np.asarray(distance, dtype=float)

    if np.any(distance <= 0.0):
        raise ValueError(
            "Zero or negative Green-function distance encountered."
        )

    return np.exp(-1j * k * distance) / (4.0 * np.pi * distance)


# ============================================================
# GEOMETRY ACCESS
# ============================================================

def node_xyz(mesh, node_index):
    node = mesh.nodes[node_index]

    return np.array(
        [node.x_m, node.y_m, node.z_m],
        dtype=float,
    )


def element_geometry(mesh, element):
    """
    Obtain endpoints and tangent directly from mesh node coordinates.
    """

    start = node_xyz(mesh, element.start_node)
    end = node_xyz(mesh, element.end_node)

    vector = end - start
    length = float(np.linalg.norm(vector))

    if length <= 0.0:
        raise ValueError("Zero-length element detected.")

    tangent = vector / length

    return start, end, length, tangent


def element_arm(element, tangent):
    """
    Identify the two orthogonal arms from actual tangent direction.
    """

    if abs(tangent[1]) > 1.0 - 1.0e-8:
        return "vertical"

    if abs(tangent[0]) > 1.0 - 1.0e-8:
        return "horizontal"

    raise ValueError(
        f"Unexpected element orientation: {tangent}"
    )


def classify_pair(mesh, em, en):
    """
    Return adjacent_bend or nonadjacent_across_bend.

    Adjacency is determined from shared mesh-node IDs,
    not from the production adjacency helper.
    """

    _, _, _, tm = element_geometry(mesh, em)
    _, _, _, tn = element_geometry(mesh, en)

    arm_m = element_arm(em, tm)
    arm_n = element_arm(en, tn)

    if arm_m == arm_n:
        return None

    shared = (
        {em.start_node, em.end_node}
        & {en.start_node, en.end_node}
    )

    if shared:
        return "adjacent_bend"

    return "nonadjacent_across_bend"


# ============================================================
# INDEPENDENT ELEMENT-PAIR INTEGRATION
# ============================================================

def integrate_pair(
    mesh,
    em,
    en,
    panel_count,
    frequency_hz,
):
    """
    Independently integrate one ordered element pair.

    Returns:
        direct_block: 2x2 complex matrix
        image_block:  2x2 complex matrix

    The integration uses:
      - independent composite Gauss-Legendre quadrature
      - endpoint-based element parameterization
      - explicit basis functions
      - explicit physical derivatives
      - independently evaluated direct and image distances

    It does not call production quadrature or Green-function helpers.
    """

    k = wavenumber(frequency_hz)
    eta = ETA0

    start_m, end_m, length_m, tm = element_geometry(mesh, em)
    start_n, end_n, length_n, tn = element_geometry(mesh, en)

    u, wu = composite_gauss_legendre(
        panel_count, GAUSS_ORDER
    )

    v, wv = composite_gauss_legendre(
        panel_count, GAUSS_ORDER
    )

    # Map [0,1] parameter coordinates to physical element coordinates.
    xm = start_m[None, :] + u[:, None] * (
        end_m - start_m
    )[None, :]

    xn = start_n[None, :] + v[:, None] * (
        end_n - start_n
    )[None, :]

    # Physical differential lengths.
    wm = wu * length_m
    wn = wv * length_n

    # Linear nodal basis functions.
    phi_m = np.column_stack((1.0 - u, u))
    phi_n = np.column_stack((1.0 - v, v))

    # Derivatives with respect to physical arc length.
    dphi_m = np.array(
        [-1.0 / length_m, +1.0 / length_m]
    )

    dphi_n = np.array(
        [-1.0 / length_n, +1.0 / length_n]
    )

    delta = xm[:, None, :] - xn[None, :, :]
    centerline_distance = np.linalg.norm(delta, axis=2)

    adjacent = bool(
        {em.start_node, em.end_node}
        & {en.start_node, en.end_node}
    )

    # Production convention being tested:
    # finite-radius treatment for adjacent direct interactions.
    if adjacent:
        direct_distance = np.sqrt(
            centerline_distance ** 2
            + mesh.radius_m ** 2
        )
    else:
        direct_distance = centerline_distance

    G_direct = green_function(
        direct_distance,
        k,
    )

    weights = wm[:, None] * wn[None, :]

    tangent_dot_direct = float(np.dot(tm, tn))

    # Reflect the source element across PEC plane y=0.
    xn_image = xn.copy()
    xn_image[:, 1] *= -1.0

    image_distance = np.linalg.norm(
        xm[:, None, :] - xn_image[None, :, :],
        axis=2,
    )

    G_image = green_function(
        image_distance,
        k,
    )

    # Component-wise reflected source-current tangent.
    tangent_dot_image = float(
        -tm[0] * tn[0]
        +tm[1] * tn[1]
        -tm[2] * tn[2]
    )

    direct_block = np.zeros((2, 2), dtype=complex)
    image_block = np.zeros((2, 2), dtype=complex)

    for i in range(2):
        for j in range(2):

            A_direct = np.sum(
                weights
                * phi_m[:, i, None]
                * phi_n[None, :, j]
                * tangent_dot_direct
                * G_direct
            )

            Phi_direct = np.sum(
                weights
                * dphi_m[i]
                * dphi_n[j]
                * G_direct
            )

            direct_block[i, j] = (
                1j * k * eta * A_direct
                - 1j * eta / k * Phi_direct
            )

            A_image = np.sum(
                weights
                * phi_m[:, i, None]
                * phi_n[None, :, j]
                * tangent_dot_image
                * G_image
            )

            Phi_image = np.sum(
                weights
                * dphi_m[i]
                * dphi_n[j]
                * G_image
            )

            image_block[i, j] = (
                1j * k * eta * A_image
                - 1j * eta / k
                * IMAGE_SCALAR_SIGN
                * Phi_image
            )

    return direct_block, image_block


# ============================================================
# GLOBAL MATRIX ACCUMULATION
# ============================================================

def add_local_block(global_matrix, mesh, em, en, block):
    """
    Insert an ordered 2x2 element interaction into the global matrix.
    """

    node_to_column = {
        node: node
        for node in range(mesh.open_end_node)
    }

    obs_nodes = [em.start_node, em.end_node]
    src_nodes = [en.start_node, en.end_node]

    for i, node_m in enumerate(obs_nodes):

        if node_m not in node_to_column:
            continue

        row = node_to_column[node_m]

        for j, node_n in enumerate(src_nodes):

            if node_n not in node_to_column:
                continue

            col = node_to_column[node_n]

            global_matrix[row, col] += block[i, j]

    return global_matrix


def build_independent_category_matrices(
    mesh,
    category,
    panel_count,
):
    """
    Construct direct and image matrices for all ordered
    cross-arm pairs belonging to one category.
    """

    n = mesh.open_end_node

    direct_matrix = np.zeros((n, n), dtype=complex)
    image_matrix = np.zeros((n, n), dtype=complex)

    pair_count = 0

    for em in mesh.elements:
        for en in mesh.elements:

            pair_type = classify_pair(mesh, em, en)

            if pair_type != category:
                continue

            direct, image = integrate_pair(
                mesh,
                em,
                en,
                panel_count,
                FREQUENCY_HZ,
            )

            add_local_block(
                direct_matrix,
                mesh,
                em,
                en,
                direct,
            )

            add_local_block(
                image_matrix,
                mesh,
                em,
                en,
                image,
            )

            pair_count += 1

    return direct_matrix, image_matrix, pair_count


# ============================================================
# METRICS
# ============================================================

def relative_matrix_error(A, B):
    denominator = np.linalg.norm(B, ord="fro")

    if denominator <= 1.0e-30:
        return float(np.linalg.norm(A - B, ord="fro"))

    return float(
        np.linalg.norm(A - B, ord="fro") / denominator
    )


def solve_impedance(Z, V, feed_node):
    current = np.linalg.solve(Z, V)

    feed_current = current[feed_node]

    if abs(feed_current) < 1.0e-14:
        raise RuntimeError("Feed current is too small.")

    zin = V[feed_node] / feed_current

    residual = (
        np.linalg.norm(Z @ current - V)
        / max(np.linalg.norm(V), 1.0e-30)
    )

    return (
        zin,
        float(np.linalg.cond(Z)),
        float(residual),
    )


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_csv = OUTPUT_DIR / (
        f"independent_bend_quadrature_{timestamp}.csv"
    )

    if output_csv.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {output_csv}"
        )

    categories = [
        "adjacent_bend",
        "nonadjacent_across_bend",
    ]

    rows = []

    print("=" * 100)
    print("INDEPENDENT BEND INTERACTION QUADRATURE AUDIT")
    print("=" * 100)

    print("Frequency:", FREQUENCY_HZ)
    print("Meshes:", MESH_SIZES_MM)
    print("Panel levels:", PANEL_LEVELS)
    print("Gauss order per panel:", GAUSS_ORDER)

    for h_mm in MESH_SIZES_MM:

        print("\n" + "=" * 100)
        print("MESH:", h_mm, "mm")
        print("=" * 100)

        mesh = build_mesh(
            vertical_length_mm=VERTICAL_LENGTH_MM,
            horizontal_length_mm=HORIZONTAL_LENGTH_MM,
            bend_angle_deg=BEND_ANGLE_DEG,
            segment_length_mm=h_mm,
            wire_radius_mm=WIRE_RADIUS_MM,
        )

        # Preserve the original production matrix.
        Z_baseline = assemble_galerkin_matrix(
            mesh,
            frequency_hz=FREQUENCY_HZ,
            quadrature_order=BASELINE_QUADRATURE_ORDER,
            include_pec_image=True,
            image_scalar_sign=IMAGE_SCALAR_SIGN,
        )

        V = delta_gap_excitation(
            mesh,
            voltage_V=1.0 + 0.0j,
        )

        baseline_zin, baseline_cond, baseline_residual = (
            solve_impedance(
                Z_baseline,
                V,
                mesh.feed_node,
            )
        )

        print(
            "Production baseline Zin:",
            f"{baseline_zin.real:.9f}"
            f"{baseline_zin.imag:+.9f}j ohm",
        )

        category_results = {}

        for category in categories:

            print("\nCATEGORY:", category)

            level_results = {}

            for panels in PANEL_LEVELS:

                direct, image, pair_count = (
                    build_independent_category_matrices(
                        mesh,
                        category,
                        panels,
                    )
                )

                combined = direct + image

                level_results[panels] = {
                    "direct": direct,
                    "image": image,
                    "combined": combined,
                    "pair_count": pair_count,
                }

                print(
                    f"Panels={panels:2d} | "
                    f"ordered pairs={pair_count:5d} | "
                    f"direct norm={np.linalg.norm(direct):.9e} | "
                    f"image norm={np.linalg.norm(image):.9e}"
                )

            reference_panels = PANEL_LEVELS[-1]
            reference = level_results[reference_panels]

            print("\nREFINEMENT ERRORS")

            for panels in PANEL_LEVELS:

                current = level_results[panels]

                direct_error = relative_matrix_error(
                    current["direct"],
                    reference["direct"],
                )

                image_error = relative_matrix_error(
                    current["image"],
                    reference["image"],
                )

                combined_error = relative_matrix_error(
                    current["combined"],
                    reference["combined"],
                )

                print(
                    f"Panels={panels:2d} | "
                    f"direct={direct_error:.6e} | "
                    f"image={image_error:.6e} | "
                    f"combined={combined_error:.6e}"
                )

                rows.append({
                    "mesh_mm": h_mm,
                    "frequency_hz": FREQUENCY_HZ,
                    "category": category,
                    "panel_count": panels,
                    "gauss_order_per_panel": GAUSS_ORDER,
                    "reference_panel_count": reference_panels,
                    "ordered_pair_count": current["pair_count"],
                    "direct_norm": np.linalg.norm(
                        current["direct"]
                    ),
                    "image_norm": np.linalg.norm(
                        current["image"]
                    ),
                    "combined_norm": np.linalg.norm(
                        current["combined"]
                    ),
                    "direct_error_vs_finest": direct_error,
                    "image_error_vs_finest": image_error,
                    "combined_error_vs_finest": combined_error,
                })

            category_results[category] = level_results

        # ----------------------------------------------------
        # Impedance sensitivity counterfactual
        # ----------------------------------------------------

        print("\nIMPEDANCE COUNTERFACTUAL")

        for category in categories:

            levels = category_results[category]

            coarse = levels[PANEL_LEVELS[0]]["combined"]
            fine = levels[PANEL_LEVELS[-1]]["combined"]

            # Correct only the change in the independently
            # integrated cross-arm contribution.
            Z_corrected = Z_baseline.copy()
            Z_corrected += fine - coarse

            corrected_zin, corrected_cond, corrected_residual = (
                solve_impedance(
                    Z_corrected,
                    V,
                    mesh.feed_node,
                )
            )

            dz_percent = (
                abs(corrected_zin - baseline_zin)
                / max(abs(baseline_zin), 1.0e-30)
                * 100.0
            )

            print(
                category,
                "| corrected Zin:",
                f"{corrected_zin.real:.9f}"
                f"{corrected_zin.imag:+.9f}j ohm",
                "| dZ:",
                f"{dz_percent:.9f}%",
            )

            rows.append({
                "mesh_mm": h_mm,
                "frequency_hz": FREQUENCY_HZ,
                "category": category + "_impedance_counterfactual",
                "panel_count": PANEL_LEVELS[-1],
                "gauss_order_per_panel": GAUSS_ORDER,
                "reference_panel_count": PANEL_LEVELS[-1],
                "ordered_pair_count": levels[
                    PANEL_LEVELS[-1]
                ]["pair_count"],
                "baseline_zin_real_ohm": baseline_zin.real,
                "baseline_zin_imag_ohm": baseline_zin.imag,
                "corrected_zin_real_ohm": corrected_zin.real,
                "corrected_zin_imag_ohm": corrected_zin.imag,
                "impedance_change_percent": dz_percent,
                "baseline_condition_number": baseline_cond,
                "corrected_condition_number": corrected_cond,
                "baseline_residual": baseline_residual,
                "corrected_residual": corrected_residual,
            })

    # --------------------------------------------------------
    # Save results without overwriting anything.
    # --------------------------------------------------------

    fieldnames = list(dict.fromkeys(
        key
        for row in rows
        for key in row.keys()
    ))

    with output_csv.open(
        "x",
        newline="",
        encoding="utf-8",
    ) as stream:

        writer = csv.DictWriter(
            stream,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 100)
    print("INDEPENDENT AUDIT COMPLETED")
    print("=" * 100)
    print("Output:", output_csv)
    print("Rows:", len(rows))
    print("Production solver modified: NO")
    print("Existing results overwritten: NO")


if __name__ == "__main__":
    main()
