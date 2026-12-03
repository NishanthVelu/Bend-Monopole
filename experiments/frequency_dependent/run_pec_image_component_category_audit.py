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
QUADRATURE_ORDER = 32
MESH_SIZES_MM = [5.0, 2.5, 1.25]

VERTICAL_LENGTH_MM = 60.0
HORIZONTAL_LENGTH_MM = 25.0
BEND_ANGLE_DEG = 90.0
WIRE_RADIUS_MM = 1.0

OUTPUT_DIR = Path("experiments/frequency_dependent")

# Numerical tolerance for identifying parallel/antiparallel
# element directions on the same straight arm.
PARALLEL_TOLERANCE = 1.0e-8

CATEGORIES = (
    "self",
    "adjacent",
    "same_arm",
    "across_bend",
)

COMPONENTS = ("vector", "scalar")


def relative_error(A, B):
    return (
        np.linalg.norm(A - B, ord="fro")
        / max(np.linalg.norm(B, ord="fro"), 1.0e-30)
    )


def symmetry_error(A):
    return (
        np.linalg.norm(A - A.T, ord="fro")
        / max(np.linalg.norm(A, ord="fro"), 1.0e-30)
    )


def classify_pair(em, en):
    """Classify using actual connectivity and element directions."""

    if em.index == en.index:
        return "self"

    if _is_adjacent(em, en):
        return "adjacent"

    tm = np.array([em.tx, em.ty, em.tz], dtype=float)
    tn = np.array([en.tx, en.ty, en.tz], dtype=float)

    alignment = abs(float(np.dot(tm, tn)))

    if alignment >= 1.0 - PARALLEL_TOLERANCE:
        return "same_arm"

    return "across_bend"


def assemble_split_image(mesh):
    """
    Independently accumulate PEC image vector and scalar terms.

    This reproduces the current production image-kernel treatment.
    It does not introduce a new kernel or modify the solver.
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
        element_quadrature(mesh, e.index, QUADRATURE_ORDER)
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
                    base_order=QUADRATURE_ORDER,
                )

            else:

                (
                    _xm, _wm, _bm_left, _bm_right, _sm
                ) = qdata[em.index]

                (
                    _xn, _wn, _bn_left, _bn_right, _sn
                ) = qdata[en.index]

                xmo, wmo, bmo_left, bmo_right = (
                    _xm, _wm, _bm_left, _bm_right
                )

                xns, wns, bns_left, bns_right = (
                    _xn, _wn, _bn_left, _bn_right
                )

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

            # Reflect source coordinates across PEC plane y=0.
            xn_img = xns.copy()
            xn_img[:, 1] *= -1.0

            R_img = np.linalg.norm(
                xmo[:, None, :] - xn_img[None, :, :],
                axis=2,
            )

            # Keep the exact current production image-kernel treatment.
            G_img = green_regularized(
                R_img,
                frequency_hz=FREQUENCY_HZ,
                radius_m=mesh.radius_m,
            )

            W = wmo[:, None] * wns[None, :]

            # PEC image tangent:
            # (-tx, +ty, -tz)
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

                    vector_value = 1j * k * eta * A_img

                    # Production default image_scalar_sign = -1.
                    scalar_value = (
                        -1j * eta / k * (-1.0) * phi_img
                    )

                    vector_parts[category][row, col] += (
                        vector_value
                    )

                    scalar_parts[category][row, col] += (
                        scalar_value
                    )

    return vector_parts, scalar_parts, pair_counts


def main():

    print("=" * 100)
    print("PEC IMAGE VECTOR / SCALAR INTERACTION-CATEGORY AUDIT")
    print("=" * 100)

    print("Frequency:", FREQUENCY_HZ, "Hz")
    print("Quadrature:", QUADRATURE_ORDER)
    print("Geometry:", VERTICAL_LENGTH_MM, "+", HORIZONTAL_LENGTH_MM, "mm")
    print("Wire radius:", WIRE_RADIUS_MM, "mm")
    print("Mesh sizes:", MESH_SIZES_MM)

    records = []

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

        print("Elements:", len(mesh.elements))
        print("Unknowns:", mesh.open_end_node)

        vector_parts, scalar_parts, pair_counts = (
            assemble_split_image(mesh)
        )

        vector_total = sum(
            vector_parts.values(),
            start=np.zeros_like(next(iter(vector_parts.values()))),
        )

        scalar_total = sum(
            scalar_parts.values(),
            start=np.zeros_like(next(iter(scalar_parts.values()))),
        )

        image_reconstructed = vector_total + scalar_total

        # Independent production matrices.
        Z_direct = assemble_galerkin_matrix(
            mesh,
            frequency_hz=FREQUENCY_HZ,
            quadrature_order=QUADRATURE_ORDER,
            include_pec_image=False,
        )

        Z_pec = assemble_galerkin_matrix(
            mesh,
            frequency_hz=FREQUENCY_HZ,
            quadrature_order=QUADRATURE_ORDER,
            include_pec_image=True,
            image_scalar_sign=-1.0,
        )

        image_production = Z_pec - Z_direct

        reconstruction_error = relative_error(
            image_reconstructed,
            image_production,
        )

        print("\nRECONSTRUCTION VALIDATION")
        print(
            "Vector + scalar vs production image:",
            f"{reconstruction_error:.6e}",
        )

        print(
            "Production image symmetry:",
            f"{symmetry_error(image_production):.6e}",
        )

        print("\nCATEGORY CONTRIBUTIONS")
        print(
            f"{'Category':<16}"
            f"{'Pairs':>10}"
            f"{'Vector norm':>18}"
            f"{'Scalar norm':>18}"
            f"{'Scalar/Vector':>18}"
        )

        for category in CATEGORIES:

            v = vector_parts[category]
            s = scalar_parts[category]

            vnorm = np.linalg.norm(v, ord="fro")
            snorm = np.linalg.norm(s, ord="fro")

            ratio = snorm / max(vnorm, 1.0e-30)

            print(
                f"{category:<16}"
                f"{pair_counts[category]:>10d}"
                f"{vnorm:>18.8e}"
                f"{snorm:>18.8e}"
                f"{ratio:>18.6e}"
            )

            records.append({
                "mesh_mm": h_mm,
                "frequency_hz": FREQUENCY_HZ,
                "quadrature": QUADRATURE_ORDER,
                "category": category,
                "ordered_element_pairs": pair_counts[category],
                "vector_frobenius_norm": vnorm,
                "scalar_frobenius_norm": snorm,
                "scalar_to_vector_norm_ratio": ratio,
                "vector_symmetry_error": symmetry_error(v),
                "scalar_symmetry_error": symmetry_error(s),
                "reconstruction_error": reconstruction_error,
            })

        vnorm = np.linalg.norm(vector_total, ord="fro")
        snorm = np.linalg.norm(scalar_total, ord="fro")

        print("\nTOTAL IMAGE CONTRIBUTION")
        print("Vector norm:", f"{vnorm:.10e}")
        print("Scalar norm:", f"{snorm:.10e}")
        print("Scalar/vector ratio:", f"{snorm / max(vnorm, 1e-30):.10e}")
        print("Production image norm:", f"{np.linalg.norm(image_production, ord='fro'):.10e}")

        records.append({
            "mesh_mm": h_mm,
            "frequency_hz": FREQUENCY_HZ,
            "quadrature": QUADRATURE_ORDER,
            "category": "TOTAL",
            "ordered_element_pairs": sum(pair_counts.values()),
            "vector_frobenius_norm": vnorm,
            "scalar_frobenius_norm": snorm,
            "scalar_to_vector_norm_ratio": snorm / max(vnorm, 1e-30),
            "vector_symmetry_error": symmetry_error(vector_total),
            "scalar_symmetry_error": symmetry_error(scalar_total),
            "reconstruction_error": reconstruction_error,
        })

    # Unique timestamped output; never overwrite an earlier result.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = (
        OUTPUT_DIR
        / f"pec_image_component_category_audit_{timestamp}.csv"
    )

    if output_file.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {output_file}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(records[0].keys()),
        )

        writer.writeheader()
        writer.writerows(records)

    print("\n" + "=" * 100)
    print("AUDIT COMPLETED")
    print("=" * 100)
    print("CSV:", output_file)
    print("Rows:", len(records))
    print("Production solver was not modified.")
    print("Existing outputs were not overwritten.")


if __name__ == "__main__":
    main()
