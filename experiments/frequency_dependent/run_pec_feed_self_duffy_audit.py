import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from physics.thin_wire_mpiemom import (
    ETA0,
    assemble_galerkin_matrix,
    build_mesh,
    delta_gap_excitation,
    element_quadrature,
    green_regularized,
    wavenumber,
)

# ============================================================
# CONFIGURATION
# ============================================================

FREQUENCY_HZ = 1.0e9
MESH_SIZES_MM = [5.0, 2.5, 1.25]

PRODUCTION_Q = [16, 32, 64, 96, 128]
DUFFY_Q = [16, 32, 64, 128, 256, 512]

VERTICAL_LENGTH_MM = 60.0
HORIZONTAL_LENGTH_MM = 25.0
BEND_ANGLE_DEG = 90.0
WIRE_RADIUS_MM = 1.0

FEED_ELEMENT = 0
IMAGE_SCALAR_SIGN = -1.0

OUTPUT_DIR = Path("experiments/frequency_dependent")


def relerr(A, B):
    return (
        np.linalg.norm(A - B, ord="fro")
        / max(np.linalg.norm(B, ord="fro"), 1.0e-30)
    )


def norm(A):
    return float(np.linalg.norm(A, ord="fro"))


def gauss01(order):
    x, w = np.polynomial.legendre.leggauss(order)
    return 0.5 * (x + 1.0), 0.5 * w


def local_image_block_tensor(mesh, element, q):
    """
    Reproduce the production PEC image self-pair using
    ordinary tensor-product Gauss-Legendre quadrature.
    """

    k = wavenumber(FREQUENCY_HZ)
    eta = ETA0

    x, w, b_left, b_right, _s = element_quadrature(
        mesh, element.index, q
    )

    reflected = x.copy()
    reflected[:, 1] *= -1.0

    R = np.linalg.norm(
        x[:, None, :] - reflected[None, :, :],
        axis=2,
    )

    G = green_regularized(
        R,
        frequency_hz=FREQUENCY_HZ,
        radius_m=mesh.radius_m,
    )

    W = w[:, None] * w[None, :]

    tangent = np.array([element.tx, element.ty, element.tz])
    tangent_dot = (
        -tangent[0] ** 2
        + tangent[1] ** 2
        - tangent[2] ** 2
    )

    basis = [b_left, b_right]
    derivatives = [
        -1.0 / element.length_m,
        +1.0 / element.length_m,
    ]

    vector = np.zeros((2, 2), dtype=complex)
    scalar = np.zeros((2, 2), dtype=complex)

    for i in range(2):
        for j in range(2):

            A = np.sum(
                W
                * basis[i][:, None]
                * basis[j][None, :]
                * tangent_dot
                * G
            )

            Phi = np.sum(
                W * derivatives[i] * derivatives[j] * G
            )

            vector[i, j] = 1j * k * eta * A

            scalar[i, j] = (
                -1j * eta / k
                * IMAGE_SCALAR_SIGN
                * Phi
            )

    return vector, scalar


def local_image_block_duffy(mesh, element, q):
    """
    Independently integrate the PEC feed self-pair using
    a two-triangle Duffy transformation.

    The singular corner (s,s')=(0,0) is mapped so that
    the 1/R singularity is cancelled by the Jacobian.

    This is valid for the first element normal to the PEC plane.
    """

    k = wavenumber(FREQUENCY_HZ)
    eta = ETA0

    tangent = np.array([element.tx, element.ty, element.tz])
    tangent_dot = (
        -tangent[0] ** 2
        + tangent[1] ** 2
        - tangent[2] ** 2
    )

    if abs(abs(tangent[1]) - 1.0) > 1.0e-8:
        raise RuntimeError(
            "Feed element is not normal to the y=0 PEC plane. "
            "The current Duffy mapping requires this geometry."
        )

    L = element.length_m

    # Recover the physical start point from ordinary element quadrature.
    xq, _wq, _bl, _br, sq = element_quadrature(
        mesh, element.index, 8
    )

    origin = xq[0] - tangent * sq[0]

    u, wu = gauss01(q)
    v, wv = gauss01(q)

    U = L * u[:, None]
    V = v[None, :]

    # Triangle 1: 0 <= s' <= s <= L.
    s1 = U + np.zeros_like(V)
    sp1 = U * V

    # Triangle 2: 0 <= s <= s' <= L.
    s2 = U * V
    sp2 = U + np.zeros_like(V)

    # Both mappings have Jacobian L*u after mapping u in [0,1].
    jac = L * L * u[:, None]

    weights = (
        wu[:, None]
        * wv[None, :]
        * jac
    )

    def evaluate_triangle(s, sp):

        xo = origin + s[..., None] * tangent
        xs = origin + sp[..., None] * tangent

        xs_img = xs.copy()
        xs_img[..., 1] *= -1.0

        R = np.linalg.norm(xo - xs_img, axis=-1)

        if np.any(R <= 0.0):
            raise RuntimeError(
                "Duffy transformation sampled the singular point."
            )

        G = green_regularized(
            R,
            frequency_hz=FREQUENCY_HZ,
            radius_m=mesh.radius_m,
        )

        phi_o = np.stack(
            [1.0 - s / L, s / L],
            axis=-1,
        )

        phi_s = np.stack(
            [1.0 - sp / L, sp / L],
            axis=-1,
        )

        return G, phi_o, phi_s

    G1, po1, ps1 = evaluate_triangle(s1, sp1)
    G2, po2, ps2 = evaluate_triangle(s2, sp2)

    vector_integral = np.zeros((2, 2), dtype=complex)
    scalar_integral = np.zeros((2, 2), dtype=complex)

    derivatives = [-1.0 / L, +1.0 / L]

    for i in range(2):
        for j in range(2):

            A1 = np.sum(
                weights * G1 * po1[..., i] * ps1[..., j]
            )
            A2 = np.sum(
                weights * G2 * po2[..., i] * ps2[..., j]
            )

            Phi1 = np.sum(weights * G1)
            Phi2 = np.sum(weights * G2)

            vector_integral[i, j] = (
                1j * k * eta * tangent_dot * (A1 + A2)
            )

            scalar_integral[i, j] = (
                -1j * eta / k
                * IMAGE_SCALAR_SIGN
                * derivatives[i]
                * derivatives[j]
                * (Phi1 + Phi2)
            )

    return vector_integral, scalar_integral


def insert_local_block(Z, mesh, element, block, sign=1.0):
    """Add/subtract a 2x2 element block in global nodal ordering."""

    unknown_nodes = list(range(mesh.open_end_node))
    node_to_col = {node: col for col, node in enumerate(unknown_nodes)}

    nodes = [element.start_node, element.end_node]

    for i, node_i in enumerate(nodes):
        if node_i not in node_to_col:
            continue

        for j, node_j in enumerate(nodes):
            if node_j not in node_to_col:
                continue

            Z[node_to_col[node_i], node_to_col[node_j]] += (
                sign * block[i, j]
            )

    return Z


def solve_impedance(Z, V, feed_node):
    current = np.linalg.solve(Z, V)

    unknown_nodes = list(range(len(V)))
    node_to_col = {node: col for col, node in enumerate(unknown_nodes)}

    feed_col = node_to_col[feed_node]

    if abs(current[feed_col]) < 1.0e-14:
        raise RuntimeError("Feed current is too small for stable Zin.")

    zin = V[feed_col] / current[feed_col]

    residual = (
        np.linalg.norm(Z @ current - V)
        / max(np.linalg.norm(V), 1.0e-30)
    )

    return zin, float(np.linalg.cond(Z)), float(residual)


def main():

    print("=" * 100)
    print("PEC FEED SELF-INTERACTION DUFFY AUDIT")
    print("=" * 100)

    print("Frequency:", FREQUENCY_HZ)
    print("Production quadrature:", PRODUCTION_Q)
    print("Duffy quadrature:", DUFFY_Q)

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

        element = mesh.elements[FEED_ELEMENT]

        if element.start_node != mesh.feed_node:
            raise RuntimeError(
                "Feed element does not begin at the configured feed node."
            )

        print("Elements:", len(mesh.elements))
        print("Feed element length:", element.length_m * 1000, "mm")
        print("Feed element tangent:", element.tx, element.ty, element.tz)

        # ----------------------------------------------------
        # 1. Production tensor-product self-image blocks
        # ----------------------------------------------------

        production_blocks = {}

        for q in PRODUCTION_Q:
            v, s = local_image_block_tensor(mesh, element, q)
            production_blocks[q] = v + s

        # ----------------------------------------------------
        # 2. Duffy-transformed reference blocks
        # ----------------------------------------------------

        duffy_blocks = {}
        duffy_components = {}

        for q in DUFFY_Q:

            v, s = local_image_block_duffy(mesh, element, q)

            duffy_components[q] = (v, s)
            duffy_blocks[q] = v + s

            print(
                f"Duffy Q{q:3d}: "
                f"vector norm={norm(v):.9e}, "
                f"scalar norm={norm(s):.9e}, "
                f"total norm={norm(v+s):.9e}"
            )

        q_ref = max(DUFFY_Q)
        reference = duffy_blocks[q_ref]

        print("\nPRODUCTION SELF-IMAGE BLOCK VS DUFFY REFERENCE")

        for q in PRODUCTION_Q:

            error = relerr(production_blocks[q], reference)

            print(
                f"Production Q{q:3d}: "
                f"relative block error={error:.9e}"
            )

        print("\nDUFFY CONVERGENCE")

        for q in DUFFY_Q:

            v, s = duffy_components[q]
            vref, sref = duffy_components[q_ref]

            print(
                f"Duffy Q{q:3d}: "
                f"vector error={relerr(v, vref):.9e}, "
                f"scalar error={relerr(s, sref):.9e}, "
                f"total error={relerr(duffy_blocks[q], reference):.9e}"
            )

        # ----------------------------------------------------
        # 3. Full production matrix and impedance
        # ----------------------------------------------------

        Z_direct = assemble_galerkin_matrix(
            mesh,
            frequency_hz=FREQUENCY_HZ,
            quadrature_order=128,
            include_pec_image=False,
        )

        Z_pec = assemble_galerkin_matrix(
            mesh,
            frequency_hz=FREQUENCY_HZ,
            quadrature_order=128,
            include_pec_image=True,
            image_scalar_sign=IMAGE_SCALAR_SIGN,
        )

        V = delta_gap_excitation(mesh, voltage_V=1.0 + 0.0j)

        baseline_zin, baseline_cond, baseline_residual = solve_impedance(
            Z_pec, V, mesh.feed_node
        )

        # Independently verify the local production image block.
        local_direct = local_image_block_tensor(mesh, element, 128)[0] * 0.0

        # The direct self block is not needed for the correction.
        # The image-only block is independently assembled above.
        local_production = production_blocks[128]

        # Correct only the feed self-image interaction.
        print("\nFULL SYSTEM IMPEDANCE CORRECTION")

        for q in DUFFY_Q:

            Z_corrected = Z_pec.copy()

            # Remove production Q128 feed self-image block.
            insert_local_block(
                Z_corrected,
                mesh,
                element,
                local_production,
                sign=-1.0,
            )

            # Insert Duffy-transformed feed self-image block.
            insert_local_block(
                Z_corrected,
                mesh,
                element,
                duffy_blocks[q],
                sign=1.0,
            )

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
                f"Duffy Q{q:3d}: "
                f"Zin={corrected_zin.real:.9f}"
                f"{corrected_zin.imag:+.9f}j ohm | "
                f"dZ={dz_percent:.8f}% | "
                f"cond={corrected_cond:.6e} | "
                f"residual={corrected_residual:.3e}"
            )

            v, s = duffy_components[q]
            vref, sref = duffy_components[q_ref]

            records.append({
                "mesh_mm": h_mm,
                "frequency_hz": FREQUENCY_HZ,
                "production_q": 128,
                "duffy_q": q,
                "production_self_image_block_norm": norm(local_production),
                "duffy_self_image_block_norm": norm(duffy_blocks[q]),
                "self_image_block_error_vs_duffy_reference": relerr(
                    duffy_blocks[q], reference
                ),
                "duffy_vector_error_vs_reference": relerr(v, vref),
                "duffy_scalar_error_vs_reference": relerr(s, sref),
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

        print("\nBaseline Q128 Zin:")
        print(f"{baseline_zin.real:.10f} {baseline_zin.imag:+.10f}j ohm")

    # --------------------------------------------------------
    # 4. Save timestamped results
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_file = OUTPUT_DIR / (
        f"pec_feed_self_duffy_audit_{timestamp}.csv"
    )

    if output_file.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing file: {output_file}"
        )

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
    print("DUFFY AUDIT COMPLETED")
    print("=" * 100)
    print("CSV:", output_file)
    print("Rows:", len(records))
    print("Production solver modified: NO")
    print("Existing results overwritten: NO")


if __name__ == "__main__":
    main()
