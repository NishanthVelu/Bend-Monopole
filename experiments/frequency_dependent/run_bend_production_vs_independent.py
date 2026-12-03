
from pathlib import Path
from datetime import datetime
import csv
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

from experiments.frequency_dependent.run_independent_bend_quadrature_audit import (
    integrate_pair,
    classify_pair,
    add_local_block,
    solve_impedance,
    PANEL_LEVELS,
    GAUSS_ORDER,
    FREQUENCY_HZ,
    IMAGE_SCALAR_SIGN,
    VERTICAL_LENGTH_MM,
    HORIZONTAL_LENGTH_MM,
    BEND_ANGLE_DEG,
    WIRE_RADIUS_MM,
)

MESH_SIZES_MM = [5.0, 2.5, 1.25]
PRODUCTION_Q = 32


def production_pair_block(mesh, em, en, q):
    """Reconstruct one production pair block using production quadrature."""

    k = wavenumber(FREQUENCY_HZ)
    eta = ETA0

    adjacent = _is_adjacent(em, en)

    if adjacent:
        (
            xmo, wmo, bm0, bm1,
            xns, wns, bn0, bn1,
        ) = _adjacent_pair_quadrature(
            mesh, em, en, base_order=q
        )
    else:
        xmo, wmo, bm0, bm1, _ = element_quadrature(
            mesh, em.index, q
        )
        xns, wns, bn0, bn1, _ = element_quadrature(
            mesh, en.index, q
        )

    tm = np.array([em.tx, em.ty, em.tz])
    tn = np.array([en.tx, en.ty, en.tz])

    delta = xmo[:, None, :] - xns[None, :, :]
    R = np.linalg.norm(delta, axis=2)

    if adjacent:
        R_direct = np.sqrt(R**2 + mesh.radius_m**2)
    else:
        R_direct = R

    Gd = green_regularized(
        R_direct,
        frequency_hz=FREQUENCY_HZ,
        radius_m=mesh.radius_m,
    )

    xn_img = xns.copy()
    xn_img[:, 1] *= -1.0

    Ri = np.linalg.norm(
        xmo[:, None, :] - xn_img[None, :, :],
        axis=2,
    )

    Gi = green_regularized(
        Ri,
        frequency_hz=FREQUENCY_HZ,
        radius_m=mesh.radius_m,
    )

    W = wmo[:, None] * wns[None, :]

    obs = [bm0, bm1]
    src = [bn0, bn1]

    dm = [-1.0 / em.length_m, 1.0 / em.length_m]
    dn = [-1.0 / en.length_m, 1.0 / en.length_m]

    dot_direct = float(np.dot(tm, tn))
    dot_image = float(
        -tm[0] * tn[0]
        + tm[1] * tn[1]
        - tm[2] * tn[2]
    )

    direct = np.zeros((2, 2), dtype=complex)
    image = np.zeros((2, 2), dtype=complex)

    for i in range(2):
        for j in range(2):

            A = np.sum(
                W * obs[i][:, None] * src[j][None, :]
                * dot_direct * Gd
            )
            P = np.sum(W * dm[i] * dn[j] * Gd)

            direct[i, j] = (
                1j * k * eta * A
                - 1j * eta / k * P
            )

            Ai = np.sum(
                W * obs[i][:, None] * src[j][None, :]
                * dot_image * Gi
            )
            Pi = np.sum(W * dm[i] * dn[j] * Gi)

            image[i, j] = (
                1j * k * eta * Ai
                - 1j * eta / k * IMAGE_SCALAR_SIGN * Pi
            )

    return direct, image


def build_production_category(mesh, category):
    n = mesh.open_end_node
    direct = np.zeros((n, n), dtype=complex)
    image = np.zeros((n, n), dtype=complex)
    count = 0

    for em in mesh.elements:
        for en in mesh.elements:

            if classify_pair(mesh, em, en) != category:
                continue

            d, im = production_pair_block(
                mesh, em, en, PRODUCTION_Q
            )

            add_local_block(direct, mesh, em, en, d)
            add_local_block(image, mesh, em, en, im)
            count += 1

    return direct, image, count


def rel_error(A, B):
    return np.linalg.norm(A - B) / max(
        np.linalg.norm(B), 1e-30
    )


def main():

    rows = []

    for h in MESH_SIZES_MM:

        print("\nMESH:", h, "mm")

        mesh = build_mesh(
            vertical_length_mm=VERTICAL_LENGTH_MM,
            horizontal_length_mm=HORIZONTAL_LENGTH_MM,
            bend_angle_deg=BEND_ANGLE_DEG,
            segment_length_mm=h,
            wire_radius_mm=WIRE_RADIUS_MM,
        )

        Zbase = assemble_galerkin_matrix(
            mesh,
            frequency_hz=FREQUENCY_HZ,
            quadrature_order=PRODUCTION_Q,
            include_pec_image=True,
            image_scalar_sign=IMAGE_SCALAR_SIGN,
        )

        V = delta_gap_excitation(mesh, voltage_V=1.0 + 0j)

        baseline_zin, baseline_cond, baseline_res = solve_impedance(
            Zbase, V, mesh.feed_node
        )

        print("Production full Zin:", baseline_zin)

        for category in (
            "adjacent_bend",
            "nonadjacent_across_bend",
        ):

            # Independent reference at finest panel level.
            independent_d, independent_i, independent_count = (
                None, None, 0
            )

            for em in mesh.elements:
                for en in mesh.elements:

                    if classify_pair(mesh, em, en) != category:
                        continue

                    d, im = integrate_pair(
                        mesh,
                        em,
                        en,
                        PANEL_LEVELS[-1],
                        FREQUENCY_HZ,
                    )

                    if independent_d is None:
                        independent_d = np.zeros_like(Zbase)
                        independent_i = np.zeros_like(Zbase)

                    add_local_block(independent_d, mesh, em, en, d)
                    add_local_block(independent_i, mesh, em, en, im)
                    independent_count += 1

            # Production category reconstructed separately.
            prod_d, prod_i, prod_count = build_production_category(
                mesh, category
            )

            if prod_count != independent_count:
                raise RuntimeError(
                    f"Pair count mismatch for {category}: "
                    f"production={prod_count}, "
                    f"independent={independent_count}"
                )

            independent = independent_d + independent_i
            production = prod_d + prod_i

            direct_error = rel_error(
                independent_d, prod_d
            )
            image_error = rel_error(
                independent_i, prod_i
            )
            combined_error = rel_error(
                independent, production
            )

            delta = independent - production

            corrected = Zbase + delta

            corrected_zin, corrected_cond, corrected_res = (
                solve_impedance(
                    corrected, V, mesh.feed_node
                )
            )

            dz = (
                abs(corrected_zin - baseline_zin)
                / max(abs(baseline_zin), 1e-30)
                * 100.0
            )

            print(
                category,
                "| pairs:", prod_count,
                "| direct error:", f"{direct_error:.6e}",
                "| image error:", f"{image_error:.6e}",
                "| combined error:", f"{combined_error:.6e}",
                "| dZ:", f"{dz:.9f}%",
            )

            rows.append({
                "mesh_mm": h,
                "category": category,
                "production_order": PRODUCTION_Q,
                "independent_panels": PANEL_LEVELS[-1],
                "independent_gauss_order": GAUSS_ORDER,
                "pair_count": prod_count,
                "direct_relative_error": direct_error,
                "image_relative_error": image_error,
                "combined_relative_error": combined_error,
                "production_zin_real": baseline_zin.real,
                "production_zin_imag": baseline_zin.imag,
                "corrected_zin_real": corrected_zin.real,
                "corrected_zin_imag": corrected_zin.imag,
                "impedance_change_percent": dz,
                "production_condition": baseline_cond,
                "corrected_condition": corrected_cond,
                "production_residual": baseline_res,
                "corrected_residual": corrected_res,
            })

    out = Path("experiments/frequency_dependent")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out / f"bend_production_vs_independent_{stamp}.csv"

    fields = list(dict.fromkeys(
        key for row in rows for key in row
    ))

    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print("\nCOMPARISON COMPLETE")
    print("Output:", path)
    print("Production solver modified: NO")


if __name__ == "__main__":
    main()
