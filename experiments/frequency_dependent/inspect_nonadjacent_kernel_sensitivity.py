from __future__ import annotations

"""
Isolated sensitivity experiment for the bent-monopole EFIE solver.

Production solver is imported but never modified.
Experimental change:
    For NON-ADJACENT direct interactions only, replace
        R_kernel = R
    with
        R_kernel = sqrt(R**2 + a**2)

Self and adjacent interactions, basis functions, testing, excitation,
quadrature, and all other solver settings are kept unchanged.

IMPORTANT:
This is a kernel-sensitivity experiment, NOT an asserted correction or
physical validation of the thin-wire EFIE model.
"""

from pathlib import Path
import sys
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from physics.thin_wire_mpiemom import (
    build_mesh,
    assemble_galerkin_matrix,
    delta_gap_excitation,
    element_quadrature,
    green_regularized,
    _adjacent_pair_quadrature,
    _is_adjacent,
    wavenumber,
    ETA0,
)


CASES = [
    (60.0, 15.0),
    (60.0, 30.0),
]
SEGMENT_SIZES_MM = [2.5, 1.25, 0.625]
QUADRATURE_ORDER = 16
WIRE_RADIUS_MM = 1.0
VOLTAGE = 1.0 + 0.0j


def assemble_nonadjacent_radius_variant(
    mesh,
    *,
    frequency_hz: float,
    quadrature_order: int,
) -> np.ndarray:
    """
    Reproduce the production direct Galerkin assembly, changing only
    the NON-ADJACENT direct kernel to sqrt(R^2 + a^2).

    No PEC image is included, matching the current investigation.
    """
    k = wavenumber(frequency_hz)
    eta = ETA0

    unknown_nodes = list(range(mesh.open_end_node))
    node_to_col = {node: col for col, node in enumerate(unknown_nodes)}
    n_unknown = len(unknown_nodes)
    Z = np.zeros((n_unknown, n_unknown), dtype=complex)

    qdata = [
        element_quadrature(mesh, e.index, quadrature_order)
        for e in mesh.elements
    ]

    for em in mesh.elements:
        xm, wm, bm_left, bm_right, sm = qdata[em.index]

        dphi_m = {
            em.start_node: -1.0 / em.length_m,
            em.end_node: +1.0 / em.length_m,
        }
        tm = np.array([em.tx, em.ty, em.tz])

        for en in mesh.elements:
            is_self = em.index == en.index
            is_adjacent = _is_adjacent(em, en)

            if is_adjacent:
                (
                    xmo, wmo, bmo_left, bmo_right,
                    xns, wns, bns_left, bns_right,
                ) = _adjacent_pair_quadrature(
                    mesh, em, en, base_order=quadrature_order
                )
                sm_pair = None
                sn_pair = None
            else:
                xmo, wmo = xm, wm
                bmo_left, bmo_right = bm_left, bm_right
                xns, wns, bns_left, bns_right, sn_pair = qdata[en.index]
                sm_pair = sm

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

            delta = xmo[:, None, :] - xns[None, :, :]
            R = np.linalg.norm(delta, axis=2)

            if is_self:
                # Exactly the production same-element treatment.
                ds = sm_pair[:, None] - sn_pair[None, :]
                R_kernel = np.sqrt(ds * ds + mesh.radius_m * mesh.radius_m)
            elif is_adjacent:
                # Exactly the production adjacent-element treatment.
                R_kernel = np.sqrt(R * R + mesh.radius_m * mesh.radius_m)
            else:
                # THE ONLY EXPERIMENTAL CHANGE:
                # finite-radius effective distance for non-adjacent pairs.
                R_kernel = np.sqrt(R * R + mesh.radius_m * mesh.radius_m)

            G = green_regularized(
                R_kernel,
                frequency_hz=frequency_hz,
                radius_m=mesh.radius_m,
            )

            tangent_dot = float(np.dot(tm, tn))
            W = wmo[:, None] * wns[None, :]

            for node_m, phi_m in obs_basis:
                if node_m not in node_to_col:
                    continue
                col_m = node_to_col[node_m]
                phi_m = np.asarray(phi_m)

                for node_n, phi_n in src_basis:
                    if node_n not in node_to_col:
                        continue
                    col_n = node_to_col[node_n]
                    phi_n = np.asarray(phi_n)

                    A_integral = np.sum(
                        W * phi_m[:, None] * phi_n[None, :]
                        * tangent_dot * G
                    )
                    phi_integral = np.sum(
                        W * dphi_m[node_m] * dphi_n[node_n] * G
                    )

                    Z[col_m, col_n] += (
                        1j * k * eta * A_integral
                        - 1j * eta / k * phi_integral
                    )

    return Z


def relative_frobenius_difference(A: np.ndarray, B: np.ndarray) -> float:
    denom = max(float(np.linalg.norm(A, ord="fro")), np.finfo(float).tiny)
    return float(np.linalg.norm(B - A, ord="fro") / denom)


def solve_from_matrix(Z: np.ndarray, V: np.ndarray, feed_index: int):
    I = np.linalg.solve(Z, V)
    feed_current = complex(I[feed_index])
    if not np.isfinite(feed_current) or abs(feed_current) == 0:
        raise RuntimeError("Invalid feed current in matrix comparison.")
    zin = VOLTAGE / feed_current
    residual = np.linalg.norm(Z @ I - V) / max(
        np.linalg.norm(V), np.finfo(float).tiny
    )
    cond = float(np.linalg.cond(Z))
    return I, complex(zin), cond, float(residual)


def run_case(v_mm: float, h_mm: float, segment_mm: float):
    frequency_hz = 299_792_458.0 / (4.0 * v_mm * 1e-3)

    mesh = build_mesh(
        vertical_length_mm=v_mm,
        horizontal_length_mm=h_mm,
        bend_angle_deg=90.0,
        segment_length_mm=segment_mm,
        wire_radius_mm=WIRE_RADIUS_MM,
    )

    # Baseline production matrix, unchanged.
    Z_base = assemble_galerkin_matrix(
        mesh,
        frequency_hz=frequency_hz,
        quadrature_order=QUADRATURE_ORDER,
        include_pec_image=False,
    )

    # Isolated experimental matrix.
    Z_exp = assemble_nonadjacent_radius_variant(
        mesh,
        frequency_hz=frequency_hz,
        quadrature_order=QUADRATURE_ORDER,
    )

    V = delta_gap_excitation(mesh, voltage_V=VOLTAGE)

    feed_index = mesh.feed_node
    I_base, zin_base, cond_base, res_base = solve_from_matrix(
        Z_base, V, feed_index
    )
    I_exp, zin_exp, cond_exp, res_exp = solve_from_matrix(
        Z_exp, V, feed_index
    )

    matrix_rel = relative_frobenius_difference(Z_base, Z_exp)
    current_rel = float(
        np.linalg.norm(I_exp - I_base)
        / max(np.linalg.norm(I_base), np.finfo(float).tiny)
    )
    zin_rel = float(
        abs(zin_exp - zin_base)
        / max(abs(zin_base), np.finfo(float).tiny)
    )

    result = {
        "vertical_mm": v_mm,
        "horizontal_mm": h_mm,
        "segment_mm": segment_mm,
        "frequency_GHz": frequency_hz / 1e9,
        "elements": mesh.n_elements,
        "unknowns": len(V),
        "baseline_R_ohm": zin_base.real,
        "baseline_X_ohm": zin_base.imag,
        "experimental_R_ohm": zin_exp.real,
        "experimental_X_ohm": zin_exp.imag,
        "impedance_relative_change_pct": 100.0 * zin_rel,
        "matrix_relative_frobenius_change_pct": 100.0 * matrix_rel,
        "current_relative_L2_change_pct": 100.0 * current_rel,
        "baseline_condition": cond_base,
        "experimental_condition": cond_exp,
        "baseline_residual": res_base,
        "experimental_residual": res_exp,
    }

    print("\n" + "=" * 112)
    print(
        f"V={v_mm:g} mm | H={h_mm:g} mm | mesh={segment_mm:g} mm | "
        f"f={frequency_hz/1e9:.8f} GHz"
    )
    print(f"Elements={mesh.n_elements} | Unknowns={len(V)}")
    print("\nBASELINE (production kernel)")
    print(f"  Zin       = {zin_base.real:+.9f} {zin_base.imag:+.9f}j ohm")
    print(f"  Condition = {cond_base:.6e}")
    print(f"  Residual  = {res_base:.6e}")
    print("\nEXPERIMENT (radius kernel for non-adjacent pairs)")
    print(f"  Zin       = {zin_exp.real:+.9f} {zin_exp.imag:+.9f}j ohm")
    print(f"  Condition = {cond_exp:.6e}")
    print(f"  Residual  = {res_exp:.6e}")
    print("\nDIFFERENCES")
    print(f"  Matrix relative Frobenius change = {100*matrix_rel:.6f}%")
    print(f"  Current relative L2 change       = {100*current_rel:.6f}%")
    print(f"  Impedance relative change       = {100*zin_rel:.6f}%")

    return result


def main():
    results = []

    print("ISOLATED NON-ADJACENT KERNEL SENSITIVITY EXPERIMENT")
    print("Production solver is not modified.")
    print(f"Quadrature order: {QUADRATURE_ORDER}")
    print(f"Wire radius: {WIRE_RADIUS_MM} mm")
    print("PEC image: disabled (same as current convergence investigation)")
    print(
        "Experimental change: non-adjacent R -> sqrt(R^2 + a^2) only."
    )
    print(
        "This is a sensitivity test, not a validated physical correction."
    )

    for v_mm, h_mm in CASES:
        for segment_mm in SEGMENT_SIZES_MM:
            results.append(run_case(v_mm, h_mm, segment_mm))

    output_dir = ROOT / "experiments" / "frequency_dependent"
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "nonadjacent_kernel_sensitivity_results.csv"

    fieldnames = list(results[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 112)
    print("EXPERIMENT COMPLETE")
    print(f"CSV results: {csv_path}")
    print("No production solver files were modified.")


if __name__ == "__main__":
    main()
