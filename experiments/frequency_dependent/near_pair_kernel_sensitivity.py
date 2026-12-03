from __future__ import annotations

"""
Controlled near-nonadjacent interaction sensitivity experiment.

Production solver is imported but never modified.

Baseline:
    Exact production assemble_galerkin_matrix().

Experimental variant:
    For direct NON-ADJACENT element pairs only, use
        R_kernel = sqrt(R**2 + a**2)
    if the exact minimum distance between the two finite straight segments
    is <= 2*a. All other pair treatments remain identical to production.

This is a sensitivity experiment, not a validated physical correction.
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

CASES = [(60.0, 15.0), (60.0, 30.0)]
SEGMENT_SIZES_MM = [2.5, 1.25, 0.625]
QUADRATURE_ORDER = 16
WIRE_RADIUS_MM = 1.0
CUTOFF_RADII = 2.0
VOLTAGE = 1.0 + 0.0j


def segment_distance(p1, q1, p2, q2):
    """Exact shortest distance between two finite 3-D line segments."""
    u = q1 - p1
    v = q2 - p2
    w = p1 - p2
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    D = a * c - b * b
    small = 1e-30

    sD = D
    tD = D

    if D < small:
        sN = 0.0
        sD = 1.0
        tN = e
        tD = c
    else:
        sN = b * e - c * d
        tN = a * e - b * d
        if sN < 0.0:
            sN = 0.0
            tN = e
            tD = c
        elif sN > sD:
            sN = sD
            tN = e + b
            tD = c

    if tN < 0.0:
        tN = 0.0
        if -d < 0.0:
            sN = 0.0
        elif -d > a:
            sN = sD
        else:
            sN = -d
            sD = a
    elif tN > tD:
        tN = tD
        if (-d + b) < 0.0:
            sN = 0.0
        elif (-d + b) > a:
            sN = sD
        else:
            sN = -d + b
            sD = a

    sc = 0.0 if abs(sN) < small else sN / sD
    tc = 0.0 if abs(tN) < small else tN / tD
    delta = w + sc * u - tc * v
    return float(np.linalg.norm(delta))


def element_endpoints(mesh, element):
    p0 = mesh.nodes[element.start_node]
    p1 = mesh.nodes[element.end_node]
    return (
        np.array([p0.x_m, p0.y_m, p0.z_m], dtype=float),
        np.array([p1.x_m, p1.y_m, p1.z_m], dtype=float),
    )


def find_close_nonadjacent_pairs(mesh, cutoff_m):
    """Return exact segment-distance-qualified non-adjacent element pairs."""
    endpoints = [element_endpoints(mesh, e) for e in mesh.elements]
    close = {}
    for i, em in enumerate(mesh.elements):
        for j in range(i + 1, len(mesh.elements)):
            en = mesh.elements[j]
            if _is_adjacent(em, en):
                continue
            p1, q1 = endpoints[i]
            p2, q2 = endpoints[j]
            distance = segment_distance(p1, q1, p2, q2)
            if distance <= cutoff_m + 1e-14:
                close[(i, j)] = distance
    return close


def assemble_near_pair_variant(mesh, *, frequency_hz, quadrature_order, close_pairs):
    """Mirror production direct assembly, changing only selected close pairs."""
    k = wavenumber(frequency_hz)
    eta = ETA0
    unknown_nodes = list(range(mesh.open_end_node))
    node_to_col = {node: col for col, node in enumerate(unknown_nodes)}
    Z = np.zeros((len(unknown_nodes), len(unknown_nodes)), dtype=complex)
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
                sm_pair = sn_pair = None
            else:
                xmo, wmo, bmo_left, bmo_right, sm_pair = qdata[em.index]
                xns, wns, bns_left, bns_right, sn_pair = qdata[en.index]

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
                ds = sm_pair[:, None] - sn_pair[None, :]
                R_kernel = np.sqrt(ds * ds + mesh.radius_m * mesh.radius_m)
            elif is_adjacent:
                R_kernel = np.sqrt(R * R + mesh.radius_m * mesh.radius_m)
            elif (
                em.index != en.index
                and (min(em.index, en.index), max(em.index, en.index)) in close_pairs
            ):
                R_kernel = np.sqrt(R * R + mesh.radius_m * mesh.radius_m)
            else:
                R_kernel = R

            G = green_regularized(
                R_kernel,
                frequency_hz=frequency_hz,
                radius_m=mesh.radius_m,
            )

            W = wmo[:, None] * wns[None, :]
            tangent_dot = float(np.dot(tm, tn))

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


def solve_matrix(Z, V, feed_index):
    I = np.linalg.solve(Z, V)
    feed_current = complex(I[feed_index])
    if not np.isfinite(feed_current) or abs(feed_current) == 0:
        raise RuntimeError("Invalid feed current.")
    zin = VOLTAGE / feed_current
    residual = np.linalg.norm(Z @ I - V) / max(
        np.linalg.norm(V), np.finfo(float).tiny
    )
    return I, complex(zin), float(np.linalg.cond(Z)), float(residual)


def run_case(v_mm, h_mm, segment_mm):
    frequency_hz = 299_792_458.0 / (4.0 * v_mm * 1e-3)
    mesh = build_mesh(
        vertical_length_mm=v_mm,
        horizontal_length_mm=h_mm,
        bend_angle_deg=90.0,
        segment_length_mm=segment_mm,
        wire_radius_mm=WIRE_RADIUS_MM,
    )
    cutoff_m = CUTOFF_RADII * mesh.radius_m
    close_pairs = find_close_nonadjacent_pairs(mesh, cutoff_m)

    Z_base = assemble_galerkin_matrix(
        mesh,
        frequency_hz=frequency_hz,
        quadrature_order=QUADRATURE_ORDER,
        include_pec_image=False,
    )
    Z_exp = assemble_near_pair_variant(
        mesh,
        frequency_hz=frequency_hz,
        quadrature_order=QUADRATURE_ORDER,
        close_pairs=close_pairs,
    )

    V = delta_gap_excitation(mesh, voltage_V=VOLTAGE)
    I_base, zin_base, cond_base, res_base = solve_matrix(
        Z_base, V, mesh.feed_node
    )
    I_exp, zin_exp, cond_exp, res_exp = solve_matrix(
        Z_exp, V, mesh.feed_node
    )

    matrix_rel = np.linalg.norm(Z_exp - Z_base, "fro") / max(
        np.linalg.norm(Z_base, "fro"), np.finfo(float).tiny
    )
    current_rel = np.linalg.norm(I_exp - I_base) / max(
        np.linalg.norm(I_base), np.finfo(float).tiny
    )
    zin_rel = abs(zin_exp - zin_base) / max(
        abs(zin_base), np.finfo(float).tiny
    )

    # The 2.5 mm mesh is expected to have no pairs within the 2 mm cutoff.
    # In that case the matrices should be identical to round-off.
    max_pair_distance_mm = (
        max(close_pairs.values()) * 1e3 if close_pairs else None
    )

    result = {
        "vertical_mm": v_mm,
        "horizontal_mm": h_mm,
        "segment_mm": segment_mm,
        "frequency_GHz": frequency_hz / 1e9,
        "elements": mesh.n_elements,
        "unknowns": len(V),
        "cutoff_mm": cutoff_m * 1e3,
        "close_nonadjacent_pair_count": len(close_pairs),
        "largest_qualified_pair_distance_mm": max_pair_distance_mm,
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
        "matrix_identical_to_roundoff": bool(matrix_rel < 1e-12),
    }

    print("\n" + "=" * 108)
    print(
        f"V={v_mm:g} mm | H={h_mm:g} mm | mesh={segment_mm:g} mm | "
        f"f={frequency_hz/1e9:.8f} GHz"
    )
    print(
        f"Elements={mesh.n_elements} | unknowns={len(V)} | "
        f"cutoff={cutoff_m*1e3:.3f} mm | qualifying nonadjacent pairs={len(close_pairs)}"
    )
    print("\nBASELINE")
    print(f"  Zin       = {zin_base.real:+.9f} {zin_base.imag:+.9f}j ohm")
    print(f"  Condition = {cond_base:.6e}")
    print(f"  Residual  = {res_base:.6e}")
    print("\nNEAR-PAIR-ONLY EXPERIMENT")
    print(f"  Zin       = {zin_exp.real:+.9f} {zin_exp.imag:+.9f}j ohm")
    print(f"  Condition = {cond_exp:.6e}")
    print(f"  Residual  = {res_exp:.6e}")
    print("\nDIFFERENCES")
    print(f"  Matrix relative Frobenius change = {100*matrix_rel:.9f}%")
    print(f"  Current relative L2 change       = {100*current_rel:.9f}%")
    print(f"  Impedance relative change        = {100*zin_rel:.9f}%")
    if not close_pairs:
        print("  CONTROL CHECK: no qualifying pairs; matrices should match exactly.")

    return result


def main():
    print("CONTROLLED NEAR-NONADJACENT KERNEL SENSITIVITY EXPERIMENT")
    print("Production solver source is imported unchanged.")
    print(f"Quadrature order: {QUADRATURE_ORDER}")
    print(f"Wire radius: {WIRE_RADIUS_MM} mm")
    print(f"Pair cutoff: {CUTOFF_RADII:g} radii = {CUTOFF_RADII*WIRE_RADIUS_MM:g} mm")
    print("PEC image: disabled, matching the preceding experiment.")
    print("Only non-adjacent pairs with exact finite-segment distance <= cutoff are modified.")
    print("Self, adjacent, and all farther non-adjacent interactions remain production-identical.")
    print("This is a sensitivity experiment, not a validated physical correction.")

    results = []
    for v_mm, h_mm in CASES:
        for segment_mm in SEGMENT_SIZES_MM:
            results.append(run_case(v_mm, h_mm, segment_mm))

    output_dir = ROOT / "experiments" / "frequency_dependent"
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "near_pair_kernel_sensitivity_results.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 108)
    print("EXPERIMENT COMPLETE")
    print(f"CSV results: {csv_path}")
    print("No production solver files were modified.")


if __name__ == "__main__":
    main()
