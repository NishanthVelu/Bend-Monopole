from __future__ import annotations

"""
Cutoff-sensitivity study for close non-adjacent direct EFIE interactions.

Production solver is imported but never modified.

For each geometry and mesh:
  1. Assemble the unchanged production matrix once.
  2. Identify non-adjacent segment pairs using exact finite-segment distance.
  3. Reassemble an experimental matrix for each cutoff:
         d_min <= 1.0 a
         d_min <= 1.5 a
         d_min <= 2.0 a
     For qualifying pairs only, use R_kernel = sqrt(R^2 + a^2).

Self, adjacent, and non-adjacent pairs outside the cutoff retain the
production treatment. This is a numerical sensitivity study, not a
validated physical correction.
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
CUTOFF_MULTIPLIERS = [1.0, 1.5, 2.0]
QUADRATURE_ORDER = 16
WIRE_RADIUS_MM = 1.0
VOLTAGE = 1.0 + 0.0j


def segment_distance(p1, q1, p2, q2):
    """Shortest distance between two finite 3-D line segments."""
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

    if D < small:
        sN, sD = 0.0, 1.0
        tN, tD = e, c
    else:
        sN, sD = b * e - c * d, D
        tN, tD = a * e - b * d, D
        if sN < 0.0:
            sN, tN, tD = 0.0, e, c
        elif sN > sD:
            sN, tN, tD = sD, e + b, c

    if tN < 0.0:
        tN = 0.0
        if -d < 0.0:
            sN = 0.0
        elif -d > a:
            sN = sD
        else:
            sN, sD = -d, a
    elif tN > tD:
        tN = tD
        if -d + b < 0.0:
            sN = 0.0
        elif -d + b > a:
            sN = sD
        else:
            sN, sD = -d + b, a

    sc = 0.0 if abs(sN) < small else sN / sD
    tc = 0.0 if abs(tN) < small else tN / tD
    return float(np.linalg.norm(w + sc * u - tc * v))


def endpoints(mesh, element):
    p0 = mesh.nodes[element.start_node]
    p1 = mesh.nodes[element.end_node]
    return (
        np.array([p0.x_m, p0.y_m, p0.z_m], dtype=float),
        np.array([p1.x_m, p1.y_m, p1.z_m], dtype=float),
    )


def all_nonadjacent_distances(mesh):
    """Map each unordered non-adjacent pair to its exact segment distance."""
    ends = [endpoints(mesh, e) for e in mesh.elements]
    distances = {}
    for i, em in enumerate(mesh.elements):
        for j in range(i + 1, len(mesh.elements)):
            en = mesh.elements[j]
            if _is_adjacent(em, en):
                continue
            p1, q1 = ends[i]
            p2, q2 = ends[j]
            distances[(i, j)] = segment_distance(p1, q1, p2, q2)
    return distances


def assemble_cutoff_variant(mesh, *, frequency_hz, quadrature_order, qualified_pairs):
    """Mirror production direct assembly with only selected pair kernels changed."""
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

            R = np.linalg.norm(
                xmo[:, None, :] - xns[None, :, :], axis=2
            )

            if is_self:
                ds = sm_pair[:, None] - sn_pair[None, :]
                R_kernel = np.sqrt(
                    ds * ds + mesh.radius_m * mesh.radius_m
                )
            elif is_adjacent:
                R_kernel = np.sqrt(
                    R * R + mesh.radius_m * mesh.radius_m
                )
            elif (
                min(em.index, en.index),
                max(em.index, en.index),
            ) in qualified_pairs:
                R_kernel = np.sqrt(
                    R * R + mesh.radius_m * mesh.radius_m
                )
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


def relative_change(new, reference):
    return float(abs(new - reference) / max(abs(reference), np.finfo(float).tiny))


def run_mesh_case(v_mm, h_mm, segment_mm):
    frequency_hz = 299_792_458.0 / (4.0 * v_mm * 1e-3)
    mesh = build_mesh(
        vertical_length_mm=v_mm,
        horizontal_length_mm=h_mm,
        bend_angle_deg=90.0,
        segment_length_mm=segment_mm,
        wire_radius_mm=WIRE_RADIUS_MM,
    )

    distances = all_nonadjacent_distances(mesh)
    Z_base = assemble_galerkin_matrix(
        mesh,
        frequency_hz=frequency_hz,
        quadrature_order=QUADRATURE_ORDER,
        include_pec_image=False,
    )
    V = delta_gap_excitation(mesh, voltage_V=VOLTAGE)
    I_base, zin_base, cond_base, res_base = solve_matrix(
        Z_base, V, mesh.feed_node
    )

    rows = []
    for multiplier in CUTOFF_MULTIPLIERS:
        cutoff_m = multiplier * mesh.radius_m
        qualified = {
            pair: distance
            for pair, distance in distances.items()
            if distance <= cutoff_m + 1e-14
        }
        qualified_pairs = set(qualified)

        Z_exp = assemble_cutoff_variant(
            mesh,
            frequency_hz=frequency_hz,
            quadrature_order=QUADRATURE_ORDER,
            qualified_pairs=qualified_pairs,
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
        zin_rel = relative_change(zin_exp, zin_base)

        row = {
            "vertical_mm": v_mm,
            "horizontal_mm": h_mm,
            "segment_mm": segment_mm,
            "frequency_GHz": frequency_hz / 1e9,
            "elements": mesh.n_elements,
            "unknowns": len(V),
            "cutoff_multiplier_a": multiplier,
            "cutoff_mm": cutoff_m * 1e3,
            "total_nonadjacent_pairs": len(distances),
            "qualified_nonadjacent_pairs": len(qualified),
            "minimum_nonadjacent_distance_mm": min(distances.values()) * 1e3 if distances else None,
            "maximum_qualified_distance_mm": max(qualified.values()) * 1e3 if qualified else None,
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
        rows.append(row)

        print(
            f"  cutoff={multiplier:.1f}a ({cutoff_m*1e3:.2f} mm): "
            f"pairs={len(qualified):4d} | "
            f"Zexp={zin_exp.real:+.6f}{zin_exp.imag:+.6f}j ohm | "
            f"dZ={100*zin_rel:.4f}% | "
            f"dM={100*matrix_rel:.4f}% | "
            f"dI={100*current_rel:.4f}% | "
            f"cond={cond_exp:.4e} | residual={res_exp:.2e}"
        )

        if not qualified and matrix_rel >= 1e-12:
            raise RuntimeError(
                "Control failure: no pairs qualified but experimental matrix differs."
            )

    return rows


def main():
    print("CUTOFF-SENSITIVITY EXPERIMENT")
    print("Production solver is imported unchanged.")
    print(f"Quadrature order: {QUADRATURE_ORDER}")
    print(f"Wire radius: {WIRE_RADIUS_MM} mm")
    print("Cutoffs: 1.0a, 1.5a, 2.0a")
    print("PEC image: disabled.")
    print("Only qualifying close non-adjacent direct pairs are modified.")
    print("This is sensitivity analysis, not physical validation.")

    all_rows = []
    for v_mm, h_mm in CASES:
        for segment_mm in SEGMENT_SIZES_MM:
            print("\n" + "=" * 105)
            print(
                f"V={v_mm:g} mm | H={h_mm:g} mm | mesh={segment_mm:g} mm | "
                f"f={299_792_458.0/(4*v_mm*1e-3)/1e9:.8f} GHz"
            )
            all_rows.extend(run_mesh_case(v_mm, h_mm, segment_mm))

    output_dir = ROOT / "experiments" / "frequency_dependent"
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "cutoff_sensitivity_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    print("\n" + "=" * 105)
    print("CUTOFF-SENSITIVITY EXPERIMENT COMPLETE")
    print(f"Cases: {len(all_rows)} (6 geometries/meshes x 3 cutoffs)")
    print(f"CSV results: {csv_path}")
    print("No production solver files were modified.")


if __name__ == "__main__":
    main()
