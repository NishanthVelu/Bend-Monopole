from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

DRIVER = Path(__file__).resolve()
ROOT = DRIVER.parents[3]
sys.path.insert(0, str(ROOT))

import physics.thin_wire_mpiemom as mom  # noqa: E402

# READ-ONLY audit: production source is imported but never edited.
FREQ_HZ = 1.0e9
VERTICAL_MM = 60.0
HORIZONTAL_MM = 25.0
BEND_DEG = 90.0
RADIUS_MM = 1.0
Q_PRODUCTION = 32
MESHES_MM = (0.8333333333333334, 0.625, 0.5)
COMPOSITE_PANELS = (1, 2, 4, 8, 16, 32)
GL_ORDER = 12
VOLTAGE_V = 1.0 + 0.0j
PEC = True
IMAGE_SCALAR_SIGN = -1.0

OUT_ROOT = DRIVER.parent / "same_arm_kernel_convergence_audits"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def element_arm(mesh, e) -> str:
    # Geometry is axis-aligned: vertical elements have |ty| ~= 1;
    # horizontal elements have |tx| ~= 1.
    if abs(e.ty) > 0.9:
        return "vertical"
    if abs(e.tx) > 0.9:
        return "horizontal"
    return "oblique_or_unknown"


def panel_quadrature(mesh, e, panels: int, order: int):
    xi, wi = mom.gauss_legendre(order)
    all_points, all_weights, all_left, all_right = [], [], [], []
    p0 = mesh.nodes[e.start_node]
    p1 = mesh.nodes[e.end_node]
    for panel in range(panels):
        ua = panel / panels
        ub = (panel + 1) / panels
        u = ua + 0.5 * (xi + 1.0) * (ub - ua)
        wu = wi * (0.5 * (ub - ua)) * e.length_m
        pts = np.column_stack([
            p0.x_m + u * (p1.x_m - p0.x_m),
            p0.y_m + u * (p1.y_m - p0.y_m),
            p0.z_m + u * (p1.z_m - p0.z_m),
        ])
        all_points.append(pts)
        all_weights.append(wu)
        all_left.append(1.0 - u)
        all_right.append(u)
    return tuple(np.concatenate(x, axis=0) for x in
                 (all_points, all_weights, all_left, all_right))


def pair_block(mesh, em, en, panels: int, kernel_mode: str):
    """Independent composite-GL integration of one ordered, nonadjacent pair."""
    xm, wm, lm, rm = panel_quadrature(mesh, em, panels, GL_ORDER)
    xn, wn, ln, rn = panel_quadrature(mesh, en, panels, GL_ORDER)
    R = np.linalg.norm(xm[:, None, :] - xn[None, :, :], axis=2)
    if np.any(R <= 0.0):
        raise RuntimeError("Unexpected coincident points in nonadjacent pair.")
    if kernel_mode == "centerline":
        Rk = R
    elif kernel_mode == "radius_regularized":
        Rk = np.sqrt(R * R + mesh.radius_m * mesh.radius_m)
    else:
        raise ValueError(kernel_mode)
    k = mom.wavenumber(FREQ_HZ)
    G = np.exp(-1j * k * Rk) / (4.0 * np.pi * Rk)
    W = wm[:, None] * wn[None, :]
    tm = np.array([em.tx, em.ty, em.tz])
    tn = np.array([en.tx, en.ty, en.tz])
    tangent_dot = float(np.dot(tm, tn))
    dm = ( -1.0 / em.length_m, +1.0 / em.length_m )
    dn = ( -1.0 / en.length_m, +1.0 / en.length_m )
    obs_basis = (lm, rm)
    src_basis = (ln, rn)
    block = np.zeros((2, 2), dtype=complex)
    for a in range(2):
        for b in range(2):
            A = np.sum(W * obs_basis[a][:, None] *
                       src_basis[b][None, :] * tangent_dot * G)
            Phi = np.sum(W * dm[a] * dn[b] * G)
            block[a, b] = 1j * k * mom.ETA0 * A - 1j * mom.ETA0 / k * Phi
    return block


def production_pair_block(mesh, em, en):
    """Reproduce the production Q32 nonadjacent pair rule for comparison."""
    xm, wm, lm, rm, _sm = mom.element_quadrature(mesh, em.index, Q_PRODUCTION)
    xn, wn, ln, rn, _sn = mom.element_quadrature(mesh, en.index, Q_PRODUCTION)
    R = np.linalg.norm(xm[:, None, :] - xn[None, :, :], axis=2)
    k = mom.wavenumber(FREQ_HZ)
    G = mom.green_regularized(R, frequency_hz=FREQ_HZ,
                              radius_m=mesh.radius_m)
    W = wm[:, None] * wn[None, :]
    tm = np.array([em.tx, em.ty, em.tz])
    tn = np.array([en.tx, en.ty, en.tz])
    td = float(np.dot(tm, tn))
    dm = (-1.0 / em.length_m, +1.0 / em.length_m)
    dn = (-1.0 / en.length_m, +1.0 / en.length_m)
    ob, sb = (lm, rm), (ln, rn)
    block = np.zeros((2, 2), dtype=complex)
    for a in range(2):
        for b in range(2):
            A = np.sum(W * ob[a][:, None] * sb[b][None, :] * td * G)
            Phi = np.sum(W * dm[a] * dn[b] * G)
            block[a, b] = 1j*k*mom.ETA0*A - 1j*mom.ETA0/k*Phi
    return block


def pair_separation_mm(mesh, em, en):
    # For parallel same-arm elements, use the exact axial interval gap.
    a0 = mesh.nodes[em.start_node]
    a1 = mesh.nodes[em.end_node]
    b0 = mesh.nodes[en.start_node]
    b1 = mesh.nodes[en.end_node]
    A = np.array([[a0.x_m, a0.y_m, a0.z_m],
                  [a1.x_m, a1.y_m, a1.z_m]])
    B = np.array([[b0.x_m, b0.y_m, b0.z_m],
                  [b1.x_m, b1.y_m, b1.z_m]])
    # These selected pairs are collinear and parallel on one arm.
    axis = np.array([em.tx, em.ty, em.tz])
    proj_a = A @ axis
    proj_b = B @ axis
    gap = max(0.0, max(proj_a.min(), proj_b.min()) -
              min(proj_a.max(), proj_b.max()))
    return float(gap * 1000.0)


def choose_pairs(mesh):
    vertical = [e for e in mesh.elements if element_arm(mesh, e) == "vertical"]
    horizontal = [e for e in mesh.elements if element_arm(mesh, e) == "horizontal"]
    selected = []
    for arm_name, arm in (("vertical", vertical), ("horizontal", horizontal)):
        if len(arm) < 3:
            continue
        starts = sorted(set([0, max(0, len(arm)//2 - 1), max(0, len(arm)-3)]))
        for i in starts:
            em, en = arm[i], arm[i + 2]
            selected.append((arm_name, em, en))
    # Deduplicate while preserving order.
    seen, out = set(), []
    for item in selected:
        key = (item[1].index, item[2].index)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def block_relative_error(a, b):
    den = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / den) if den else float("nan")


def main():
    solver_path = Path(mom.__file__).resolve()
    before = sha256(solver_path)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = OUT_ROOT / f"same_arm_kernel_{stamp}"
    out.mkdir(parents=True, exist_ok=False)

    pair_rows, convergence_rows, system_rows = [], [], []
    summary = {
        "experiment": "same_arm_nonadjacent_kernel_convergence_audit",
        "timestamp": stamp,
        "solver_version": getattr(mom, "SOLVER_VERSION", "unknown"),
        "solver_sha256_before": before,
        "frequency_hz": FREQ_HZ,
        "geometry_mm": {"vertical": VERTICAL_MM, "horizontal": HORIZONTAL_MM},
        "radius_mm": RADIUS_MM,
        "quadrature": {"production_order": Q_PRODUCTION,
                       "independent_gl_order": GL_ORDER,
                       "composite_panels": list(COMPOSITE_PANELS)},
        "pec_image_in_full_system": PEC,
        "image_scalar_sign": IMAGE_SCALAR_SIGN,
        "kernel_modes": {
            "centerline": "production nonadjacent kernel, independently integrated",
            "radius_regularized": "diagnostic alternative only; not a proposed correction"
        },
        "limitations": [
            "Independent quadrature tests integration of the stated kernel, not physical validity.",
            "The radius-regularized alternative is diagnostic only and is not applied to production.",
            "Only representative same-arm nonadjacent pairs are sampled.",
            "PEC image formulation and equivalent-wire physical model remain independently unvalidated."
        ]
    }

    for h_mm in MESHES_MM:
        mesh = mom.build_mesh(
            vertical_length_mm=VERTICAL_MM,
            horizontal_length_mm=HORIZONTAL_MM,
            bend_angle_deg=BEND_DEG,
            segment_length_mm=h_mm,
            wire_radius_mm=RADIUS_MM,
        )
        Zbase = mom.assemble_galerkin_matrix(
            mesh, frequency_hz=FREQ_HZ, quadrature_order=Q_PRODUCTION,
            include_pec_image=PEC, image_scalar_sign=IMAGE_SCALAR_SIGN,
        )
        rhs = mom.delta_gap_excitation(mesh, voltage_V=VOLTAGE_V)
        Ibase = np.linalg.solve(Zbase, rhs)
        zbase = VOLTAGE_V / Ibase[mesh.feed_node]
        print(f"\nMESH {h_mm:.6f} mm | elements={len(mesh.elements)} "
              f"| baseline Zin={zbase.real:.9f}{zbase.imag:+.9f}j ohm")

        for arm_name, em, en in choose_pairs(mesh):
            gap_mm = pair_separation_mm(mesh, em, en)
            prod = production_pair_block(mesh, em, en)
            prev = None
            best = None
            for panels in COMPOSITE_PANELS:
                independent = pair_block(mesh, em, en, panels, "centerline")
                regularized = pair_block(mesh, em, en, panels, "radius_regularized")
                err_prod = block_relative_error(prod, independent)
                err_prev = (block_relative_error(independent, prev)
                            if prev is not None else float("nan"))
                convergence_rows.append({
                    "mesh_mm": h_mm, "arm": arm_name,
                    "element_m": em.index, "element_n": en.index,
                    "gap_mm": gap_mm, "panels_per_element": panels,
                    "gl_order": GL_ORDER,
                    "production_vs_independent_relative_error": err_prod,
                    "independent_vs_previous_relative_change": err_prev,
                    "centerline_block_frobenius_norm": float(np.linalg.norm(independent)),
                    "radius_regularized_block_frobenius_norm": float(np.linalg.norm(regularized)),
                    "centerline_vs_radius_regularized_relative_difference":
                        block_relative_error(independent, regularized),
                })
                best = independent
                prev = independent

            # Final high-panel comparison, with independent reverse ordering.
            high = pair_block(mesh, em, en, COMPOSITE_PANELS[-1], "centerline")
            high_rev = pair_block(mesh, en, em, COMPOSITE_PANELS[-1], "centerline")
            delta = high - prod
            delta_rev = high_rev - prod.T
            pair_rows.append({
                "mesh_mm": h_mm, "arm": arm_name,
                "element_m": em.index, "element_n": en.index,
                "gap_mm": gap_mm,
                "production_block_norm": float(np.linalg.norm(prod)),
                "independent_block_norm": float(np.linalg.norm(high)),
                "production_vs_independent_relative_error":
                    block_relative_error(prod, high),
                "reverse_transpose_consistency_error":
                    block_relative_error(high_rev, high.T),
                "regularized_vs_centerline_relative_difference":
                    block_relative_error(
                        pair_block(mesh, em, en, COMPOSITE_PANELS[-1],
                                   "radius_regularized"), high),
            })

            # Apply only this pair's direct-kernel quadrature correction to a
            # copied full matrix. Add reverse ordered pair as well.
            Ztest = Zbase.copy()
            nodes_m = (em.start_node, em.end_node)
            nodes_n = (en.start_node, en.end_node)
            for a, node_m in enumerate(nodes_m):
                if node_m >= mesh.open_end_node:
                    continue
                for b, node_n in enumerate(nodes_n):
                    if node_n >= mesh.open_end_node:
                        continue
                    Ztest[node_m, node_n] += delta[a, b]
                    Ztest[node_n, node_m] += delta_rev[b, a]
            Itest = np.linalg.solve(Ztest, rhs)
            ztest = VOLTAGE_V / Itest[mesh.feed_node]
            system_rows.append({
                "mesh_mm": h_mm, "arm": arm_name,
                "element_m": em.index, "element_n": en.index,
                "gap_mm": gap_mm,
                "baseline_zin_real_ohm": float(zbase.real),
                "baseline_zin_imag_ohm": float(zbase.imag),
                "corrected_zin_real_ohm": float(ztest.real),
                "corrected_zin_imag_ohm": float(ztest.imag),
                "relative_complex_zin_change": float(abs(ztest-zbase)/abs(zbase)),
                "condition_number_baseline": float(np.linalg.cond(Zbase)),
                "condition_number_pair_corrected": float(np.linalg.cond(Ztest)),
            })
            print(f"  {arm_name:10s} pair {em.index:3d}-{en.index:3d} "
                  f"gap={gap_mm:.4f} mm | block discrepancy="
                  f"{block_relative_error(prod, high):.3e} | "
                  f"single-pair dZ={abs(ztest-zbase)/abs(zbase):.3e}")

    after = sha256(solver_path)
    summary["solver_sha256_after"] = after
    summary["solver_unchanged"] = before == after
    summary["python_version"] = sys.version
    summary["platform"] = platform.platform()
    summary["mesh_cases_mm"] = list(MESHES_MM)
    summary["pair_count"] = len(pair_rows)
    summary["all_finite"] = bool(
        all(np.isfinite(float(row["production_vs_independent_relative_error"]))
            for row in pair_rows)
        and all(np.isfinite(float(row["relative_complex_zin_change"]))
                for row in system_rows)
    )

    write_csv(out / "same_arm_pair_summary.csv", pair_rows)
    write_csv(out / "same_arm_quadrature_convergence.csv", convergence_rows)
    write_csv(out / "single_pair_full_system_sensitivity.csv", system_rows)
    (out / "experiment_metadata.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print("\n" + "=" * 80)
    print("AUDIT COMPLETE")
    print("Solver unchanged:", summary["solver_unchanged"])
    print("Pair count:", summary["pair_count"])
    print("Saved:", out)
    print("Files: same_arm_pair_summary.csv, same_arm_quadrature_convergence.csv,")
    print("       single_pair_full_system_sensitivity.csv, experiment_metadata.json")


if __name__ == "__main__":
    main()
