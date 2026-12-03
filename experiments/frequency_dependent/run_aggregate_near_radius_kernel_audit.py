from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np

DRIVER = Path(__file__).resolve()
ROOT = DRIVER.parents[3]
sys.path.insert(0, str(ROOT))

import physics.thin_wire_mpiemom as mom  # noqa: E402

# Read-only diagnostic. No production source is modified.
FREQ_HZ = 1.0e9
VERTICAL_MM = 60.0
HORIZONTAL_MM = 25.0
BEND_DEG = 90.0
RADIUS_MM = 1.0
MESHES_MM = (0.8333333333333334, 0.625, 0.5)
Q = 32
PEC = True
IMAGE_SCALAR_SIGN = -1.0
VOLTAGE_V = 1.0 + 0.0j
OUT_ROOT = DRIVER.parent / "aggregate_near_radius_kernel_audits"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def xyz(mesh, node_index):
    p = mesh.nodes[node_index]
    return np.array([p.x_m, p.y_m, p.z_m], dtype=float)


def segment_distance(p1, q1, p2, q2):
    """Minimum distance between two finite 3-D line segments."""
    u = q1 - p1
    v = q2 - p2
    w = p1 - p2
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    D = a * c - b * b
    SMALL = 1.0e-30

    sN, sD = D, D
    tN, tD = D, D
    if D < SMALL:
        sN, sD = 0.0, 1.0
        tN, tD = e, c
    else:
        sN = b * e - c * d
        tN = a * e - b * d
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
        if (-d + b) < 0.0:
            sN = 0.0
        elif (-d + b) > a:
            sN = sD
        else:
            sN, sD = -d + b, a

    sc = 0.0 if abs(sN) < SMALL else sN / sD
    tc = 0.0 if abs(tN) < SMALL else tN / tD
    dp = w + sc * u - tc * v
    return float(np.linalg.norm(dp))


def pair_class(em, en):
    tm = np.array([em.tx, em.ty, em.tz], dtype=float)
    tn = np.array([en.tx, en.ty, en.tz], dtype=float)
    c = abs(float(np.dot(tm, tn)))
    if c > 0.999999:
        return "same_arm"
    if c < 1.0e-6:
        return "across_bend"
    return "other_orientation"


def pair_block(mesh, em, en, mode):
    """Integrate one ordered nonadjacent direct interaction with Q-point GL."""
    xm, wm, lm, rm, _ = mom.element_quadrature(mesh, em.index, Q)
    xn, wn, ln, rn, _ = mom.element_quadrature(mesh, en.index, Q)
    R = np.linalg.norm(xm[:, None, :] - xn[None, :, :], axis=2)
    if np.any(R <= 0.0):
        raise RuntimeError("Coincident quadrature points in nonadjacent pair.")
    if mode == "centerline":
        Rk = R
    elif mode == "radius_regularized":
        Rk = np.sqrt(R * R + mesh.radius_m * mesh.radius_m)
    else:
        raise ValueError(mode)
    k = mom.wavenumber(FREQ_HZ)
    G = np.exp(-1j * k * Rk) / (4.0 * np.pi * Rk)
    W = wm[:, None] * wn[None, :]
    tm = np.array([em.tx, em.ty, em.tz])
    tn = np.array([en.tx, en.ty, en.tz])
    tangent_dot = float(np.dot(tm, tn))
    dm = (-1.0 / em.length_m, +1.0 / em.length_m)
    dn = (-1.0 / en.length_m, +1.0 / en.length_m)
    obs = (lm, rm)
    src = (ln, rn)
    block = np.zeros((2, 2), dtype=complex)
    for a in range(2):
        for b in range(2):
            A = np.sum(W * obs[a][:, None] * src[b][None, :]
                       * tangent_dot * G)
            Phi = np.sum(W * dm[a] * dn[b] * G)
            block[a, b] = 1j*k*mom.ETA0*A - 1j*mom.ETA0/k*Phi
    return block


def apply_pair_delta(Z, mesh, em, en, delta_mn, delta_nm):
    nodes_m = (em.start_node, em.end_node)
    nodes_n = (en.start_node, en.end_node)
    for a, row_node in enumerate(nodes_m):
        if row_node >= mesh.open_end_node:
            continue
        for b, col_node in enumerate(nodes_n):
            if col_node < mesh.open_end_node:
                Z[row_node, col_node] += delta_mn[a, b]
    for a, row_node in enumerate(nodes_n):
        if row_node >= mesh.open_end_node:
            continue
        for b, col_node in enumerate(nodes_m):
            if col_node < mesh.open_end_node:
                Z[row_node, col_node] += delta_nm[a, b]


def solve_metrics(Z, rhs, mesh, baseline_I, baseline_Zin):
    I = np.linalg.solve(Z, rhs)
    Zin = VOLTAGE_V / I[mesh.feed_node]
    return {
        "zin_real_ohm": float(Zin.real),
        "zin_imag_ohm": float(Zin.imag),
        "relative_complex_zin_change": float(abs(Zin-baseline_Zin)/abs(baseline_Zin)),
        "relative_current_vector_change": float(
            np.linalg.norm(I-baseline_I)/np.linalg.norm(baseline_I)
        ),
        "condition_number": float(np.linalg.cond(Z)),
        "normalized_residual": float(
            np.linalg.norm(Z @ I-rhs) /
            max(np.linalg.norm(rhs), np.finfo(float).tiny)
        ),
        "finite_solution": bool(np.all(np.isfinite(I))),
    }


def main():
    solver_path = Path(mom.__file__).resolve()
    before = sha256(solver_path)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = OUT_ROOT / f"aggregate_near_radius_{stamp}"
    out.mkdir(parents=True, exist_ok=False)

    pair_rows, result_rows = [], []
    metadata = {
        "experiment": "aggregate_near_radius_kernel_audit",
        "timestamp": stamp,
        "solver_version": getattr(mom, "SOLVER_VERSION", "unknown"),
        "solver_sha256_before": before,
        "frequency_hz": FREQ_HZ,
        "geometry_mm": {"vertical": VERTICAL_MM, "horizontal": HORIZONTAL_MM},
        "wire_radius_mm": RADIUS_MM,
        "mesh_sizes_mm": list(MESHES_MM),
        "quadrature_order": Q,
        "pec_image": PEC,
        "image_scalar_sign": IMAGE_SCALAR_SIGN,
        "excitation": "production point-node delta-gap, 1 V peak phasor",
        "baseline": "production matrix, including PEC image; unchanged",
        "diagnostic": (
            "On copied full matrices only, replace selected direct nonadjacent "
            "centerline pair blocks with sqrt(R^2+a^2) radius-regularized blocks. "
            "PEC image blocks and all self/adjacent blocks remain unchanged."
        ),
        "limitations": [
            "Radius regularization is a sensitivity experiment, not a validated physical correction.",
            "The equivalent-radius thin-wire model is not a finite-width strip solver.",
            "No independent full-wave or measured reference is available in this audit.",
            "The experiment tests only direct nonadjacent pairs with centerline minimum distance below radius."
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
            mesh, frequency_hz=FREQ_HZ, quadrature_order=Q,
            include_pec_image=PEC, image_scalar_sign=IMAGE_SCALAR_SIGN,
        )
        rhs = mom.delta_gap_excitation(mesh, voltage_V=VOLTAGE_V)
        Ibase = np.linalg.solve(Zbase, rhs)
        Zin_base = VOLTAGE_V / Ibase[mesh.feed_node]
        cond_base = float(np.linalg.cond(Zbase))

        groups = {"same_arm": [], "across_bend": [], "all_near_radius": []}
        for em, en in combinations(mesh.elements, 2):
            if mom._is_adjacent(em, en):
                continue
            dist = segment_distance(
                xyz(mesh, em.start_node), xyz(mesh, em.end_node),
                xyz(mesh, en.start_node), xyz(mesh, en.end_node),
            )
            if dist >= mesh.radius_m:
                continue
            cls = pair_class(em, en)
            rec = (em, en, dist, cls)
            groups["all_near_radius"].append(rec)
            if cls in groups:
                groups[cls].append(rec)
            pair_rows.append({
                "mesh_mm": h_mm, "element_m": em.index, "element_n": en.index,
                "classification": cls, "minimum_centerline_distance_mm": dist*1000.0,
                "radius_mm": RADIUS_MM,
                "distance_over_radius": dist/mesh.radius_m,
            })

        print(f"\nMESH {h_mm:.6f} mm | elements={len(mesh.elements)} "
              f"| baseline Zin={Zin_base.real:.9f}{Zin_base.imag:+.9f}j "
              f"| cond={cond_base:.6g}")
        print("Near-radius pair counts:",
              {k: len(v) for k, v in groups.items()})

        deltas = {}
        for group_name, records in groups.items():
            Zdiag = Zbase.copy()
            aggregate_delta = np.zeros_like(Zbase)
            for em, en, dist, cls in records:
                prod_mn = pair_block(mesh, em, en, "centerline")
                alt_mn = pair_block(mesh, em, en, "radius_regularized")
                prod_nm = pair_block(mesh, en, em, "centerline")
                alt_nm = pair_block(mesh, en, em, "radius_regularized")
                dmn = alt_mn - prod_mn
                dnm = alt_nm - prod_nm
                apply_pair_delta(Zdiag, mesh, em, en, dmn, dnm)
                apply_pair_delta(aggregate_delta, mesh, em, en, dmn, dnm)
            metrics = solve_metrics(Zdiag, rhs, mesh, Ibase, Zin_base)
            delta_norm = float(np.linalg.norm(aggregate_delta, "fro"))
            base_norm = float(np.linalg.norm(Zbase, "fro"))
            row = {
                "mesh_mm": h_mm, "interaction_group": group_name,
                "pair_count": len(records),
                "baseline_zin_real_ohm": float(Zin_base.real),
                "baseline_zin_imag_ohm": float(Zin_base.imag),
                "baseline_condition_number": cond_base,
                "aggregate_delta_matrix_frobenius_norm": delta_norm,
                "aggregate_delta_over_baseline_matrix_norm": delta_norm/base_norm,
                **metrics,
            }
            result_rows.append(row)
            deltas[group_name] = Zdiag - Zbase
            print(f"  {group_name:16s} pairs={len(records):4d} "
                  f"| dZ={metrics['relative_complex_zin_change']:.6e} "
                  f"| dI={metrics['relative_current_vector_change']:.6e} "
                  f"| cond={metrics['condition_number']:.6g}")

        # Interaction between category corrections is non-additive through
        # the inverse system solve; combined is separately evaluated above.
        if len(groups["same_arm"]) and len(groups["across_bend"]):
            Zboth = Zbase + deltas["same_arm"] + deltas["across_bend"]
            metrics = solve_metrics(Zboth, rhs, mesh, Ibase, Zin_base)
            result_rows.append({
                "mesh_mm": h_mm, "interaction_group": "same_arm_plus_across_bend",
                "pair_count": len(groups["same_arm"])+len(groups["across_bend"]),
                "baseline_zin_real_ohm": float(Zin_base.real),
                "baseline_zin_imag_ohm": float(Zin_base.imag),
                "baseline_condition_number": cond_base,
                "aggregate_delta_matrix_frobenius_norm": float(
                    np.linalg.norm(Zboth-Zbase, "fro")),
                "aggregate_delta_over_baseline_matrix_norm": float(
                    np.linalg.norm(Zboth-Zbase, "fro")/np.linalg.norm(Zbase, "fro")),
                **metrics,
            })

    after = sha256(solver_path)
    metadata["solver_sha256_after"] = after
    metadata["solver_unchanged"] = before == after
    metadata["python_version"] = sys.version
    metadata["platform"] = platform.platform()
    metadata["pair_count_total"] = len(pair_rows)
    metadata["all_results_finite"] = all(
        r.get("finite_solution", True) and
        np.isfinite(r.get("relative_complex_zin_change", 0.0)) and
        np.isfinite(r.get("relative_current_vector_change", 0.0))
        for r in result_rows
    )

    write_csv(out / "near_radius_pair_inventory.csv", pair_rows)
    write_csv(out / "aggregate_kernel_sensitivity.csv", result_rows)
    (out / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
    )
    print("\n" + "="*80)
    print("AGGREGATE AUDIT COMPLETE")
    print("Solver unchanged:", metadata["solver_unchanged"])
    print("Total near-radius pairs:", len(pair_rows))
    print("Saved:", out)
    print("Files: near_radius_pair_inventory.csv, aggregate_kernel_sensitivity.csv,")
    print("       experiment_metadata.json")


if __name__ == "__main__":
    main()
