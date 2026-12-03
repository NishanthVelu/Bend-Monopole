"""
Interaction-aware EFIE refinement audit.

Place at:
  experiments/frequency_dependent/run_interaction_aware_efie_audit.py

Run from repository root:
  python experiments/frequency_dependent/run_interaction_aware_efie_audit.py

This is a read-only diagnostic. It does not edit the production solver.
It compares uniform meshes at 1.25, 0.8333, 0.625 and 0.5 mm, counts
nonadjacent direct segment pairs by exact segment-to-segment distance,
audits PEC-image distances, and records matrix-category Frobenius norms.

It does not propose or apply a kernel correction. Distance thresholds are
diagnostic bins, not proof that a particular interaction is physically wrong.
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from physics.thin_wire_mpiemom import (
    build_mesh,
    assemble_galerkin_matrix_with_diagnostics,
    SOLVER_VERSION,
)

FREQUENCY_HZ = 1.0e9
VERTICAL_LENGTH_MM = 60.0
HORIZONTAL_LENGTH_MM = 25.0
BEND_ANGLE_DEG = 90.0
WIRE_RADIUS_MM = 1.0
QUADRATURE_ORDER = 32
INCLUDE_PEC_IMAGE = True
IMAGE_SCALAR_SIGN = -1.0

MESHES = [
    ("uniform_1p25mm", 1.25),
    ("uniform_0p8333mm", 60.0 / 72.0),
    ("uniform_0p625mm", 0.625),
    ("uniform_0p5mm", 0.5),
]
THRESHOLDS_MM = [0.25, 0.5, 1.0, 2.0]
PAIR_BLOCK = 128


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def segment_endpoints(mesh, element):
    a = mesh.nodes[element.start_node]
    b = mesh.nodes[element.end_node]
    p = np.array([a.x_m, a.y_m, a.z_m], dtype=float)
    q = np.array([b.x_m, b.y_m, b.z_m], dtype=float)
    return p, q


def point_segment_distance_sq(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 0:
        return float(np.dot(p - a, p - a))
    t = float(np.dot(p - a, ab) / denom)
    t = min(1.0, max(0.0, t))
    d = p - (a + t * ab)
    return float(np.dot(d, d))


def segment_segment_distance(a0, a1, b0, b1) -> float:
    """
    Exact closest distance between two finite 3-D line segments.

    Uses the standard clamped closest-points solution with explicit
    degenerate/parallel handling.
    """
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    aa = float(np.dot(u, u))
    bb = float(np.dot(u, v))
    cc = float(np.dot(v, v))
    dd = float(np.dot(u, w))
    ee = float(np.dot(v, w))
    tiny = 1e-30

    if aa <= tiny and cc <= tiny:
        return float(np.linalg.norm(a0 - b0))
    if aa <= tiny:
        return float(np.sqrt(point_segment_distance_sq(a0, b0, b1)))
    if cc <= tiny:
        return float(np.sqrt(point_segment_distance_sq(b0, a0, a1)))

    denom = aa * cc - bb * bb
    s_num, s_den = (0.0, denom)
    t_num, t_den = (0.0, denom)

    if denom < tiny:
        s_num, s_den = 0.0, 1.0
        t_num, t_den = ee, cc
    else:
        s_num = bb * ee - cc * dd
        t_num = aa * ee - bb * dd
        if s_num < 0.0:
            s_num, t_num, t_den = 0.0, ee, cc
        elif s_num > s_den:
            s_num, t_num, t_den = s_den, ee + bb, cc

    if t_num < 0.0:
        t_num = 0.0
        if -dd < 0.0:
            s_num, s_den = 0.0, 1.0
        elif -dd > aa:
            s_num, s_den = 1.0, 1.0
        else:
            s_num, s_den = -dd, aa
    elif t_num > t_den:
        t_num = t_den
        if (-dd + bb) < 0.0:
            s_num, s_den = 0.0, 1.0
        elif (-dd + bb) > aa:
            s_num, s_den = 1.0, 1.0
        else:
            s_num, s_den = (-dd + bb), aa

    sc = 0.0 if abs(s_num) < tiny else s_num / s_den
    tc = 0.0 if abs(t_num) < tiny else t_num / t_den
    delta = w + sc * u - tc * v
    return float(np.linalg.norm(delta))


def is_adjacent(e1, e2) -> bool:
    return len(
        {e1.start_node, e1.end_node}.intersection({e2.start_node, e2.end_node})
    ) == 1


def pair_geometry(mesh, e1, e2):
    a0, a1 = segment_endpoints(mesh, e1)
    b0, b1 = segment_endpoints(mesh, e2)
    direct_d = segment_segment_distance(a0, a1, b0, b1)

    # Reflect source segment across the PEC plane y=0.
    b0_img, b1_img = b0.copy(), b1.copy()
    b0_img[1] *= -1.0
    b1_img[1] *= -1.0
    image_d = segment_segment_distance(a0, a1, b0_img, b1_img)

    t1 = np.array([e1.tx, e1.ty, e1.tz])
    t2 = np.array([e2.tx, e2.ty, e2.tz])
    dot = abs(float(np.dot(t1, t2)))
    geom_class = "same_arm_parallel" if dot > 0.99 else "across_bend"
    return direct_d * 1e3, image_d * 1e3, geom_class


def count_bins(values: list[float]) -> dict:
    result = {}
    arr = np.asarray(values, dtype=float)
    for threshold in THRESHOLDS_MM:
        result[f"count_lt_{threshold:g}mm"] = int(np.count_nonzero(arr < threshold))
    result["minimum_distance_mm"] = float(np.min(arr)) if arr.size else None
    result["median_distance_mm"] = float(np.median(arr)) if arr.size else None
    result["pair_count"] = int(arr.size)
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    # Different diagnostic row types intentionally have different fields.
    # Build a stable union schema so geometry-count rows and matrix-norm rows
    # can coexist in the same CSV without raising DictWriter field errors.
    fieldnames = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=fieldnames, extrasaction="raise", restval=""
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    root = Path.cwd()
    solver_path = root / "physics" / "thin_wire_mpiemom.py"
    if not solver_path.is_file():
        raise FileNotFoundError(
            "Run this script from the repository root; expected " + str(solver_path)
        )

    out_root = (
        root / "experiments" / "frequency_dependent"
        / "interaction_aware_efie_audits"
    )
    out_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = out_root / f"interaction_aware_efie_{stamp}"
    out.mkdir(parents=False, exist_ok=False)

    hash_before = sha256_file(solver_path)
    pair_rows: list[dict] = []
    summary_rows: list[dict] = []
    category_rows: list[dict] = []
    pairwise_distance_rows: list[dict] = []

    print("=" * 100)
    print("INTERACTION-AWARE EFIE REFINEMENT AUDIT — READ ONLY")
    print("=" * 100)
    print(
        f"Frequency={FREQUENCY_HZ/1e9:.3f} GHz | Geometry={VERTICAL_LENGTH_MM:g}"
        f"+{HORIZONTAL_LENGTH_MM:g} mm | radius={WIRE_RADIUS_MM:g} mm "
        f"| Q{QUADRATURE_ORDER} | PEC={INCLUDE_PEC_IMAGE}"
    )
    print(f"Output: {out}")

    for mesh_name, step_mm in MESHES:
        mesh = build_mesh(
            vertical_length_mm=VERTICAL_LENGTH_MM,
            horizontal_length_mm=HORIZONTAL_LENGTH_MM,
            bend_angle_deg=BEND_ANGLE_DEG,
            segment_length_mm=step_mm,
            wire_radius_mm=WIRE_RADIUS_MM,
        )
        direct_nonadj = []
        image_nonadj = []
        by_geom_direct = {
            "same_arm_parallel": [],
            "across_bend": [],
        }
        by_geom_image = {
            "same_arm_parallel": [],
            "across_bend": [],
        }

        elements = mesh.elements
        for i, e1 in enumerate(elements):
            for j in range(i + 1, len(elements)):
                e2 = elements[j]
                if is_adjacent(e1, e2):
                    continue
                dd, di, geom_class = pair_geometry(mesh, e1, e2)
                direct_nonadj.append(dd)
                image_nonadj.append(di)
                by_geom_direct[geom_class].append(dd)
                by_geom_image[geom_class].append(di)

                # Store pair-level data only for distances near the radius;
                # avoids enormous CSVs while retaining the concerning pairs.
                if dd < 2.0 * WIRE_RADIUS_MM or di < 2.0 * WIRE_RADIUS_MM:
                    pairwise_distance_rows.append({
                        "mesh_case": mesh_name,
                        "element_i": e1.index,
                        "element_j": e2.index,
                        "element_i_length_mm": e1.length_m * 1e3,
                        "element_j_length_mm": e2.length_m * 1e3,
                        "geometry_class": geom_class,
                        "direct_minimum_distance_mm": dd,
                        "image_minimum_distance_mm": di,
                        "direct_distance_over_radius": dd / WIRE_RADIUS_MM,
                        "image_distance_over_radius": di / WIRE_RADIUS_MM,
                    })

        direct_bins = count_bins(direct_nonadj)
        image_bins = count_bins(image_nonadj)
        row = {
            "mesh_case": mesh_name,
            "target_step_mm": step_mm,
            "n_elements": mesh.n_elements,
            "n_nodes": mesh.n_nodes,
            "radius_mm": WIRE_RADIUS_MM,
        }
        row.update({f"direct_nonadj_{k}": v for k, v in direct_bins.items()})
        row.update({f"image_nonadj_{k}": v for k, v in image_bins.items()})
        summary_rows.append(row)

        for interaction_type, class_map in (
            ("direct_nonadjacent", by_geom_direct),
            ("image_nonadjacent", by_geom_image),
        ):
            for geom_class, distances in class_map.items():
                bins = count_bins(distances)
                category_rows.append({
                    "mesh_case": mesh_name,
                    "interaction_type": interaction_type,
                    "geometry_class": geom_class,
                    **bins,
                })

        print(
            f"{mesh_name:22s} elements={mesh.n_elements:3d} "
            f"direct nonadj <a={direct_bins['count_lt_1mm']:7d} "
            f"<a/2={direct_bins['count_lt_0.5mm']:7d} "
            f"min={direct_bins['minimum_distance_mm']:.6f} mm | "
            f"image nonadj <a={image_bins['count_lt_1mm']:7d} "
            f"<a/2={image_bins['count_lt_0.5mm']:7d} "
            f"min={image_bins['minimum_distance_mm']:.6f} mm"
        )

        # The solver's diagnostic assembler reports Frobenius norms of the
        # actual assembled direct/image topological categories. This is a
        # separate, more expensive assembly than the geometric distance scan.
        Zdiag, diag = assemble_galerkin_matrix_with_diagnostics(
            mesh,
            frequency_hz=FREQUENCY_HZ,
            quadrature_order=QUADRATURE_ORDER,
            include_pec_image=INCLUDE_PEC_IMAGE,
            image_scalar_sign=IMAGE_SCALAR_SIGN,
        )
        category_rows.append({
            "mesh_case": mesh_name,
            "interaction_type": "matrix_frobenius_norm",
            "geometry_class": "topological_categories",
            "direct_self_norm": float(diag.direct_self),
            "direct_adjacent_norm": float(diag.direct_adjacent),
            "direct_nonadjacent_norm": float(diag.direct_nonadjacent),
            "image_self_norm": float(diag.image_self),
            "image_adjacent_norm": float(diag.image_adjacent),
            "image_nonadjacent_norm": float(diag.image_nonadjacent),
            "total_direct_norm": float(diag.total_direct),
            "total_image_norm": float(diag.total_image),
            "total_matrix_norm": float(diag.total),
            "diagnostic_matrix_frobenius_norm": float(np.linalg.norm(Zdiag, ord="fro")),
        })

    hash_after = sha256_file(solver_path)
    metadata = {
        "experiment": "interaction_aware_efie_refinement_audit",
        "timestamp": stamp,
        "solver_version": SOLVER_VERSION,
        "solver_sha256_before": hash_before,
        "solver_sha256_after": hash_after,
        "solver_unchanged": hash_before == hash_after,
        "frequency_hz": FREQUENCY_HZ,
        "vertical_length_mm": VERTICAL_LENGTH_MM,
        "horizontal_length_mm": HORIZONTAL_LENGTH_MM,
        "bend_angle_deg": BEND_ANGLE_DEG,
        "wire_radius_mm": WIRE_RADIUS_MM,
        "quadrature_order": QUADRATURE_ORDER,
        "include_pec_image": INCLUDE_PEC_IMAGE,
        "image_scalar_sign": IMAGE_SCALAR_SIGN,
        "mesh_cases": MESHES,
        "distance_method": "analytic finite-segment to finite-segment minimum distance in 3D",
        "pair_counting": "unordered element pairs i<j; direct nonadjacent excludes topologically adjacent pairs; image distances use reflected source segments",
        "limitations": [
            "Distance bins are diagnostics, not proof of an incorrect kernel.",
            "Frobenius norms do not identify causal physical error.",
            "Matrix diagnostics use the solver's diagnostic assembly implementation.",
            "No kernel correction is applied.",
            "Thin-wire equivalent-radius model and PEC image formulation remain independently unvalidated.",
        ],
    }

    write_csv(out / "interaction_distance_summary.csv", summary_rows)
    write_csv(out / "interaction_distance_by_geometry.csv", category_rows)
    write_csv(out / "near_radius_element_pairs.csv", pairwise_distance_rows)
    (out / "experiment_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if not metadata["solver_unchanged"]:
        raise RuntimeError("Production solver hash changed during the audit.")

    print("\nSolver unchanged:", metadata["solver_unchanged"])
    print("Saved:", out)
    print("No production solver or existing project outputs were modified.")


if __name__ == "__main__":
    main()
