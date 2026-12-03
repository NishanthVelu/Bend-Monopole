"""
Finite-radius geometry-clearance and decoupled surface-quadrature audit.

Run from repository root:
python experiments/frequency_dependent/run_surface_geometry_and_quadrature_audit.py

Purpose:
  1. Reconstruct the 1 GHz, 60 mm + 25 mm, 90-degree bent-wire mesh.
  2. Audit selected nonadjacent near-radius pairs, especially (94,97).
  3. Test whether finite-radius cylindrical conductor volumes overlap.
  4. Decouple axial and azimuthal quadrature sweeps for pairs whose finite
     cylindrical surfaces are geometrically separated.
  5. Never treat an overlapping-cylinder surface integral as a valid reference.

This is a diagnostic geometry/quadrature audit, not a full-wave solver.
Production solver and geometry files are read-only and hash-checked.
A new timestamped output directory is created for every run.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physics.thin_wire_mpiemom import (  # noqa: E402
    C0, ETA0, build_mesh,
)

FREQ_HZ = 1.0e9
VERTICAL_MM = 60.0
HORIZONTAL_MM = 25.0
BEND_DEG = 90.0
WIRE_RADIUS_MM = 1.0
MESHES_MM = (0.8333333333333334, 0.625, 0.5)

# Explicitly audit the pair highlighted by the previous benchmark.
FOCUS_PAIRS = ((94, 97), (94, 96), (95, 97))
MAX_PAIRS_PER_CLASS = 4

# Decoupled sweeps: vary one integration dimension at a time.
AXIAL_SWEEP = (8, 12, 16, 20, 28, 36)
AZIMUTH_SWEEP = (8, 12, 16, 24, 32, 48)
FIXED_AXIAL_FOR_AZIMUTH = 24
FIXED_AZIMUTH_FOR_AXIAL = 32

# High-resolution deterministic surface sampling for clearance screening.
CLEARANCE_AXIAL_SAMPLES = 161
CLEARANCE_ANGLE_SAMPLES = 360

EPS = np.finfo(float).eps
OUT_ROOT = ROOT / "experiments" / "frequency_dependent" / "surface_geometry_quadrature_audits"
SOLVER_PATH = ROOT / "physics" / "thin_wire_mpiemom.py"
GEOMETRY_PATH = ROOT / "geometry" / "bend_monopole.py"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def xyz(node):
    return np.array([node.x_m, node.y_m, node.z_m], dtype=float)


def closest_segment_parameters(p1, q1, p2, q2):
    """Return finite-segment distance and closest normalized parameters s,t."""
    u, v, w = q1 - p1, q2 - p2, p1 - p2
    a, b, c = float(u @ u), float(u @ v), float(v @ v)
    d, e = float(u @ w), float(v @ w)
    small = 1e-30
    D = a * c - b * b
    sN, sD, tN, tD = D, D, D, D

    if D < small:
        sN, sD, tN, tD = 0.0, 1.0, e, c
    else:
        sN, tN = b * e - c * d, a * e - b * d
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

    s = 0.0 if abs(sN) < small else sN / sD
    t = 0.0 if abs(tN) < small else tN / tD
    return float(np.linalg.norm(w + s * u - t * v)), float(s), float(t)


def frame_for_element(mesh, element):
    tangent = np.array([element.tx, element.ty, element.tz], dtype=float)
    tangent /= np.linalg.norm(tangent)
    ref = np.array([0.0, 0.0, 1.0])
    if abs(float(tangent @ ref)) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(tangent, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(tangent, e1)
    e2 /= np.linalg.norm(e2)
    return tangent, e1, e2


def sampled_surface_clearance(mesh, em, en):
    """Approximate minimum distance between two finite cylindrical side surfaces."""
    p0, p1 = xyz(mesh.nodes[em.start_node]), xyz(mesh.nodes[em.end_node])
    q0, q1 = xyz(mesh.nodes[en.start_node]), xyz(mesh.nodes[en.end_node])
    _, e1m, e2m = frame_for_element(mesh, em)
    _, e1n, e2n = frame_for_element(mesh, en)
    u = np.linspace(0.0, 1.0, CLEARANCE_AXIAL_SAMPLES)
    theta = 2.0 * np.pi * np.arange(CLEARANCE_ANGLE_SAMPLES) / CLEARANCE_ANGLE_SAMPLES
    a = float(mesh.radius_m)

    Pline = p0[None, :] + u[:, None] * (p1 - p0)[None, :]
    Qline = q0[None, :] + u[:, None] * (q1 - q0)[None, :]
    rm = (np.cos(theta)[:, None] * e1m + np.sin(theta)[:, None] * e2m) * a
    rn = (np.cos(theta)[:, None] * e1n + np.sin(theta)[:, None] * e2n) * a
    P = Pline[None, :, :] + rm[:, None, :]
    Q = Qline[None, :, :] + rn[:, None, :]

    # Chunk over surface points to avoid allocating a very large 4-D tensor.
    Pflat, Qflat = P.reshape(-1, 3), Q.reshape(-1, 3)
    best = float("inf")
    chunk = 256
    for start in range(0, len(Pflat), chunk):
        block = Pflat[start:start + chunk]
        d2 = np.sum((block[:, None, :] - Qflat[None, :, :]) ** 2, axis=2)
        best = min(best, float(np.sqrt(np.min(d2))))
        if best <= 1e-10 * a:
            break
    return best


def gauss01(q):
    x, w = np.polynomial.legendre.leggauss(q)
    return 0.5 * (x + 1.0), 0.5 * w


def surface_block(mesh, em, en, q_axial, q_azimuth):
    """
    Reduced double circumferential average of free-space G over two cylindrical
    side surfaces. Valid only when the two cylindrical volumes are disjoint.
    """
    u, wu = gauss01(q_axial)
    theta = 2.0 * np.pi * np.arange(q_azimuth) / q_azimuth
    wtheta = np.full(q_azimuth, 1.0 / q_azimuth)
    p0, p1 = xyz(mesh.nodes[em.start_node]), xyz(mesh.nodes[em.end_node])
    q0, q1 = xyz(mesh.nodes[en.start_node]), xyz(mesh.nodes[en.end_node])
    tm, e1m, e2m = frame_for_element(mesh, em)
    tn, e1n, e2n = frame_for_element(mesh, en)
    a = float(mesh.radius_m)

    Pline = p0[None, :] + u[:, None] * (p1 - p0)[None, :]
    Qline = q0[None, :] + u[:, None] * (q1 - q0)[None, :]
    rm = (np.cos(theta)[:, None] * e1m + np.sin(theta)[:, None] * e2m) * a
    rn = (np.cos(theta)[:, None] * e1n + np.sin(theta)[:, None] * e2n) * a
    P = Pline[None, :, :] + rm[:, None, :]
    Q = Qline[None, :, :] + rn[:, None, :]

    k = 2.0 * np.pi * FREQ_HZ / C0
    bm, bn = (1.0-u, u), (1.0-u, u)
    dm = (-1.0/em.length_m, 1.0/em.length_m)
    dn = (-1.0/en.length_m, 1.0/en.length_m)
    wm, wn = wu * em.length_m, wu * en.length_m
    A = np.zeros((2, 2), dtype=complex)
    Phi = np.zeros((2, 2), dtype=complex)
    min_r = float("inf")

    for ia in range(q_azimuth):
        for ja in range(q_azimuth):
            R = np.linalg.norm(P[ia, :, None, :] - Q[ja, None, :, :], axis=2)
            min_r = min(min_r, float(np.min(R)))
            if min_r <= 1e-10 * a:
                raise ValueError("Surface quadrature encountered a singular/intersecting pair.")
            G = np.exp(-1j*k*R)/(4.0*np.pi*R)
            W = wm[:, None] * wn[None, :] * G * wtheta[ia] * wtheta[ja]
            intG = np.sum(W)
            for i in range(2):
                for j in range(2):
                    A[i,j] += float(tm @ tn) * np.sum(
                        W * bm[i][:,None] * bn[j][None,:]
                    )
                    Phi[i,j] += intG * dm[i] * dn[j]
    return 1j*k*ETA0*A - 1j*ETA0/k*Phi


def relative_matrix_change(a, b):
    return float(np.linalg.norm(a-b) / max(np.linalg.norm(b), EPS))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not SOLVER_PATH.exists() or not GEOMETRY_PATH.exists():
        raise FileNotFoundError("Run from the expected repository root.")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = OUT_ROOT / f"audit_{stamp}"
    suffix = 0
    while out.exists():
        suffix += 1
        out = OUT_ROOT / f"audit_{stamp}_{suffix:02d}"
    out.mkdir(parents=False, exist_ok=False)

    hashes_before = {
        "physics/thin_wire_mpiemom.py": sha256(SOLVER_PATH),
        "geometry/bend_monopole.py": sha256(GEOMETRY_PATH),
    }
    geometry_rows, quadrature_rows, entry_rows = [], [], []
    metadata = {
        "experiment": "finite_radius_geometry_clearance_and_decoupled_quadrature_audit_corrected",
        "timestamp": out.name,
        "frequency_hz": FREQ_HZ,
        "geometry_mm": {"vertical": VERTICAL_MM, "horizontal": HORIZONTAL_MM,
                        "bend_angle_deg": BEND_DEG},
        "wire_radius_mm": WIRE_RADIUS_MM,
        "meshes_mm": list(MESHES_MM),
        "focus_pairs": [list(x) for x in FOCUS_PAIRS],
        "axial_sweep": list(AXIAL_SWEEP),
        "azimuth_sweep": list(AZIMUTH_SWEEP),
        "fixed_axial_for_azimuth_sweep": FIXED_AXIAL_FOR_AZIMUTH,
        "fixed_azimuth_for_axial_sweep": FIXED_AZIMUTH_FOR_AXIAL,
        "clearance_sampling": {
            "axial_samples_per_segment": CLEARANCE_AXIAL_SAMPLES,
            "azimuth_samples": CLEARANCE_ANGLE_SAMPLES,
            "method": "161 axial samples and 360 azimuth samples per side surface; screening estimate, not certified global minimum; end caps excluded"
        },
        "physical_scope": [
            "The uniform-azimuth cylindrical side-surface model omits end caps and circumferential current variation.",
            "Centreline distance below 2a is not by itself a finite-segment cylinder-overlap test.",
            "Sampled side-surface clearance is a screening estimate, not a certified global minimum; end caps are excluded.",
            "Pairs flagged as touching by the surface screen are excluded; remaining pairs still need geometric validation.",
            "A continuous elbow/junction geometry is needed where finite-radius arms overlap.",
            "This audit does not modify or validate the production EFIE solver."
        ],
        "source_sha256_before": hashes_before,
        "python_version": sys.version,
        "platform": platform.platform(),
    }

    for h in MESHES_MM:
        mesh = build_mesh(
            vertical_length_mm=VERTICAL_MM,
            horizontal_length_mm=HORIZONTAL_MM,
            bend_angle_deg=BEND_DEG,
            segment_length_mm=h,
            wire_radius_mm=WIRE_RADIUS_MM,
        )
        elem_by_id = {e.index: e for e in mesh.elements}
        pairs = set(FOCUS_PAIRS)

        # Include nearest across-bend and same-arm candidates, deterministic.
        candidates = []
        for em in mesh.elements:
            for en in mesh.elements:
                if en.index <= em.index:
                    continue
                if {em.start_node, em.end_node} & {en.start_node, en.end_node}:
                    continue
                p0, p1 = xyz(mesh.nodes[em.start_node]), xyz(mesh.nodes[em.end_node])
                q0, q1 = xyz(mesh.nodes[en.start_node]), xyz(mesh.nodes[en.end_node])
                d, s, t = closest_segment_parameters(p0,p1,q0,q1)
                if d < mesh.radius_m:
                    td = float(np.dot([em.tx,em.ty,em.tz],[en.tx,en.ty,en.tz]))
                    cls = "same_arm" if abs(td) > 0.9 else "across_bend"
                    candidates.append((d, em.index, en.index, s, t, cls))
        for cls in ("same_arm", "across_bend"):
            group = sorted((x for x in candidates if x[5] == cls),
                           key=lambda x:(x[0],x[1],x[2]))
            for x in group[:MAX_PAIRS_PER_CLASS]:
                pairs.add((x[1],x[2]))

        for m,n in sorted(pairs):
            if m not in elem_by_id or n not in elem_by_id:
                continue
            em,en = elem_by_id[m],elem_by_id[n]
            p0,p1 = xyz(mesh.nodes[em.start_node]),xyz(mesh.nodes[em.end_node])
            q0,q1 = xyz(mesh.nodes[en.start_node]),xyz(mesh.nodes[en.end_node])
            d,s,t = closest_segment_parameters(p0,p1,q0,q1)
            dot = float(np.dot([em.tx,em.ty,em.tz],[en.tx,en.ty,en.tz]))
            cls = "same_arm" if abs(dot)>0.9 else "across_bend"
            a = float(mesh.radius_m)
            axis_distance_below_diameter = d < 2.0*a
            surface_clearance = sampled_surface_clearance(mesh,em,en)
            # Centreline distance alone is not a finite-cylinder overlap test.
            surface_touch_tolerance = 1e-5 * a
            surface_touch_screen = surface_clearance <= surface_touch_tolerance
            row = {
                "mesh_mm":h,"element_m":m,"element_n":n,"classification":cls,
                "axis_min_distance_mm":d*1000.0,
                "closest_parameter_m":s,"closest_parameter_n":t,
                "closest_points_interior":bool(1e-6<s<1-1e-6 and 1e-6<t<1-1e-6),
                "wire_radius_mm":a*1000.0,
                "axis_distance_over_2radius":d/(2*a),
                "axis_distance_below_diameter":bool(axis_distance_below_diameter),
                "surface_touch_tolerance_mm":surface_touch_tolerance*1000.0,
                "surface_touch_screen":bool(surface_touch_screen),
                "sampled_side_surface_clearance_mm":surface_clearance*1000.0,
                "surface_clearance_screen":(
                    "sampled_disjoint" if surface_clearance>1e-6*a else "sampled_touch_or_intersection"
                ),
                "quadrature_status":"skipped_surface_touch_screen" if surface_touch_screen else "eligible_screened_disjoint",
            }
            geometry_rows.append(row)

            # The surface integration is intentionally skipped when axis tubes
            # overlap: this is a geometry-model defect, not a quadrature target.
            if surface_touch_screen:
                continue

            # Axial sweep: vary q_axial with azimuth held fixed.
            axial_blocks = {}
            for qa in AXIAL_SWEEP:
                try:
                    B = surface_block(mesh,em,en,qa,FIXED_AZIMUTH_FOR_AXIAL)
                except ValueError as exc:
                    quadrature_rows.append({
                        "mesh_mm":h,"element_m":m,"element_n":n,
                        "classification":cls,"sweep":"axial",
                        "axial_order":qa,"azimuth_order":FIXED_AZIMUTH_FOR_AXIAL,
                        "status":"singular_or_intersecting","note":str(exc)
                    })
                    continue
                axial_blocks[qa]=B
                for i in range(2):
                    for j in range(2):
                        entry_rows.append({
                            "mesh_mm":h,"element_m":m,"element_n":n,
                            "classification":cls,"sweep":"axial",
                            "axial_order":qa,"azimuth_order":FIXED_AZIMUTH_FOR_AXIAL,
                            "row":i,"column":j,
                            "block_real":B[i,j].real,"block_imag":B[i,j].imag
                        })
            for qa in AXIAL_SWEEP:
                if qa in axial_blocks:
                    prev=[x for x in AXIAL_SWEEP if x<qa and x in axial_blocks]
                    change=None if not prev else relative_matrix_change(axial_blocks[qa],axial_blocks[prev[-1]])
                    quadrature_rows.append({
                        "mesh_mm":h,"element_m":m,"element_n":n,
                        "classification":cls,"sweep":"axial",
                        "axial_order":qa,"azimuth_order":FIXED_AZIMUTH_FOR_AXIAL,
                        "status":"computed","relative_change_vs_previous_order":change
                    })

            # Azimuth sweep: vary q_theta with axial held fixed.
            az_blocks = {}
            for qt in AZIMUTH_SWEEP:
                try:
                    B = surface_block(mesh,em,en,FIXED_AXIAL_FOR_AZIMUTH,qt)
                except ValueError as exc:
                    quadrature_rows.append({
                        "mesh_mm":h,"element_m":m,"element_n":n,
                        "classification":cls,"sweep":"azimuth",
                        "axial_order":FIXED_AXIAL_FOR_AZIMUTH,"azimuth_order":qt,
                        "status":"singular_or_intersecting","note":str(exc)
                    })
                    continue
                az_blocks[qt]=B
                for i in range(2):
                    for j in range(2):
                        entry_rows.append({
                            "mesh_mm":h,"element_m":m,"element_n":n,
                            "classification":cls,"sweep":"azimuth",
                            "axial_order":FIXED_AXIAL_FOR_AZIMUTH,"azimuth_order":qt,
                            "row":i,"column":j,
                            "block_real":B[i,j].real,"block_imag":B[i,j].imag
                        })
            for qt in AZIMUTH_SWEEP:
                if qt in az_blocks:
                    prev=[x for x in AZIMUTH_SWEEP if x<qt and x in az_blocks]
                    change=None if not prev else relative_matrix_change(az_blocks[qt],az_blocks[prev[-1]])
                    quadrature_rows.append({
                        "mesh_mm":h,"element_m":m,"element_n":n,
                        "classification":cls,"sweep":"azimuth",
                        "axial_order":FIXED_AXIAL_FOR_AZIMUTH,"azimuth_order":qt,
                        "status":"computed","relative_change_vs_previous_order":change
                    })

        print(f"MESH {h:.6f} mm | elements={mesh.n_elements} | "
              f"audited_pairs={sum(1 for r in geometry_rows if r['mesh_mm']==h)}")

    hashes_after = {
        "physics/thin_wire_mpiemom.py":sha256(SOLVER_PATH),
        "geometry/bend_monopole.py":sha256(GEOMETRY_PATH),
    }
    metadata["source_sha256_after"]=hashes_after
    metadata["solver_and_geometry_unchanged"]=hashes_before==hashes_after
    metadata["geometry_records"]=len(geometry_rows)
    metadata["quadrature_records"]=len(quadrature_rows)
    metadata["entry_records"]=len(entry_rows)
    metadata["axis_distance_below_diameter_count"]=sum(1 for r in geometry_rows if r["axis_distance_below_diameter"])
    metadata["surface_touch_screen_count"]=sum(1 for r in geometry_rows if r["surface_touch_screen"])
    metadata["eligible_surface_pair_count"]=sum(1 for r in geometry_rows if not r["surface_touch_screen"])

    (out/"experiment_metadata.json").write_text(
        json.dumps(metadata,indent=2,allow_nan=False),encoding="utf-8"
    )
    write_csv(out/"finite_radius_pair_clearance.csv",geometry_rows)
    write_csv(out/"decoupled_quadrature_convergence.csv",quadrature_rows)
    write_csv(out/"decoupled_quadrature_entries.csv",entry_rows)

    print("\nGEOMETRY AND QUADRATURE AUDIT COMPLETE")
    print(f"Solver and geometry unchanged: {metadata['solver_and_geometry_unchanged']}")
    print(f"Axis distance below diameter (not an overlap verdict): {metadata['axis_distance_below_diameter_count']}")
    print(f"Sampled surface-touch screens: {metadata['surface_touch_screen_count']}")
    print(f"Eligible pairs for surface quadrature: {metadata['eligible_surface_pair_count']}")
    print(f"Saved: {out}")
    print("Files: finite_radius_pair_clearance.csv, decoupled_quadrature_convergence.csv,")
    print("       decoupled_quadrature_entries.csv, experiment_metadata.json")


if __name__ == "__main__":
    main()
