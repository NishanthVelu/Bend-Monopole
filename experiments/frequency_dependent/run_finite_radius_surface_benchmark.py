"""
Independent finite-radius cylindrical-surface interaction benchmark.

Run from repository root:
python experiments/frequency_dependent/run_finite_radius_surface_benchmark.py

This is a diagnostic reduced-kernel benchmark, NOT a full-wave cylindrical-wire
surface-current solver. It compares:
  (1) centreline Green kernel,
  (2) effective-radius Green kernel,
  (3) double circumferentially averaged cylindrical-surface Green kernel.

Production EFIE and geometry source files are read-only and hash-checked.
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
    C0, ETA0, assemble_galerkin_matrix, build_mesh, delta_gap_excitation,
)

FREQ_HZ = 1.0e9
VERTICAL_MM = 60.0
HORIZONTAL_MM = 25.0
BEND_DEG = 90.0
WIRE_RADIUS_MM = 1.0
MESHES_MM = (0.8333333333333334, 0.625, 0.5)

# Keep this benchmark tractable and transparent. Pair selection is deterministic.
MAX_PAIRS_PER_CLASS = 6
AXIAL_ORDERS = (12, 20, 28)
AZIMUTH_ORDERS = (8, 12, 16)

PEC_IMAGE = True
IMAGE_SCALAR_SIGN = -1.0
VOLTAGE_V = 1.0 + 0.0j
EPS = np.finfo(float).eps

OUT_ROOT = ROOT / "experiments" / "frequency_dependent" / "finite_radius_surface_benchmarks"
SOLVER_PATH = ROOT / "physics" / "thin_wire_mpiemom.py"
GEOMETRY_PATH = ROOT / "geometry" / "bend_monopole.py"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gauss01(q: int):
    x, w = np.polynomial.legendre.leggauss(q)
    return 0.5 * (x + 1.0), 0.5 * w


def xyz(node):
    return np.array([node.x_m, node.y_m, node.z_m], dtype=float)


def segment_distance(p1, q1, p2, q2):
    """Robust closest distance between two finite 3-D segments."""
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

    sc = 0.0 if abs(sN) < small else sN / sD
    tc = 0.0 if abs(tN) < small else tN / tD
    return float(np.linalg.norm(w + sc * u - tc * v))


def frame_for_element(mesh, element):
    """Deterministic orthonormal frame normal to the element tangent."""
    t = np.array([element.tx, element.ty, element.tz], dtype=float)
    t /= np.linalg.norm(t)
    ref = np.array([0.0, 0.0, 1.0])
    if abs(float(t @ ref)) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(t, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(t, e1)
    e2 /= np.linalg.norm(e2)
    return t, e1, e2


def surface_averaged_block(mesh, em, en, q_axial: int, q_azimuth: int):
    """
    Double circumferential average of the 3-D free-space Green function
    over two finite cylindrical side surfaces, with linear axial basis tests.

    The returned 2x2 block retains the reduced EFIE A/Phi structure:
      A: (t_m . t_n) * integral G f_i(s) f_j(s') dS averages
      Phi: integral G f'_i(s) f'_j(s') dS averages

    Surface averages are normalized by each circumference (dtheta/2pi).
    This is not a complete cylindrical PEC EFIE; it assumes uniform azimuthal
    current and does not solve for circumferential surface-current variation.
    """
    u, wu = gauss01(q_axial)
    theta = 2.0 * np.pi * np.arange(q_azimuth, dtype=float) / q_azimuth
    wt = np.full(q_azimuth, 1.0 / q_azimuth)

    p0, p1 = xyz(mesh.nodes[em.start_node]), xyz(mesh.nodes[em.end_node])
    q0, q1 = xyz(mesh.nodes[en.start_node]), xyz(mesh.nodes[en.end_node])
    tm, e1m, e2m = frame_for_element(mesh, em)
    tn, e1n, e2n = frame_for_element(mesh, en)
    a = float(mesh.radius_m)

    Pline = p0[None, :] + u[:, None] * (p1 - p0)[None, :]
    Qline = q0[None, :] + u[:, None] * (q1 - q0)[None, :]
    radial_m = (np.cos(theta)[:, None] * e1m[None, :] +
                np.sin(theta)[:, None] * e2m[None, :]) * a
    radial_n = (np.cos(theta)[:, None] * e1n[None, :] +
                np.sin(theta)[:, None] * e2n[None, :]) * a

    P = Pline[None, :, :] + radial_m[:, None, :]
    Q = Qline[None, :, :] + radial_n[:, None, :]

    k = 2.0 * np.pi * FREQ_HZ / C0
    A = np.zeros((2, 2), dtype=complex)
    Phi = np.zeros((2, 2), dtype=complex)
    bm = (1.0 - u, u)
    bn = (1.0 - u, u)
    dm = (-1.0 / em.length_m, 1.0 / em.length_m)
    dn = (-1.0 / en.length_m, 1.0 / en.length_m)
    axial_wm = wu * em.length_m
    axial_wn = wu * en.length_m

    # Accumulate each angular pair separately to limit peak memory.
    for im in range(q_azimuth):
        for jn in range(q_azimuth):
            Rvec = P[im, :, None, :] - Q[jn, None, :, :]
            R = np.linalg.norm(Rvec, axis=2)
            if np.any(R <= 1e-14 * a):
                raise ValueError(
                    "Cylindrical side surfaces intersect or nearly touch for "
                    f"elements {em.index},{en.index}; singular treatment required."
                )
            G = np.exp(-1j * k * R) / (4.0 * np.pi * R)
            W = (axial_wm[:, None] * axial_wn[None, :] *
                 G * wt[im] * wt[jn])
            int_G = np.sum(W)
            for i in range(2):
                for j in range(2):
                    A[i, j] += float(tm @ tn) * np.sum(
                        W * bm[i][:, None] * bn[j][None, :]
                    )
                    Phi[i, j] += int_G * dm[i] * dn[j]

    return 1j * k * ETA0 * A - 1j * ETA0 / k * Phi


def line_block(mesh, em, en, q: int, radius_mode: str):
    """Independent centreline or effective-radius line-kernel block."""
    u, w = gauss01(q)
    p0, p1 = xyz(mesh.nodes[em.start_node]), xyz(mesh.nodes[em.end_node])
    q0, q1 = xyz(mesh.nodes[en.start_node]), xyz(mesh.nodes[en.end_node])
    P = p0[None, :] + u[:, None] * (p1 - p0)[None, :]
    Q = q0[None, :] + u[:, None] * (q1 - q0)[None, :]
    R = np.linalg.norm(P[:, None, :] - Q[None, :, :], axis=2)
    if radius_mode == "effective_radius":
        R = np.sqrt(R * R + mesh.radius_m * mesh.radius_m)
    if np.any(R <= 0.0):
        raise ValueError("Nonpositive centreline separation.")
    k = 2.0 * np.pi * FREQ_HZ / C0
    G = np.exp(-1j * k * R) / (4.0 * np.pi * R)
    W = (w[:, None] * em.length_m) * (w[None, :] * en.length_m) * G
    bm, bn = (1.0 - u, u), (1.0 - u, u)
    dm = (-1.0 / em.length_m, 1.0 / em.length_m)
    dn = (-1.0 / en.length_m, 1.0 / en.length_m)
    tm = np.array([em.tx, em.ty, em.tz], dtype=float)
    tn = np.array([en.tx, en.ty, en.tz], dtype=float)
    A = np.empty((2, 2), dtype=complex)
    Phi = np.empty((2, 2), dtype=complex)
    int_G = np.sum(W)
    for i in range(2):
        for j in range(2):
            A[i, j] = float(tm @ tn) * np.sum(
                W * bm[i][:, None] * bn[j][None, :]
            )
            Phi[i, j] = int_G * dm[i] * dn[j]
    return 1j * k * ETA0 * A - 1j * ETA0 / k * Phi


def add_block(Z, mesh, em, en, block):
    nm = (em.start_node, em.end_node)
    nn = (en.start_node, en.end_node)
    for i, ni in enumerate(nm):
        if ni >= mesh.open_end_node:
            continue
        for j, nj in enumerate(nn):
            if nj >= mesh.open_end_node:
                continue
            Z[ni, nj] += block[i, j]


def solve_metrics(Z, V):
    I = np.linalg.solve(Z, V)
    residual = float(np.linalg.norm(Z @ I - V) / max(np.linalg.norm(V), EPS))
    zin = complex(V[0] / I[0])
    return I, zin, float(np.linalg.cond(Z)), residual


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    if not SOLVER_PATH.exists() or not GEOMETRY_PATH.exists():
        raise FileNotFoundError("Run from the expected repository root.")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = OUT_ROOT / f"benchmark_{stamp}"
    suffix = 0
    while out.exists():
        suffix += 1
        out = OUT_ROOT / f"benchmark_{stamp}_{suffix:02d}"
    out.mkdir(parents=False, exist_ok=False)

    hashes_before = {
        "physics/thin_wire_mpiemom.py": sha256(SOLVER_PATH),
        "geometry/bend_monopole.py": sha256(GEOMETRY_PATH),
    }
    pair_rows, convergence_rows, system_rows = [], [], []
    metadata = {
        "experiment": "independent_finite_radius_cylindrical_surface_interaction_benchmark",
        "timestamp": out.name,
        "frequency_hz": FREQ_HZ,
        "geometry_mm": {"vertical": VERTICAL_MM, "horizontal": HORIZONTAL_MM,
                        "bend_angle_deg": BEND_DEG},
        "wire_radius_mm": WIRE_RADIUS_MM,
        "meshes_mm": list(MESHES_MM),
        "axial_quadrature_orders": list(AXIAL_ORDERS),
        "azimuthal_quadrature_orders": list(AZIMUTH_ORDERS),
        "max_pairs_per_class_per_mesh": MAX_PAIRS_PER_CLASS,
        "pair_selection": "near-radius nonadjacent pairs, deterministic first six per class after distance sort",
        "models": [
            "centreline line-kernel",
            "effective-radius line-kernel sqrt(R^2+a^2)",
            "double circumferentially averaged finite cylindrical side-surface kernel",
        ],
        "surface_model_assumptions": [
            "uniform azimuthal current around each cylindrical side surface",
            "linear axial basis functions retained",
            "no end-cap surface currents",
            "no unknown circumferential current variation",
            "PEC image and all non-selected matrix interactions remain unchanged in counterfactual systems",
        ],
        "important_scope": "reduced finite-radius surface-averaged kernel benchmark; not a full-wave cylindrical PEC EFIE solution or physical validation",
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
        Zbase = assemble_galerkin_matrix(
            mesh, frequency_hz=FREQ_HZ, quadrature_order=32,
            include_pec_image=PEC_IMAGE,
            image_scalar_sign=IMAGE_SCALAR_SIGN,
        )
        V = delta_gap_excitation(mesh, voltage_V=VOLTAGE_V)
        Ibase, Zin_base, cond_base, resid_base = solve_metrics(Zbase, V)

        candidates = []
        for em in mesh.elements:
            for en in mesh.elements:
                if en.index <= em.index:
                    continue
                if {em.start_node, em.end_node} & {en.start_node, en.end_node}:
                    continue
                p0, p1 = xyz(mesh.nodes[em.start_node]), xyz(mesh.nodes[em.end_node])
                q0, q1 = xyz(mesh.nodes[en.start_node]), xyz(mesh.nodes[en.end_node])
                d = segment_distance(p0, p1, q0, q1)
                if d >= mesh.radius_m:
                    continue
                dot = float(np.dot([em.tx, em.ty, em.tz],
                                   [en.tx, en.ty, en.tz]))
                cls = "same_arm" if abs(dot) > 0.9 else "across_bend"
                candidates.append((d, em, en, cls))

        selected = []
        for cls in ("same_arm", "across_bend"):
            group = sorted((x for x in candidates if x[3] == cls),
                           key=lambda x: (x[0], x[1].index, x[2].index))
            selected.extend(group[:MAX_PAIRS_PER_CLASS])

        # Each angular/axial configuration produces one independent surface block.
        for d, em, en, cls in selected:
            previous = None
            for qa, qtheta in zip(AXIAL_ORDERS, AZIMUTH_ORDERS):
                try:
                    surf = surface_averaged_block(mesh, em, en, qa, qtheta)
                except ValueError as exc:
                    pair_rows.append({
                        "mesh_mm": h, "element_m": em.index, "element_n": en.index,
                        "classification": cls, "distance_mm": d * 1000.0,
                        "axial_order": qa, "azimuth_order": qtheta,
                        "status": "surface_singular_or_intersecting",
                        "note": str(exc),
                    })
                    previous = None
                    break

                center = line_block(mesh, em, en, max(qa, 32), "centerline")
                effrad = line_block(mesh, em, en, max(qa, 32), "effective_radius")
                row = {
                    "mesh_mm": h, "element_m": em.index, "element_n": en.index,
                    "classification": cls, "distance_mm": d * 1000.0,
                    "axial_order": qa, "azimuth_order": qtheta,
                    "status": "computed",
                    "surface_block_norm": float(np.linalg.norm(surf)),
                    "centerline_block_norm": float(np.linalg.norm(center)),
                    "effective_radius_block_norm": float(np.linalg.norm(effrad)),
                    "surface_vs_centerline_relative_frobenius": float(
                        np.linalg.norm(surf-center) / max(np.linalg.norm(surf), EPS)),
                    "surface_vs_effective_radius_relative_frobenius": float(
                        np.linalg.norm(surf-effrad) / max(np.linalg.norm(surf), EPS)),
                }
                if previous is not None:
                    row["surface_change_vs_previous_configuration"] = float(
                        np.linalg.norm(surf-previous) / max(np.linalg.norm(surf), EPS)
                    )
                else:
                    row["surface_change_vs_previous_configuration"] = None
                pair_rows.append(row)

                for i in range(2):
                    for j in range(2):
                        convergence_rows.append({
                            "mesh_mm": h, "element_m": em.index, "element_n": en.index,
                            "classification": cls, "axial_order": qa,
                            "azimuth_order": qtheta, "row": i, "column": j,
                            "surface_real": surf[i, j].real,
                            "surface_imag": surf[i, j].imag,
                            "centerline_real": center[i, j].real,
                            "centerline_imag": center[i, j].imag,
                            "effective_radius_real": effrad[i, j].real,
                            "effective_radius_imag": effrad[i, j].imag,
                        })
                previous = surf

        # Assemble a sparse, explicitly labelled counterfactual using only
        # successfully computed highest-resolution selected pair blocks.
        delta_surface = np.zeros_like(Zbase)
        delta_center = np.zeros_like(Zbase)
        delta_effrad = np.zeros_like(Zbase)
        for d, em, en, cls in selected:
            try:
                surf = surface_averaged_block(
                    mesh, em, en, AXIAL_ORDERS[-1], AZIMUTH_ORDERS[-1]
                )
            except ValueError:
                continue
            center = line_block(mesh, em, en, 32, "centerline")
            effrad = line_block(mesh, em, en, 32, "effective_radius")
            ds = surf - center
            de = effrad - center
            add_block(delta_surface, mesh, em, en, ds)
            add_block(delta_surface, mesh, en, em, ds.T)
            add_block(delta_center, mesh, em, en, np.zeros_like(ds))
            add_block(delta_effrad, mesh, em, en, de)
            add_block(delta_effrad, mesh, en, em, de.T)

        for name, delta in (
            ("selected_pairs_surface_average_vs_production_centreline", delta_surface),
            ("selected_pairs_effective_radius_vs_production_centreline", delta_effrad),
        ):
            I, zin, cond, residual = solve_metrics(Zbase + delta, V)
            system_rows.append({
                "mesh_mm": h, "scenario": name,
                "selected_pairs_requested": len(selected),
                "baseline_zin_real_ohm": Zin_base.real,
                "baseline_zin_imag_ohm": Zin_base.imag,
                "scenario_zin_real_ohm": zin.real,
                "scenario_zin_imag_ohm": zin.imag,
                "relative_complex_zin_change": float(
                    abs(zin-Zin_base)/max(abs(Zin_base), EPS)),
                "relative_current_vector_change": float(
                    np.linalg.norm(I-Ibase)/max(np.linalg.norm(Ibase), EPS)),
                "baseline_condition_number": cond_base,
                "scenario_condition_number": cond,
                "baseline_residual": resid_base,
                "scenario_residual": residual,
                "delta_over_baseline_matrix_frobenius": float(
                    np.linalg.norm(delta, "fro")/max(np.linalg.norm(Zbase, "fro"), EPS)),
                "scope_warning": "sparse selected-pair counterfactual; not a full finite-radius model",
            })

        print(f"MESH {h:.6f} mm | elements={mesh.n_elements} | "
              f"candidate_pairs={len(candidates)} | selected_pairs={len(selected)} | "
              f"baseline Zin={Zin_base.real:.8f}{Zin_base.imag:+.8f}j")

    hashes_after = {
        "physics/thin_wire_mpiemom.py": sha256(SOLVER_PATH),
        "geometry/bend_monopole.py": sha256(GEOMETRY_PATH),
    }
    metadata["source_sha256_after"] = hashes_after
    metadata["solver_and_geometry_unchanged"] = hashes_before == hashes_after
    metadata["pair_records"] = len(pair_rows)
    metadata["entry_records"] = len(convergence_rows)
    metadata["system_records"] = len(system_rows)
    metadata["all_source_files_unchanged"] = hashes_before == hashes_after
    (out / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
    )
    write_csv(out / "surface_pair_comparison.csv", pair_rows)
    write_csv(out / "surface_entry_values.csv", convergence_rows)
    write_csv(out / "sparse_system_sensitivity.csv", system_rows)

    print("\nFINITE-RADIUS SURFACE BENCHMARK COMPLETE")
    print(f"Solver and geometry unchanged: {metadata['solver_and_geometry_unchanged']}")
    print(f"Saved: {out}")
    print("Files: surface_pair_comparison.csv, surface_entry_values.csv,")
    print("       sparse_system_sensitivity.csv, experiment_metadata.json")


if __name__ == "__main__":
    main()
