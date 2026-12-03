#!/usr/bin/env python3
"""
Full direct nonadjacent EFIE interaction quadrature audit.

Audits every ordered nonadjacent element pair for:
  V=60 mm, H=15/30 mm
  maximum segment lengths 0.625/1.25 mm
Compares the production ordinary Gauss-Legendre rule (Q64) against
independent composite Gauss-Legendre rules (2x8 and 4x8 points/element).

This is a numerical integration audit only. It does NOT validate the full
EFIE, PEC image terms, self/adjacent terms, or physical antenna accuracy.
It never edits the production solver.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOLVER_PATH = ROOT / "physics" / "thin_wire_mpiemom.py"
EXPECTED_SHA256 = "cb6818e5680b7ec06ec92d0d853c9032f8a75e96408dc7883ca61c4b79cc2701"
OUT_ROOT = ROOT / "experiments" / "frequency_dependent"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def composite_rule(order: int, panels: int):
    xg, wg = np.polynomial.legendre.leggauss(order)
    xs, ws = [], []
    for p in range(panels):
        lo, hi = p / panels, (p + 1) / panels
        xs.append(lo + (xg + 1.0) * (hi - lo) / 2.0)
        ws.append(wg * (hi - lo) / 2.0)
    return np.concatenate(xs), np.concatenate(ws)


def element_rule(mesh, element, order: int, panels: int | None):
    if panels is None:
        from physics.thin_wire_mpiemom import element_quadrature
        return element_quadrature(mesh, element.index, order)
    u, wu = composite_rule(order, panels)
    n0, n1 = mesh.nodes[element.start_node], mesh.nodes[element.end_node]
    p0 = np.array([n0.x_m, n0.y_m, n0.z_m], dtype=float)
    p1 = np.array([n1.x_m, n1.y_m, n1.z_m], dtype=float)
    points = p0[None, :] + u[:, None] * (p1 - p0)[None, :]
    weights = wu * element.length_m
    return points, weights, 1.0 - u, u, u * element.length_m


def pair_block(mesh, em, en, qobs, qsrc, frequency_hz, eta, k):
    """Exact direct NONADJACENT 2x2 block under supplied tensor quadrature."""
    xm, wm, bm0, bm1, _ = qobs
    xn, wn, bn0, bn1, _ = qsrc
    delta = xm[:, None, :] - xn[None, :, :]
    R = np.linalg.norm(delta, axis=2)
    if np.any(R <= 0.0):
        raise RuntimeError("Zero centreline distance found in a supposedly nonadjacent pair.")
    G = np.exp(-1j * k * R) / (4.0 * np.pi * R)
    W = wm[:, None] * wn[None, :]
    bm = np.column_stack((bm0, bm1))
    bn = np.column_stack((bn0, bn1))
    tangent_dot = float(np.dot(
        np.array([em.tx, em.ty, em.tz]),
        np.array([en.tx, en.ty, en.tz])
    ))
    dpm = np.array([-1.0 / em.length_m, 1.0 / em.length_m])
    dpn = np.array([-1.0 / en.length_m, 1.0 / en.length_m])
    A = np.empty((2, 2), dtype=complex)
    Phi = np.empty((2, 2), dtype=complex)
    for a in range(2):
        for b in range(2):
            A[a, b] = np.sum(W * bm[:, a, None] * bn[None, :, b] * tangent_dot * G)
            Phi[a, b] = np.sum(W * dpm[a] * dpn[b] * G)
    return 1j * k * eta * A - 1j * eta / k * Phi


def scatter_block(Z, em, en, block, open_end):
    rows = [em.start_node, em.end_node]
    cols = [en.start_node, en.end_node]
    for a, r in enumerate(rows):
        if r >= open_end:
            continue
        for b, c in enumerate(cols):
            if c < open_end:
                Z[r, c] += block[a, b]


def is_adjacent(em, en):
    return bool({em.start_node, em.end_node} & {en.start_node, en.end_node})


def run_case(api, vertical, horizontal, segment, frequency, order, panels_list, outdir):
    build_mesh = api["build_mesh"]
    mesh = build_mesh(
        vertical_length_mm=vertical,
        horizontal_length_mm=horizontal,
        bend_angle_deg=90.0,
        segment_length_mm=segment,
        wire_radius_mm=1.0,
    )
    elements = list(mesh.elements)
    n = int(mesh.open_end_node)
    eta = float(api["ETA0"])
    k = float(api["wavenumber"](frequency))
    qprod = [element_rule(mesh, e, order, None) for e in elements]
    qcomp = {
        p: [element_rule(mesh, e, 8, p) for e in elements]
        for p in panels_list
    }
    mats = {"production_q": np.zeros((n, n), complex)}
    mats.update({f"composite_{p}x8": np.zeros((n, n), complex) for p in panels_list})
    pair_rows = []
    total_pairs = 0
    start = time.time()

    for em in elements:
        for en in elements:
            if em.index == en.index or is_adjacent(em, en):
                continue
            total_pairs += 1
            bp = pair_block(mesh, em, en, qprod[em.index], qprod[en.index], frequency, eta, k)
            scatter_block(mats["production_q"], em, en, bp, n)
            norms = {"production_block_fro": float(np.linalg.norm(bp))}
            row = {
                "element_i": em.index, "element_j": en.index,
                "start_node_distance_mm": float(np.linalg.norm(
                    np.array([mesh.nodes[em.start_node].x_m, mesh.nodes[em.start_node].y_m, mesh.nodes[em.start_node].z_m]) -
                    np.array([mesh.nodes[en.start_node].x_m, mesh.nodes[en.start_node].y_m, mesh.nodes[en.start_node].z_m])
                ) * 1000.0),
            }
            for p in panels_list:
                name = f"composite_{p}x8"
                bc = pair_block(mesh, em, en, qcomp[p][em.index], qcomp[p][en.index], frequency, eta, k)
                scatter_block(mats[name], em, en, bc, n)
                diff = float(np.linalg.norm(bp - bc))
                denom = max(float(np.linalg.norm(bc)), 1e-300)
                row[f"relative_block_error_vs_{name}"] = diff / denom
                norms[name] = float(np.linalg.norm(bc))
            row.update(norms)
            pair_rows.append(row)
            if total_pairs % 2000 == 0:
                print(f"  {vertical:g}/{horizontal:g} mm, {segment:g} mm: {total_pairs:,} ordered pairs", flush=True)

    ref_name = f"composite_{max(panels_list)}x8"
    ref = mats[ref_name]
    summary = {
        "vertical_mm": vertical, "horizontal_mm": horizontal,
        "segment_length_mm": segment, "frequency_hz": frequency,
        "element_count": len(elements), "ordered_nonadjacent_pair_count": total_pairs,
        "unknown_count": n, "production_quadrature_order": order,
        "composite_panels_per_element": panels_list,
        "reference_matrix": ref_name,
        "relative_frobenius_matrix_error_production_vs_reference":
            float(np.linalg.norm(mats["production_q"] - ref) / max(np.linalg.norm(ref), 1e-300)),
        "matrix_norm_production": float(np.linalg.norm(mats["production_q"])),
        "matrix_norm_reference": float(np.linalg.norm(ref)),
        "max_pair_relative_error_production_vs_reference":
            float(max(r[f"relative_block_error_vs_{ref_name}"] for r in pair_rows)),
        "p95_pair_relative_error_production_vs_reference":
            float(np.percentile([r[f"relative_block_error_vs_{ref_name}"] for r in pair_rows], 95)),
        "elapsed_seconds": time.time() - start,
        "scope": "all ordered direct nonadjacent element pairs; no PEC image, no self/adjacent terms; numerical quadrature audit only",
    }
    stem = f"V{vertical:g}_H{horizontal:g}_M{segment:g}".replace(".", "p")
    with (outdir / f"pair_errors_{stem}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pair_rows[0]))
        w.writeheader()
        w.writerows(pair_rows)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frequency-ghz", type=float, default=1.249)
    ap.add_argument("--production-q", type=int, default=64)
    ap.add_argument("--panels", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--geometries", choices=["all", "H15", "H30"], default="all")
    args = ap.parse_args()

    if not SOLVER_PATH.exists():
        raise FileNotFoundError(f"Solver not found: {SOLVER_PATH}")
    before = sha256(SOLVER_PATH)
    if before != EXPECTED_SHA256:
        raise RuntimeError(f"Protected solver SHA mismatch: {before}")
    # Ensure the project root is importable when this script is launched
    # by an absolute/relative path from the project directory or elsewhere.
    root_text = str(ROOT)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    import physics.thin_wire_mpiemom as mom
    source = __import__("inspect").getsource(mom.assemble_galerkin_matrix)
    if "NON_ADJACENT" not in source or "green_regularized" not in source:
        raise RuntimeError("Could not verify production nonadjacent assembly branch.")
    api = {"build_mesh": mom.build_mesh, "ETA0": mom.ETA0, "wavenumber": mom.wavenumber}

    outdir = OUT_ROOT / f"full_nonadjacent_quadrature_audit_{datetime.now():%Y%m%d_%H%M%S}"
    outdir.mkdir(parents=True, exist_ok=False)
    freq = args.frequency_ghz * 1e9
    geoms = [(60.0, 15.0), (60.0, 30.0)] if args.geometries == "all" else (
        [(60.0, 15.0)] if args.geometries == "H15" else [(60.0, 30.0)]
    )
    summaries = []
    try:
        for v, h in geoms:
            for seg in (0.625, 1.25):
                print(f"\nStarting V{v:g}/H{h:g}/M{seg:g}; f={args.frequency_ghz:g} GHz", flush=True)
                summaries.append(run_case(api, v, h, seg, freq, args.production_q, args.panels, outdir))
                print("  case complete", flush=True)
    finally:
        after = sha256(SOLVER_PATH)
        integrity = {
            "solver_sha256_before": before, "solver_sha256_after": after,
            "solver_unchanged": before == after, "expected_solver_sha256": EXPECTED_SHA256,
            "frequency_hz": freq, "production_q": args.production_q,
            "composite_panels": args.panels, "quadrature_order_per_panel": 8,
            "cases_completed": len(summaries), "summaries": summaries,
            "scope": "direct nonadjacent interactions only; no physical validation",
        }
        (outdir / "integrity.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")
    with (outdir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0]))
        w.writeheader()
        w.writerows(summaries)
    print(f"\nCompleted. Output: {outdir}")
    print(f"Cases: {len(summaries)}; solver unchanged: {sha256(SOLVER_PATH) == EXPECTED_SHA256}")


if __name__ == "__main__":
    main()
