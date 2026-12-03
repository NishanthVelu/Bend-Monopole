from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

EXPECTED_SHA256 = "cb6818e5680b7ec06ec92d0d853c9032f8a75e96408dc7883ca61c4b79cc2701"
C0 = 299_792_458.0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def seg_distance(p1, q1, p2, q2):
    # Robust closest-point distance between two finite segments.
    u, v, w = q1-p1, q2-p2, p1-p2
    a, b, c = float(u@u), float(u@v), float(v@v)
    d, e = float(u@w), float(v@w)
    D = a*c-b*b
    eps = 1e-30
    if D < eps:
        s = 0.0
        t = np.clip(e/c if c else 0.0, 0.0, 1.0)
    else:
        s = np.clip((b*e-c*d)/D, 0.0, 1.0)
        t = np.clip((a*e-b*d)/D, 0.0, 1.0)
        # Re-optimize each coordinate after clipping.
        s = np.clip((b*t-d)/a if a else 0.0, 0.0, 1.0)
        t = np.clip((b*s+e)/c if c else 0.0, 0.0, 1.0)
    return float(np.linalg.norm(w+s*u-t*v))


def independent_pair_block(solver, mesh, em, en, frequency_hz, order):
    """Independent tensor Gauss-Legendre evaluation of one nonadjacent pair.

    Uses the solver's declared nonadjacent kernel function, but independently
    constructs quadrature points, basis functions, weights, and four local
    Galerkin entries. This tests quadrature convergence, not the correctness
    of the underlying EFIE formulation/kernel.
    """
    xg, wg = np.polynomial.legendre.leggauss(order)
    nm = np.asarray([mesh.nodes[em.start_node].x_m, mesh.nodes[em.start_node].y_m,
                     mesh.nodes[em.start_node].z_m])
    qm = np.asarray([mesh.nodes[em.end_node].x_m, mesh.nodes[em.end_node].y_m,
                     mesh.nodes[em.end_node].z_m])
    nn = np.asarray([mesh.nodes[en.start_node].x_m, mesh.nodes[en.start_node].y_m,
                     mesh.nodes[en.start_node].z_m])
    qn = np.asarray([mesh.nodes[en.end_node].x_m, mesh.nodes[en.end_node].y_m,
                     mesh.nodes[en.end_node].z_m])
    sm = 0.5 * em.length_m * (xg + 1.0)
    sn = 0.5 * en.length_m * (xg + 1.0)
    wm = 0.5 * em.length_m * wg
    wn = 0.5 * en.length_m * wg
    um = 0.5 * (xg + 1.0)
    un = 0.5 * (xg + 1.0)
    xm = nm[None, :] + um[:, None] * (qm-nm)[None, :]
    xn = nn[None, :] + un[:, None] * (qn-nn)[None, :]
    R = np.linalg.norm(xm[:, None, :] - xn[None, :, :], axis=2)
    G = solver.green_regularized(R, frequency_hz=frequency_hz,
                                 radius_m=mesh.radius_m)
    W = wm[:, None] * wn[None, :]
    tm = np.array([em.tx, em.ty, em.tz], dtype=float)
    tn = np.array([en.tx, en.ty, en.tz], dtype=float)
    td = float(tm @ tn)
    k = solver.wavenumber(frequency_hz)
    eta = solver.ETA0
    dpm = {em.start_node: -1.0/em.length_m, em.end_node: 1.0/em.length_m}
    dpn = {en.start_node: -1.0/en.length_m, en.end_node: 1.0/en.length_m}
    bms = [(em.start_node, 1.0-um), (em.end_node, um)]
    bns = [(en.start_node, 1.0-un), (en.end_node, un)]
    out = {}
    for im, bm in bms:
        for jn, bn in bns:
            A = np.sum(W * bm[:, None] * bn[None, :] * td * G)
            P = np.sum(W * dpm[im] * dpn[jn] * G)
            out[(im, jn)] = 1j*k*eta*A - 1j*eta/k*P
    return out


def flatten_block(block):
    return np.asarray([block[k] for k in sorted(block)], dtype=complex)


def relerr(a, b):
    return float(np.linalg.norm(a-b) / max(np.linalg.norm(b), 1e-300))


def main():
    ap = argparse.ArgumentParser(description="Near-singular nonadjacent EFIE pair quadrature convergence audit (read-only).")
    ap.add_argument("--orders", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    ap.add_argument("--geometries-mm", type=float, nargs=2, action="append", default=None)
    ap.add_argument("--meshes-mm", type=float, nargs="+", default=[0.625, 1.25])
    ap.add_argument("--radius-mm", type=float, default=1.0)
    ap.add_argument("--max-pairs-per-case", type=int, default=12)
    ap.add_argument("--assembled-max-order", type=int, default=64, help="Maximum quadrature order used for full-matrix assembly; pair-only integration still uses every order.")
    ap.add_argument("--max-distance-radii", type=float, default=2.5)
    ap.add_argument("--skip-assembled-check", action="store_true", help="Only run independent pair integrals; do not assemble full matrices.")
    args = ap.parse_args()
    if sorted(args.orders) != args.orders or len(args.orders) < 3 or min(args.orders) < 4:
        raise ValueError("--orders must be at least three ascending integers, each >= 4")

    root = Path(__file__).resolve().parents[2]
    solver_path = root / "physics" / "thin_wire_mpiemom.py"
    if not solver_path.is_file():
        raise FileNotFoundError(solver_path)
    before = sha256(solver_path)
    if before != EXPECTED_SHA256:
        raise RuntimeError(f"Protected solver hash mismatch: {before}; expected {EXPECTED_SHA256}. Stop.")
    sys.path.insert(0, str(root))
    import physics.thin_wire_mpiemom as solver

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = root / "experiments" / "frequency_dependent" / f"near_singular_pair_quadrature_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    geometries = args.geometries_mm or [[60.0, 15.0], [60.0, 30.0]]
    rows, assembled_rows, selected_rows = [], [], []

    for V, H in geometries:
        f = C0 / (4.0 * V * 1e-3)
        for h in args.meshes_mm:
            mesh = solver.build_mesh(vertical_length_mm=V, horizontal_length_mm=H,
                                     bend_angle_deg=90.0, segment_length_mm=h,
                                     wire_radius_mm=args.radius_mm)
            xyz = np.asarray([[n.x_m, n.y_m, n.z_m] for n in mesh.nodes], dtype=float)
            candidates = []
            for i, em in enumerate(mesh.elements):
                for j in range(i+1, len(mesh.elements)):
                    en = mesh.elements[j]
                    if solver._is_adjacent(em, en):
                        continue
                    p1, q1 = xyz[em.start_node], xyz[em.end_node]
                    p2, q2 = xyz[en.start_node], xyz[en.end_node]
                    d = seg_distance(p1, q1, p2, q2)
                    if d <= args.max_distance_radii * args.radius_mm * 1e-3:
                        candidates.append((d, i, j))
            candidates.sort(key=lambda z: (z[0], z[1], z[2]))
            chosen = candidates[:args.max_pairs_per_case]
            case = f"V{V:g}_H{H:g}_M{h:g}"
            print(f"{case}: {len(candidates)} near pairs; evaluating {len(chosen)} closest pairs", flush=True)
            for rank, (d, i, j) in enumerate(chosen, 1):
                em, en = mesh.elements[i], mesh.elements[j]
                selected_rows.append({"case_id": case, "rank_by_distance": rank,
                                      "element_i": i, "element_j": j,
                                      "topological_separation": abs(i-j),
                                      "minimum_distance_mm": d*1e3,
                                      "distance_over_radius": d/mesh.radius_m})
                vals = {}
                for q in args.orders:
                    b = independent_pair_block(solver, mesh, em, en, f, q)
                    vals[q] = flatten_block(b)
                ref = vals[args.orders[-1]]
                for idx, q in enumerate(args.orders):
                    prev_q = args.orders[idx-1] if idx else None
                    rows.append({"case_id": case, "rank_by_distance": rank,
                                 "element_i": i, "element_j": j,
                                 "minimum_distance_mm": d*1e3,
                                 "distance_over_radius": d/mesh.radius_m,
                                 "quadrature_order": q,
                                 "relative_error_vs_highest_order": relerr(vals[q], ref),
                                 "relative_change_vs_previous_order": relerr(vals[q], vals[prev_q]) if prev_q else "",
                                 "block_norm": float(np.linalg.norm(vals[q]))})

            if not args.skip_assembled_check:
                # Full diagnostic assembly across orders; PEC off isolates the
                # direct interaction convergence and avoids image-kernel mixing.
                for q in [q for q in args.orders if q <= args.assembled_max_order]:
                    Z, diag = solver.assemble_galerkin_matrix_with_diagnostics(
                        mesh, frequency_hz=f, quadrature_order=q,
                        include_pec_image=False, image_scalar_sign=-1.0)
                    rhs = solver.delta_gap_excitation(mesh, voltage_V=1.0+0j)
                    I = np.linalg.solve(Z, rhs)
                    zin = 1.0 / I[mesh.feed_node]
                    assembled_rows.append({"case_id": case, "quadrature_order": q,
                                           "unknown_count": int(Z.shape[0]),
                                           "condition_number": float(np.linalg.cond(Z)),
                                           "input_resistance_ohm": float(zin.real),
                                           "input_reactance_ohm": float(zin.imag),
                                           "direct_nonadjacent_frobenius": float(diag.direct_nonadjacent)})
                    print(f"  assembled Q{q}: Zin={zin.real:.6g}{zin.imag:+.6g}j", flush=True)

    def write(name, data):
        if data:
            with (out/name).open("w", newline="", encoding="utf-8") as fobj:
                w = csv.DictWriter(fobj, fieldnames=list(data[0]))
                w.writeheader(); w.writerows(data)
    write("pair_quadrature_convergence.csv", rows)
    write("selected_pairs.csv", selected_rows)
    write("assembled_quadrature_convergence.csv", assembled_rows)
    after = sha256(solver_path)
    integrity = {"solver_sha256_before": before, "solver_sha256_after": after,
                 "solver_unchanged": before == after, "expected_solver_sha256": EXPECTED_SHA256,
                 "geometries_mm": geometries, "mesh_sizes_mm": args.meshes_mm,
                 "quadrature_orders": args.orders, "assembled_max_order": args.assembled_max_order, "wire_radius_mm": args.radius_mm,
                 "max_distance_radii": args.max_distance_radii,
                 "max_pairs_per_case": args.max_pairs_per_case,
                 "selected_pair_count": len(selected_rows),
                 "pair_quadrature_rows": len(rows), "assembled_rows": len(assembled_rows),
                 "pec": False,
                 "scope": "independent quadrature convergence for selected direct nonadjacent pair integrals; same EFIE kernel, not independent physical validation"}
    (out/"integrity.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")
    if before != after:
        raise RuntimeError("Protected solver changed during audit")
    print(f"\nCompleted. Output: {out}\nSelected pairs: {len(selected_rows)}; pair rows: {len(rows)}; assembled rows: {len(assembled_rows)}; solver unchanged: {before == after}")

if __name__ == "__main__":
    main()
