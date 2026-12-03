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
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def segment_distance(p1, q1, p2, q2):
    u, v, w = q1-p1, q2-p2, p1-p2
    a, b, c = float(u@u), float(u@v), float(v@v)
    d, e = float(u@w), float(v@w)
    D = a*c-b*b
    if D < 1e-28:
        s = 0.0
        t = np.clip(e/c if c else 0.0, 0.0, 1.0)
    else:
        s = np.clip((b*e-c*d)/D, 0.0, 1.0)
        t = np.clip((b*s+e)/c if c else 0.0, 0.0, 1.0)
        s = np.clip((b*t-d)/a if a else 0.0, 0.0, 1.0)
        t = np.clip((b*s+e)/c if c else 0.0, 0.0, 1.0)
    return float(np.linalg.norm(w+s*u-t*v))


def endpoints(mesh, element):
    p = mesh.nodes[element.start_node]
    q = mesh.nodes[element.end_node]
    return (np.array([p.x_m, p.y_m, p.z_m], float),
            np.array([q.x_m, q.y_m, q.z_m], float))


def composite_quadrature(mesh, element, panels, order):
    """Composite Gauss-Legendre points/weights on one straight element."""
    xg, wg = np.polynomial.legendre.leggauss(order)
    p0, p1 = endpoints(mesh, element)
    us, ws = [], []
    for panel in range(panels):
        ua, ub = panel/panels, (panel+1)/panels
        us.append(ua + 0.5*(xg+1.0)*(ub-ua))
        ws.append(0.5*(ub-ua)*wg*element.length_m)
    u = np.concatenate(us)
    w = np.concatenate(ws)
    xyz = p0[None, :] + u[:, None]*(p1-p0)[None, :]
    return xyz, w, 1.0-u, u


def block_from_quadrature(mesh, em, en, frequency_hz, panels, order, eta):
    """Independent Galerkin block using the production centreline Green kernel."""
    xm, wm, lm, rm = composite_quadrature(mesh, em, panels, order)
    xn, wn, ln, rn = composite_quadrature(mesh, en, panels, order)
    R = np.linalg.norm(xm[:, None, :] - xn[None, :, :], axis=2)
    if np.any(R <= 0):
        raise RuntimeError("Selected nonadjacent pair contains coincident quadrature points.")
    k = 2.0*np.pi*frequency_hz/C0
    # IMPORTANT: exact unregularized centreline kernel used for direct
    # nonadjacent interactions; do not call green_regularized here.
    G = np.exp(-1j*k*R)/(4.0*np.pi*R)
    W = wm[:, None]*wn[None, :]
    tm = np.array([em.tx, em.ty, em.tz], float)
    tn = np.array([en.tx, en.ty, en.tz], float)
    td = float(tm@tn)
    dpm = (-1.0/em.length_m, 1.0/em.length_m)
    dpn = (-1.0/en.length_m, 1.0/en.length_m)
    bm = (lm, rm)
    bn = (ln, rn)
    out = np.zeros((2, 2), complex)
    eta = 376.730313668  # replaced by solver.ETA0 in production reconstruction
    for i in range(2):
        for j in range(2):
            A = np.sum(W*bm[i][:, None]*bn[j][None, :]*td*G)
            Phi = np.sum(W*G)*dpm[i]*dpn[j]
            out[i, j] = 1j*k*eta*A - 1j*eta/k*Phi
    return out


def production_block(mesh, em, en, frequency_hz, solver, q):
    """Rebuild the production nonadjacent pair block with its element quadrature."""
    xm, wm, lm, rm, _ = solver.element_quadrature(mesh, em.index, q)
    xn, wn, ln, rn, _ = solver.element_quadrature(mesh, en.index, q)
    R = np.linalg.norm(xm[:, None, :] - xn[None, :, :], axis=2)
    if np.any(R <= 0):
        raise RuntimeError("Nonpositive production centreline distance.")
    k = solver.wavenumber(frequency_hz)
    G = np.exp(-1j*k*R)/(4.0*np.pi*R)
    W = wm[:, None]*wn[None, :]
    td = float(np.dot([em.tx, em.ty, em.tz], [en.tx, en.ty, en.tz]))
    dpm = (-1.0/em.length_m, 1.0/em.length_m)
    dpn = (-1.0/en.length_m, 1.0/en.length_m)
    bm, bn = (lm, rm), (ln, rn)
    out = np.zeros((2, 2), complex)
    for i in range(2):
        for j in range(2):
            A = np.sum(W*bm[i][:, None]*bn[j][None, :]*td*G)
            Phi = np.sum(W*G)*dpm[i]*dpn[j]
            out[i, j] = 1j*k*solver.ETA0*A - 1j*solver.ETA0/k*Phi
    return out


def relnorm(a, b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-300))


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(
        description="Corrected near-pair audit: unregularized centreline kernel with independent composite quadrature.")
    ap.add_argument("--geometries-mm", type=float, nargs=2, action="append", default=None)
    ap.add_argument("--meshes-mm", type=float, nargs="+", default=[0.625, 1.25])
    ap.add_argument("--orders", type=int, nargs="+", default=[8, 8, 8, 8, 8, 8])
    ap.add_argument("--panels", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--production-q", type=int, default=64)
    ap.add_argument("--max-pairs-per-case", type=int, default=12)
    ap.add_argument("--max-distance-radii", type=float, default=2.5)
    ap.add_argument("--radius-mm", type=float, default=1.0)
    args = ap.parse_args()
    if len(args.orders) != len(args.panels) or len(args.panels) < 3:
        raise ValueError("--orders and --panels must have equal lengths (at least 3).")
    if sorted(args.panels) != args.panels or min(args.panels) < 1:
        raise ValueError("--panels must be ascending positive integers.")
    if sorted(args.orders) != args.orders or min(args.orders) < 2:
        raise ValueError("--orders must be ascending integers >= 2.")

    root = Path(__file__).resolve().parents[2]
    solver_path = root/"physics"/"thin_wire_mpiemom.py"
    if not solver_path.is_file():
        raise FileNotFoundError(solver_path)
    before = sha256(solver_path)
    if before != EXPECTED_SHA256:
        raise RuntimeError(f"Protected solver hash mismatch: {before}; expected {EXPECTED_SHA256}. Stop.")
    sys.path.insert(0, str(root))
    import physics.thin_wire_mpiemom as solver

    # Verify the actual implementation path. The assembler delegates the
    # ordinary centreline Green function to green_regularized(); despite that
    # helper's historical name, its implementation returns exp(-j*k*r)/(4*pi*r)
    # without adding the wire radius. The protected SHA pins the exact source.
    import inspect
    assembler_source = inspect.getsource(solver.assemble_galerkin_matrix)
    green_source = inspect.getsource(solver.green_regularized)
    if "G = green_regularized(" not in assembler_source:
        raise RuntimeError("Assembler no longer calls the expected Green helper; stop for source review.")
    if "return np.exp(-1j * k * r) / (4.0 * np.pi * r)" not in green_source:
        raise RuntimeError("Green helper is not the expected unregularized centreline kernel; stop.")
    if "elif is_adjacent:" not in assembler_source or "else:" not in assembler_source:
        raise RuntimeError("Could not verify the assembler interaction branches; stop for source review.")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = root/"experiments"/"frequency_dependent"/f"corrected_centerline_pair_audit_{stamp}"
    outdir.mkdir(parents=True, exist_ok=False)
    geometries = args.geometries_mm or [[60.0, 15.0], [60.0, 30.0]]
    selected_rows, convergence_rows = [], []

    for V, H in geometries:
        freq = C0/(4.0*V*1e-3)
        for h in args.meshes_mm:
            mesh = solver.build_mesh(vertical_length_mm=V, horizontal_length_mm=H,
                                     bend_angle_deg=90.0, segment_length_mm=h,
                                     wire_radius_mm=args.radius_mm)
            xyz = np.asarray([[n.x_m, n.y_m, n.z_m] for n in mesh.nodes])
            candidates = []
            for i, em in enumerate(mesh.elements):
                for j in range(i+1, len(mesh.elements)):
                    en = mesh.elements[j]
                    if solver._is_adjacent(em, en):
                        continue
                    p0, p1 = endpoints(mesh, em)
                    q0, q1 = endpoints(mesh, en)
                    d = segment_distance(p0, p1, q0, q1)
                    if d <= args.max_distance_radii*mesh.radius_m:
                        candidates.append((d, i, j))
            candidates.sort(key=lambda z: (z[0], z[1], z[2]))
            chosen = candidates[:args.max_pairs_per_case]
            case = f"V{V:g}_H{H:g}_M{h:g}"
            print(f"{case}: {len(candidates)} near pairs; evaluating {len(chosen)}", flush=True)
            for rank, (distance, i, j) in enumerate(chosen, 1):
                em, en = mesh.elements[i], mesh.elements[j]
                selected_rows.append({
                    "case_id": case, "rank": rank, "element_i": i, "element_j": j,
                    "minimum_distance_mm": distance*1e3,
                    "distance_over_radius": distance/mesh.radius_m,
                    "topological_separation": abs(i-j)
                })
                vals = []
                for panels, order in zip(args.panels, args.orders):
                    block = block_from_quadrature(mesh, em, en, freq, panels, order, solver.ETA0)
                    vals.append(block)
                ref = vals[-1]
                prod = production_block(mesh, em, en, freq, solver, args.production_q)
                for idx, (panels, order, block) in enumerate(zip(args.panels, args.orders, vals)):
                    convergence_rows.append({
                        "case_id": case, "rank": rank, "element_i": i, "element_j": j,
                        "minimum_distance_mm": distance*1e3,
                        "panels_per_element": panels, "gauss_order_per_panel": order,
                        "total_points_per_element": panels*order,
                        "relative_error_vs_finest_composite": relnorm(block, ref),
                        "relative_change_vs_previous_refinement": (
                            relnorm(block, vals[idx-1]) if idx else ""),
                        "relative_error_vs_production_q": relnorm(block, prod),
                        "composite_block_norm": float(np.linalg.norm(block)),
                        "production_block_norm": float(np.linalg.norm(prod)),
                        "production_q": args.production_q
                    })
            print(f"  completed {len(chosen)} pair references", flush=True)

    write_csv(outdir/"selected_pairs.csv", selected_rows)
    write_csv(outdir/"centerline_pair_convergence.csv", convergence_rows)
    after = sha256(solver_path)
    integrity = {
        "solver_sha256_before": before, "solver_sha256_after": after,
        "solver_unchanged": before == after, "expected_solver_sha256": EXPECTED_SHA256,
        "source_verified_green_helper_is_unregularized": True,
        "source_verified_assembler_calls_green_helper": True,
        "note": "The helper name green_regularized is historical; its verified implementation is the ordinary exp(-j*k*r)/(4*pi*r) centreline Green function. The assembler applies finite-radius R_kernel only in self/adjacent branches.",
        "scalar_potential_integral": "sum(W*G) * dphi_m * dphi_n",
        "geometries_mm": geometries, "mesh_sizes_mm": args.meshes_mm,
        "composite_panels": args.panels, "gauss_order_per_panel": args.orders,
        "production_q_for_pair_comparison": args.production_q,
        "max_pairs_per_case": args.max_pairs_per_case,
        "selected_pair_count": len(selected_rows),
        "convergence_rows": len(convergence_rows),
        "kernel": "G=exp(-j*k*R)/(4*pi*R), unregularized centreline",
        "scope": "independent composite quadrature convergence for selected direct nonadjacent pairs; no physical validation"
    }
    (outdir/"integrity.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")
    if before != after:
        raise RuntimeError("Protected solver changed during audit.")
    print(f"\nCompleted. Output: {outdir}")
    print(f"Selected pairs: {len(selected_rows)}; rows: {len(convergence_rows)}; solver unchanged: {before == after}")


if __name__ == "__main__":
    main()
