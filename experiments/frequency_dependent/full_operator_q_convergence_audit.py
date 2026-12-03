#!/usr/bin/env python3
"""Fast full-operator quadrature audit for the protected Bent Monopole solver.

Compares Q32 and Q64 for the complete direct + PEC-image EFIE matrix,
including self, adjacent and nonadjacent interactions. Reports impedance,
condition number, linear residual and category Frobenius norms.

This is a numerical quadrature/sensitivity audit, NOT physical validation.
It does not edit the production solver or overwrite existing output.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOLVER = ROOT / "physics" / "thin_wire_mpiemom.py"
OUTROOT = ROOT / "experiments" / "frequency_dependent"
EXPECTED = "cb6818e5680b7ec06ec92d0d853c9032f8a75e96408dc7883ca61c4b79cc2701"

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def rel(a, b):
    return float(np.linalg.norm(a-b) / max(float(np.linalg.norm(b)), np.finfo(float).tiny))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frequency-ghz", type=float, default=1.249)
    p.add_argument("--geometries", choices=["all", "H15", "H30"], default="all")
    p.add_argument("--meshes", type=float, nargs="+", default=[0.625, 1.25])
    p.add_argument("--orders", type=int, nargs="+", default=[32, 64])
    args = p.parse_args()
    if args.orders != sorted(set(args.orders)) or len(args.orders) < 2:
        raise ValueError("--orders must contain at least two unique increasing values.")
    before = sha(SOLVER)
    if before != EXPECTED:
        raise RuntimeError(f"Protected solver SHA mismatch: {before}")
    sys.path.insert(0, str(ROOT))
    import physics.thin_wire_mpiemom as mom
    import inspect
    src = inspect.getsource(mom.assemble_galerkin_matrix_with_diagnostics)
    for token in ("direct_self", "direct_adjacent", "image_self", "_adjacent_pair_quadrature"):
        if token not in src:
            raise RuntimeError(f"Diagnostics assembler source check failed: {token}")
    freq = args.frequency_ghz * 1e9
    geoms = [(60.0,15.0),(60.0,30.0)] if args.geometries == "all" else (
        [(60.0,15.0)] if args.geometries == "H15" else [(60.0,30.0)])
    out = OUTROOT / f"full_operator_q_convergence_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    rows, case_summaries = [], []
    start_all = time.time()
    try:
        for v,h in geoms:
            for mesh_h in args.meshes:
                print(f"\nCASE V{v:g}/H{h:g}/M{mesh_h:g} mm", flush=True)
                mesh = mom.build_mesh(vertical_length_mm=v, horizontal_length_mm=h,
                    bend_angle_deg=90.0, segment_length_mm=mesh_h, wire_radius_mm=1.0)
                by_pec = {}
                for pec in (False, True):
                    by_order = {}
                    for q in args.orders:
                        t0 = time.time()
                        Z, d = mom.assemble_galerkin_matrix_with_diagnostics(
                            mesh, frequency_hz=freq, quadrature_order=q,
                            include_pec_image=pec, image_scalar_sign=-1.0)
                        rhs = mom.delta_gap_excitation(mesh, voltage_V=1.0+0j)
                        cond = float(np.linalg.cond(Z))
                        current = np.linalg.solve(Z, rhs)
                        feed = complex(current[mesh.feed_node])
                        zin = complex(1.0 / feed)
                        residual = float(np.linalg.norm(Z @ current-rhs) /
                                         max(np.linalg.norm(rhs), np.finfo(float).tiny))
                        if not (np.all(np.isfinite(Z)) and np.all(np.isfinite(current))
                                and np.isfinite(zin.real) and np.isfinite(zin.imag)):
                            raise RuntimeError("Non-finite matrix/solution detected.")
                        cats = {k: float(getattr(d,k)) for k in (
                            "direct_self","direct_adjacent","direct_nonadjacent",
                            "image_self","image_adjacent","image_nonadjacent",
                            "total_direct","total_image","total")}
                        rec = {"vertical_mm":v,"horizontal_mm":h,"mesh_mm":mesh_h,
                            "frequency_hz":freq,"pec":pec,"q":q,
                            "elements":len(mesh.elements),"unknowns":len(rhs),
                            "zin_real_ohm":zin.real,"zin_imag_ohm":zin.imag,
                            "zin_magnitude_ohm":abs(zin),"condition_number":cond,
                            "relative_linear_residual":residual,
                            "matrix_frobenius_norm":float(np.linalg.norm(Z)),
                            "elapsed_seconds":time.time()-t0, **cats}
                        rows.append(rec); by_order[q] = (Z, zin, rec)
                        print(f"  PEC={int(pec)} Q{q}: Zin={zin.real:.6g}{zin.imag:+.6g}j ohm; "
                              f"cond={cond:.3g}; residual={residual:.2e}; "
                              f"{rec['elapsed_seconds']:.1f}s", flush=True)
                    qlo,qhi=args.orders[0],args.orders[-1]
                    Z0,z0,r0=by_order[qlo]; Z1,z1,r1=by_order[qhi]
                    cmp = {"vertical_mm":v,"horizontal_mm":h,"mesh_mm":mesh_h,
                        "pec":pec,"q_low":qlo,"q_high":qhi,
                        "relative_matrix_change":rel(Z0,Z1),
                        "relative_complex_zin_change":abs(z0-z1)/max(abs(z1),1e-300),
                        "zin_low_real":z0.real,"zin_low_imag":z0.imag,
                        "zin_high_real":z1.real,"zin_high_imag":z1.imag,
                        "condition_low":r0["condition_number"],
                        "condition_high":r1["condition_number"],
                        "category_norms_high_q":{k:r1[k] for k in (
                            "direct_self","direct_adjacent","direct_nonadjacent",
                            "image_self","image_adjacent","image_nonadjacent",
                            "total_direct","total_image","total")}}
                    case_summaries.append(cmp)
                    by_pec[pec] = (Z0,Z1,z0,z1)
                # At the highest Q, isolate the aggregate PEC-image matrix by subtraction.
                qlo,qhi=args.orders[0],args.orders[-1]
                d0,d1,_,_ = by_pec[False]
                p0,p1,_,_ = by_pec[True]
                image0, image1 = p0-d0, p1-d1
                case_summaries.append({"vertical_mm":v,"horizontal_mm":h,
                    "mesh_mm":mesh_h,"comparison":"PEC image Q convergence",
                    "relative_image_matrix_change":rel(image0,image1),
                    "relative_direct_matrix_change":rel(d0,d1),
                    "relative_total_pec_matrix_change":rel(p0,p1)})
    finally:
        after = sha(SOLVER)
        integrity = {"solver_sha256_before":before,"solver_sha256_after":after,
            "solver_unchanged":before==after,"expected_solver_sha256":EXPECTED,
            "frequency_hz":freq,"orders":args.orders,"meshes_mm":args.meshes,
            "geometries_mm":geoms,"completed_runs":len(rows),
            "elapsed_seconds":time.time()-start_all,
            "scope":"complete direct and PEC-image assembled EFIE quadrature-order sensitivity; not physical validation"}
        (out/"integrity.json").write_text(json.dumps(integrity,indent=2),encoding="utf-8")
    if rows:
        with (out/"order_results.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        with (out/"convergence_summary.json").open("w",encoding="utf-8") as f:
            json.dump(case_summaries,f,indent=2)
    print(f"\nCOMPLETE: {out}")
    print(f"Runs: {len(rows)}; solver unchanged: {after==EXPECTED}")
if __name__=="__main__":
    main()
