from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

C0 = 299_792_458.0
SOLVER_REL = Path("physics") / "thin_wire_mpiemom.py"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def profile_on_grid(mesh, nodal_i: np.ndarray, grid_mm: np.ndarray):
    xyz = np.asarray([[n.x_m, n.y_m, n.z_m] for n in mesh.nodes], dtype=float)
    ds = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    s_mm = np.concatenate(([0.0], np.cumsum(ds))) * 1e3
    re = np.interp(grid_mm, s_mm, nodal_i.real)
    im = np.interp(grid_mm, s_mm, nodal_i.imag)
    return re + 1j * im


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Assembled EFIE mesh-convergence audit; production solver is read-only."
    )
    ap.add_argument("--quadrature-order", type=int, default=64)
    ap.add_argument("--run-q128-spot-check", action="store_true",
                    help="Also run Q128 for V=60 mm, H=15 mm, mesh=1.25 mm, PEC off/on.")
    ap.add_argument("--voltage", type=float, default=1.0)
    ap.add_argument("--radius-mm", type=float, default=1.0)
    ap.add_argument("--meshes-mm", type=float, nargs="+", default=[2.5, 1.25, 0.625])
    ap.add_argument("--geometries-mm", type=float, nargs=2, action="append",
                    metavar=("VERTICAL", "HORIZONTAL"),
                    help="Repeatable; defaults to (60,15) and (60,30).")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    solver_path = root / SOLVER_REL
    if not solver_path.is_file():
        raise FileNotFoundError(f"Production solver not found: {solver_path}")
    before = sha256(solver_path)
    expected_hash = "cb6818e5680b7ec06ec92d0d853c9032f8a75e96408dc7883ca61c4b79cc2701"
    if before != expected_hash:
        raise RuntimeError(
            "Protected solver hash differs from the audited version. "
            f"Expected {expected_hash}, found {before}. Stop and investigate."
        )

    sys.path.insert(0, str(root))
    from physics.thin_wire_mpiemom import build_mesh, solve_mom, reconstruct_nodal_currents

    geometries = args.geometries_mm or [[60.0, 15.0], [60.0, 30.0]]
    if args.quadrature_order < 16:
        raise ValueError("Use quadrature order >= 16 for this validation stage.")
    if any(m <= 0 for m in args.meshes_mm):
        raise ValueError("All mesh sizes must be positive.")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = root / "experiments" / "frequency_dependent" / f"assembled_efie_mesh_convergence_{stamp}"
    out.mkdir(parents=True, exist_ok=False)

    case_rows: list[dict] = []
    profile_rows: list[dict] = []
    result_cache = {}
    failures = []

    jobs = []
    for vertical_mm, horizontal_mm in geometries:
        freq = C0 / (4.0 * vertical_mm * 1e-3)
        for mesh_mm in args.meshes_mm:
            for pec in (False, True):
                jobs.append((vertical_mm, horizontal_mm, mesh_mm, pec, args.quadrature_order))
    if args.run_q128_spot_check:
        jobs.extend([
            (60.0, 15.0, 1.25, False, 128),
            (60.0, 15.0, 1.25, True, 128),
        ])

    total_jobs = len(jobs)
    for idx, (vertical_mm, horizontal_mm, mesh_mm, pec, qorder) in enumerate(jobs, 1):
        frequency_hz = C0 / (4.0 * vertical_mm * 1e-3)
        case_id = (
            f"V{vertical_mm:g}_H{horizontal_mm:g}_M{mesh_mm:g}_"
            f"PEC{int(pec)}_Q{qorder}"
        )
        print(f"[{idx}/{total_jobs}] {case_id}", flush=True)
        try:
            mesh = build_mesh(
                vertical_length_mm=vertical_mm,
                horizontal_length_mm=horizontal_mm,
                bend_angle_deg=90.0,
                segment_length_mm=mesh_mm,
                wire_radius_mm=args.radius_mm,
            )
            result = solve_mom(
                mesh,
                frequency_hz=frequency_hz,
                voltage_V=complex(args.voltage, 0.0),
                quadrature_order=qorder,
                include_pec_image=pec,
                image_scalar_sign=-1.0,
                feed_port=None,  # Preserve production point-node delta-gap excitation.
            )
            currents = reconstruct_nodal_currents(result)
            residual = float(
                np.linalg.norm(result.Z @ result.I - result.V)
                / max(np.linalg.norm(result.V), np.finfo(float).tiny)
            )
            xyz = np.asarray([[n.x_m, n.y_m, n.z_m] for n in mesh.nodes], dtype=float)
            ds = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
            s_mm = np.concatenate(([0.0], np.cumsum(ds))) * 1e3

            row = {
                "case_id": case_id,
                "vertical_length_mm": vertical_mm,
                "horizontal_length_mm": horizontal_mm,
                "frequency_hz": frequency_hz,
                "mesh_target_mm": mesh_mm,
                "actual_min_element_mm": float(min(e.length_m for e in mesh.elements) * 1e3),
                "actual_max_element_mm": float(max(e.length_m for e in mesh.elements) * 1e3),
                "quadrature_order": qorder,
                "pec_image": int(pec),
                "excitation_mode": result.excitation_mode,
                "voltage_V_real": float(np.real(args.voltage)),
                "voltage_V_imag": 0.0,
                "feed_current_A_real": float(result.feed_current_A.real),
                "feed_current_A_imag": float(result.feed_current_A.imag),
                "input_resistance_ohm": float(result.input_impedance_ohm.real),
                "input_reactance_ohm": float(result.input_impedance_ohm.imag),
                "condition_number": float(result.condition_number),
                "relative_algebraic_residual": residual,
                "unknown_count": int(result.I.size),
                "node_count": int(mesh.n_nodes),
                "element_count": int(mesh.n_elements),
            }
            case_rows.append(row)
            result_cache[(vertical_mm, horizontal_mm, mesh_mm, pec, qorder)] = (
                result, currents, s_mm
            )
            for n, s, cur in zip(mesh.nodes, s_mm, currents):
                profile_rows.append({
                    "case_id": case_id,
                    "vertical_length_mm": vertical_mm,
                    "horizontal_length_mm": horizontal_mm,
                    "mesh_target_mm": mesh_mm,
                    "quadrature_order": qorder,
                    "pec_image": int(pec),
                    "node_index": n.index,
                    "arclength_mm": float(s),
                    "x_mm": float(n.x_m * 1e3),
                    "y_mm": float(n.y_m * 1e3),
                    "current_real_A": float(cur.real),
                    "current_imag_A": float(cur.imag),
                    "current_magnitude_A": float(abs(cur)),
                    "current_phase_deg": float(np.degrees(np.angle(cur))) if abs(cur) else 0.0,
                })
        except Exception as exc:
            failures.append({"case_id": case_id, "error": repr(exc)})
            print(f"  FAILED: {exc!r}", flush=True)

    # Compare successive meshes using complex-current interpolation on a common
    # physical arclength grid; compare only equal geometry, PEC state and Q.
    convergence_rows = []
    for vertical_mm, horizontal_mm in geometries:
        total_length = vertical_mm + horizontal_mm
        grid = np.linspace(0.0, total_length, 2001)
        for pec in (False, True):
            for qorder in (args.quadrature_order,):
                for coarse, fine in zip(args.meshes_mm[:-1], args.meshes_mm[1:]):
                    kc = (vertical_mm, horizontal_mm, coarse, pec, qorder)
                    kf = (vertical_mm, horizontal_mm, fine, pec, qorder)
                    if kc not in result_cache or kf not in result_cache:
                        continue
                    rc, ic, _ = result_cache[kc]
                    rf, iff, _ = result_cache[kf]
                    pc = profile_on_grid(rc.mesh, ic, grid)
                    pf = profile_on_grid(rf.mesh, iff, grid)
                    profile_error = float(
                        np.linalg.norm(pf-pc) / max(np.linalg.norm(pf), np.finfo(float).tiny)
                    )
                    zc, zf = rc.input_impedance_ohm, rf.input_impedance_ohm
                    z_error = float(abs(zf-zc) / max(abs(zf), np.finfo(float).tiny) * 100.0)
                    feed_error = float(
                        abs(rf.feed_current_A-rc.feed_current_A)
                        / max(abs(rf.feed_current_A), np.finfo(float).tiny) * 100.0
                    )
                    convergence_rows.append({
                        "vertical_length_mm": vertical_mm,
                        "horizontal_length_mm": horizontal_mm,
                        "frequency_hz": C0 / (4.0 * vertical_mm * 1e-3),
                        "pec_image": int(pec),
                        "quadrature_order": qorder,
                        "coarse_mesh_mm": coarse,
                        "fine_mesh_mm": fine,
                        "coarse_R_ohm": float(zc.real),
                        "fine_R_ohm": float(zf.real),
                        "coarse_X_ohm": float(zc.imag),
                        "fine_X_ohm": float(zf.imag),
                        "relative_complex_impedance_change_percent": z_error,
                        "feed_current_change_percent": feed_error,
                        "complex_current_profile_relative_L2_change": profile_error,
                    })

    write_csv(out / "case_summary.csv", case_rows)
    write_csv(out / "current_profiles.csv", profile_rows)
    write_csv(out / "mesh_convergence.csv", convergence_rows)
    write_csv(out / "failures.csv", failures)

    after = sha256(solver_path)
    integrity = {
        "solver_path": str(SOLVER_REL),
        "solver_sha256_before": before,
        "solver_sha256_after": after,
        "solver_unchanged": before == after,
        "expected_solver_sha256": expected_hash,
        "quadrature_order_primary": args.quadrature_order,
        "q128_spot_check_requested": bool(args.run_q128_spot_check),
        "geometries_mm": geometries,
        "mesh_sizes_mm": args.meshes_mm,
        "pec_states": [False, True],
        "frequency_rule": "f = c / (4 * vertical_length)",
        "feed_model": "existing point-node delta-gap; unchanged across meshes",
        "wire_radius_mm": args.radius_mm,
        "case_count_success": len(case_rows),
        "case_count_failed": len(failures),
        "convergence_comparison_count": len(convergence_rows),
        "scope": "assembled numerical mesh sensitivity; not independent physical validation",
        "failures": failures,
    }
    (out / "integrity.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")
    print("\nCompleted.")
    print(f"Output: {out}")
    print(f"Successful cases: {len(case_rows)} / {total_jobs}")
    print(f"Failed cases: {len(failures)}")
    print(f"Solver unchanged: {before == after}")
    if before != after:
        raise RuntimeError("Protected solver hash changed during experiment.")
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
