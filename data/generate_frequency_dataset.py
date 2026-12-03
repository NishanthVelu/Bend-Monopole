from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from physics.thin_wire_mpiemom import build_mesh, solve_mom, reconstruct_nodal_currents

C0 = 299_792_458.0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse_values(text: str) -> list[float]:
    values = [float(v.strip()) for v in text.split(",") if v.strip()]
    if not values or not np.isfinite(values).all():
        raise argparse.ArgumentTypeError("Expected a comma-separated list of finite numbers.")
    return values


def rasterize(mesh, nodal_current, grid_size, bounds):
    x_min, x_max, y_min, y_max = bounds
    xa = np.linspace(x_min, x_max, grid_size, dtype=np.float64)
    ya = np.linspace(y_min, y_max, grid_size, dtype=np.float64)
    xx, yy = np.meshgrid(xa, ya)
    metal = np.zeros((grid_size, grid_size), dtype=np.float32)
    feed = np.zeros_like(metal)
    target = np.zeros((2, grid_size, grid_size), dtype=np.float32)

    dx = (x_max - x_min) / (grid_size - 1)
    dy = (y_max - y_min) / (grid_size - 1)
    pixel = min(dx, dy)

    for elem in mesh.elements:
        n0, n1 = mesh.nodes[elem.start_node], mesh.nodes[elem.end_node]
        x0, y0 = n0.x_m * 1e3, n0.y_m * 1e3
        x1, y1 = n1.x_m * 1e3, n1.y_m * 1e3
        i0, i1 = nodal_current[elem.start_node], nodal_current[elem.end_node]
        count = max(3, int(math.ceil(elem.length_m * 1e3 / pixel)) + 1)
        for t in np.linspace(0.0, 1.0, count):
            x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
            ix = int(np.clip(round((x - x_min) / (x_max - x_min) * (grid_size - 1)), 0, grid_size - 1))
            iy = int(np.clip(round((y - y_min) / (y_max - y_min) * (grid_size - 1)), 0, grid_size - 1))
            metal[iy, ix] = 1.0
            value = (1.0 - t) * i0 + t * i1
            target[:, iy, ix] = (value.real, value.imag)

    feed_node = mesh.nodes[mesh.feed_node]
    fx, fy = feed_node.x_m * 1e3, feed_node.y_m * 1e3
    ix = int(np.clip(round((fx - x_min) / (x_max - x_min) * (grid_size - 1)), 0, grid_size - 1))
    iy = int(np.clip(round((fy - y_min) / (y_max - y_min) * (grid_size - 1)), 0, grid_size - 1))
    feed[iy, ix] = 1.0

    x_norm = 2.0 * (xx - x_min) / (x_max - x_min) - 1.0
    y_norm = 2.0 * (yy - y_min) / (y_max - y_min) - 1.0
    return metal, feed, x_norm.astype(np.float32), y_norm.astype(np.float32), target


def main():
    p = argparse.ArgumentParser(description="Generate a frequency-conditioned experimental bent-monopole CNO dataset.")
    p.add_argument("--out", default="data/processed/frequency_aware_bent_monopole.npz")
    p.add_argument("--metadata", default="data/metadata/frequency_aware_bent_monopole.json")
    p.add_argument("--vertical-start-mm", type=float, default=60.0)
    p.add_argument("--vertical-stop-mm", type=float, default=90.0)
    p.add_argument("--vertical-step-mm", type=float, default=0.5)
    p.add_argument("--horizontal-lengths-mm", type=parse_values,
                   default=parse_values("0.1,2.0933333333333333,4.086666666666667,6.08,8.073333333333334,10.066666666666666,12.06,14.053333333333333,16.046666666666667,18.04,20.033333333333335,22.026666666666667,24.02,26.013333333333335,28.006666666666668,30"))
    p.add_argument("--grid-size", type=int, default=128)
    p.add_argument("--segment-length-mm", type=float, default=2.5)
    p.add_argument("--wire-radius-mm", type=float, default=1.0)
    p.add_argument("--quadrature-order", type=int, default=32)
    p.add_argument("--include-pec-image", action="store_true")
    p.add_argument("--max-condition-number", type=float, default=1.0e8)
    p.add_argument("--residual-tolerance", type=float, default=1.0e-9)
    p.add_argument("--strict-quality", action="store_true")
    p.add_argument("--allow-unvalidated", action="store_true")
    a = p.parse_args()

    if not a.allow_unvalidated:
        p.error("Solver labels are not physically validated. Add --allow-unvalidated for experimental research data.")
    if a.vertical_start_mm <= 0 or a.vertical_stop_mm < a.vertical_start_mm or a.vertical_step_mm <= 0:
        p.error("Invalid vertical-length range.")
    if a.grid_size < 32 or a.segment_length_mm <= 0 or a.wire_radius_mm <= 0 or a.quadrature_order < 2:
        p.error("Invalid grid, mesh, radius, or quadrature setting.")

    count = int(round((a.vertical_stop_mm - a.vertical_start_mm) / a.vertical_step_mm)) + 1
    verticals = a.vertical_start_mm + np.arange(count) * a.vertical_step_mm
    if not np.isclose(verticals[-1], a.vertical_stop_mm, atol=1e-8):
        p.error("Vertical range must be divisible by vertical step.")
    horizontals = np.asarray(a.horizontal_lengths_mm, dtype=float)
    if np.any(verticals <= 0) or np.any(horizontals < 0):
        p.error("Lengths must be positive (horizontal may be zero).")

    out, meta_path = (ROOT / a.out).resolve(), (ROOT / a.metadata).resolve()
    if out.exists() or meta_path.exists():
        p.error(f"Refusing to overwrite: dataset_exists={out.exists()}, metadata_exists={meta_path.exists()}")
    out.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    # Shared raster frame across every sample prevents sample-dependent coordinate scaling.
    x_min, x_max = -10.0, float(max(horizontals) + 10.0)
    y_min, y_max = -5.0, float(max(verticals) + 10.0)
    bounds = (x_min, x_max, y_min, y_max)
    f_min = C0 / (4.0 * max(verticals) * 1e-3)
    f_max = C0 / (4.0 * min(verticals) * 1e-3)

    inputs, targets, masks, params, frequencies, impedances, sample_indices, records = [], [], [], [], [], [], [], []
    started = time.time()
    total = len(verticals) * len(horizontals)
    idx = 0

    for v in verticals:
        frequency = C0 / (4.0 * v * 1e-3)
        for h in horizontals:
            idx += 1
            row = {"sample_index": idx - 1, "vertical_length_mm": float(v),
                   "horizontal_length_mm": float(h), "frequency_hz": float(frequency),
                   "status": "FAILED"}
            try:
                mesh = build_mesh(vertical_length_mm=float(v), horizontal_length_mm=float(h),
                                  bend_angle_deg=90.0, segment_length_mm=a.segment_length_mm,
                                  wire_radius_mm=a.wire_radius_mm)
                result = solve_mom(mesh, frequency_hz=frequency,
                                   quadrature_order=a.quadrature_order,
                                   include_pec_image=a.include_pec_image)
                currents = reconstruct_nodal_currents(result)
                metal, feed, xn, yn, target = rasterize(mesh, currents, a.grid_size, bounds)
                zin = complex(result.input_impedance_ohm)
                residual = float(np.linalg.norm(result.Z @ result.I - result.V) /
                                 max(float(np.linalg.norm(result.V)), np.finfo(float).tiny))
                cond = float(result.condition_number)
                finite = bool(np.isfinite(result.Z).all() and np.isfinite(result.I).all()
                              and np.isfinite(target).all() and np.isfinite([zin.real, zin.imag, cond, residual]).all())
                quality = {
                    "finite": finite,
                    "condition_number_acceptable": bool(np.isfinite(cond) and cond <= a.max_condition_number),
                    "residual_acceptable": bool(np.isfinite(residual) and residual <= a.residual_tolerance),
                    "positive_input_resistance": bool(zin.real > 0),
                }
                passed = all(quality.values())
                if a.strict_quality and not passed:
                    raise RuntimeError(f"Quality gate failed: {quality}")

                v_norm = 2.0 * (v - verticals.min()) / max(float(np.ptp(verticals)), 1e-12) - 1.0
                h_norm = 2.0 * (h - horizontals.min()) / max(float(np.ptp(horizontals)), 1e-12) - 1.0
                f_norm = 2.0 * (math.log(frequency) - math.log(f_min)) / max(math.log(f_max) - math.log(f_min), 1e-12) - 1.0
                channels = np.stack([
                    metal, feed, xn, yn,
                    np.full_like(metal, v_norm), np.full_like(metal, h_norm),
                    np.full_like(metal, f_norm)
                ]).astype(np.float32)

                inputs.append(channels)
                targets.append(target)
                masks.append(metal)
                params.append([v, h])
                frequencies.append(frequency)
                impedances.append([zin.real, zin.imag])
                sample_indices.append(idx - 1)
                row.update({"status": "NUMERICALLY_CHECKED_EXPERIMENTAL" if passed else "GENERATED_WITH_QUALITY_WARNING",
                            "zin_real_ohm": zin.real, "zin_imag_ohm": zin.imag,
                            "condition_number": cond, "relative_linear_residual": residual,
                            "quality": quality, "n_nodes": mesh.n_nodes, "n_elements": mesh.n_elements})
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            records.append(row)
            print(f"[{idx}/{total}] V={v:.2f} H={h:.4f} f={frequency/1e9:.6f} GHz {row['status']}", flush=True)

    if not inputs:
        raise RuntimeError("No samples were generated successfully.")
    np.savez_compressed(out, inputs=np.asarray(inputs, np.float32),
                        targets=np.asarray(targets, np.float32), masks=np.asarray(masks, np.float32),
                        parameters=np.asarray(params, np.float64), frequencies_hz=np.asarray(frequencies, np.float64),
                        impedances_ohm=np.asarray(impedances, np.float64),
                        sample_indices=np.asarray(sample_indices, np.int64),
                        x_bounds_mm=np.asarray([x_min, x_max]), y_bounds_mm=np.asarray([y_min, y_max]))
    metadata = {
        "status": "EXPERIMENTAL_UNVALIDATED_SOLVER_LABELS",
        "model": "thin-wire centreline EFIE/MoM; not finite-width strip MoM",
        "frequency_rule": "f_hz = c / (4 * vertical_length_m)",
        "c_m_per_s": C0, "bend_angle_deg": 90.0, "wire_radius_mm": a.wire_radius_mm,
        "segment_length_mm": a.segment_length_mm, "quadrature_order": a.quadrature_order,
        "include_pec_image": a.include_pec_image, "grid_size": a.grid_size,
        "input_channels": ["metal_mask", "feed_mask", "x_normalized", "y_normalized",
                           "vertical_length_parameter", "horizontal_length_parameter", "frequency_parameter_log_normalized"],
        "target_channels": ["current_real_A", "current_imag_A"],
        "impedance_target_channels": ["resistance_ohm", "reactance_ohm"],
        "vertical_lengths_mm": verticals.tolist(), "horizontal_lengths_mm": horizontals.tolist(),
        "frequency_min_hz": f_min, "frequency_max_hz": f_max,
        "bounds_mm": list(bounds), "sample_count_generated": len(inputs),
        "sample_count_requested": total, "records": records,
        "dataset_sha256": sha256(out), "runtime_seconds": time.time() - started,
        "physical_validation": "NOT_ESTABLISHED",
        "warning": "Residual and conditioning checks establish numerical diagnostics only, not physical accuracy or mesh convergence."
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nGenerated {len(inputs)}/{total} samples\nDataset: {out}\nMetadata: {meta_path}")
    print("Physical validation: NOT ESTABLISHED")


if __name__ == "__main__":
    main()
