from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

C0 = 299_792_458.0

PATH_POINTS = 256
SOLVER_LABEL = "physics.thin_wire_mpiemom"
REPRESENTATION = "direct_nodal_current_resampled_on_arclength_v1"


def lhs(n: int, low: float, high: float, rng, log: bool = False):
    u = (np.arange(n, dtype=np.float64) + rng.random(n)) / n
    rng.shuffle(u)
    if log:
        return np.exp(np.log(low) + u * (np.log(high) - np.log(low)))
    return low + u * (high - low)


def path_geometry(v_mm: float, h_mm: float, s_mm: np.ndarray):
    """Coordinates and arm identity along feed -> bend -> horizontal tip."""
    total = v_mm + h_mm
    s = np.asarray(s_mm, dtype=np.float64)
    vertical = s <= v_mm
    x = np.where(vertical, 0.0, s - v_mm)
    y = np.where(vertical, s, v_mm)
    arm = (~vertical).astype(np.float64)
    return x, y, arm, total


def resample_complex(distance_mm, current_a, n_points=PATH_POINTS):
    d = np.asarray(distance_mm, dtype=np.float64)
    cur = np.asarray(current_a, dtype=np.complex128)
    if d.ndim != 1 or cur.shape != d.shape or len(d) < 2:
        raise ValueError("distance/current must be matching 1-D arrays with >=2 nodes")
    if not np.isfinite(d).all() or not np.isfinite(cur.real).all() or not np.isfinite(cur.imag).all():
        raise ValueError("non-finite nodal data")
    if np.any(np.diff(d) <= 0):
        raise ValueError("node arclength must be strictly increasing")
    s = np.linspace(0.0, float(d[-1]), n_points, dtype=np.float64)
    re = np.interp(s, d, cur.real)
    im = np.interp(s, d, cur.imag)
    return s, re + 1j * im


def build_features(v_mm, h_mm, f_hz, s_mm, n_points=PATH_POINTS):
    x, y, arm, total = path_geometry(v_mm, h_mm, s_mm)
    wavelength_mm = C0 / float(f_hz) * 1000.0
    # All channels are dimensionless and use fixed physical scales.
    return np.stack([
        np.full(n_points, v_mm / 200.0),
        np.full(n_points, h_mm / 120.0),
        np.full(n_points, np.log10(f_hz / 1e9) / 1.0),
        s_mm / max(total, 1e-9),
        x / 120.0,
        y / 200.0,
        arm,
        np.full(n_points, total / wavelength_mm),
    ]).astype(np.float32)


def main():
    p = argparse.ArgumentParser(description="Generate direct-nodal-current path dataset from the project's thin-wire MoM solver.")
    p.add_argument("--samples", type=int, default=600)
    p.add_argument("--v-min", type=float, default=30.0)
    p.add_argument("--v-max", type=float, default=180.0)
    p.add_argument("--h-min", type=float, default=0.0)
    p.add_argument("--h-max", type=float, default=100.0)
    p.add_argument("--f-min-ghz", type=float, default=0.5)
    p.add_argument("--f-max-ghz", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=20261119)
    p.add_argument("--quadrature-order", type=int, default=8, choices=[8])
    p.add_argument("--max-elements", type=int, default=1200)
    p.add_argument("--wire-radius-mm", type=float, default=1.0)
    p.add_argument("--include-pec-image", action="store_true")
    p.add_argument("--log-frequency", action="store_true")
    p.add_argument("--output", default="data/direct_nodal_path_v1.npz")
    p.add_argument("--allow-unvalidated", action="store_true")
    a = p.parse_args()

    if not a.allow_unvalidated:
        p.error("Solver physical validation is unresolved. Add --allow-unvalidated to explicitly label output experimental.")
    if a.samples < 20:
        p.error("--samples must be >=20")
    if not (0 < a.v_min < a.v_max and 0 <= a.h_min < a.h_max and 0 < a.f_min_ghz < a.f_max_ghz):
        p.error("Invalid parameter ranges")

    # Import the project solver only when dataset generation is executed.
    from physics.thin_wire_mpiemom import (
        build_mesh, solve_mom, reconstruct_nodal_currents,
    )

    rng = np.random.default_rng(a.seed)
    vs = lhs(a.samples, a.v_min, a.v_max, rng)
    hs = lhs(a.samples, a.h_min, a.h_max, rng)
    fs = lhs(a.samples, a.f_min_ghz, a.f_max_ghz, rng, a.log_frequency) * 1e9

    features, targets, params, freqs, zs, conditions = [], [], [], [], [], []
    skipped = []
    start = time.time()

    for i, (v, h, f) in enumerate(zip(vs, hs, fs), 1):
        try:
            wavelength_mm = C0 / f * 1000.0
            segment_mm = min(2.5, wavelength_mm / 20.0)
            estimate = math.ceil(v / segment_mm) + (math.ceil(h / segment_mm) if h > 0 else 0)
            if estimate > a.max_elements:
                raise ValueError(f"estimated elements {estimate} exceeds {a.max_elements}")

            mesh = build_mesh(
                vertical_length_mm=float(v),
                horizontal_length_mm=float(h),
                bend_angle_deg=90.0,
                segment_length_mm=segment_mm,
                wire_radius_mm=a.wire_radius_mm,
            )
            if mesh.n_elements > a.max_elements:
                raise ValueError(f"mesh elements {mesh.n_elements} exceeds {a.max_elements}")

            result = solve_mom(
                mesh,
                frequency_hz=float(f),
                voltage_V=1.0 + 0.0j,
                quadrature_order=a.quadrature_order,
                include_pec_image=a.include_pec_image,
            )
            nodal = np.asarray(reconstruct_nodal_currents(result), dtype=np.complex128)
            xyz = np.asarray([[n.x_m, n.y_m, n.z_m] for n in mesh.nodes], dtype=np.float64) * 1000.0

            # Node order is feed -> vertical bend -> horizontal tip in build_mesh().
            delta = np.diff(xyz, axis=0)
            distance = np.concatenate([[0.0], np.cumsum(np.linalg.norm(delta, axis=1))])
            if len(distance) != len(nodal):
                raise ValueError("mesh node/current length mismatch")
            s, cur = resample_complex(distance, nodal)
            feat = build_features(float(v), float(h), float(f), s)
            zin = complex(result.input_impedance_ohm)
            if not (np.isfinite(feat).all() and np.isfinite(cur.real).all() and
                    np.isfinite(cur.imag).all() and np.isfinite(zin.real) and np.isfinite(zin.imag)):
                raise ValueError("non-finite solver output")

            features.append(feat)
            targets.append(np.stack([cur.real, cur.imag]).astype(np.float32))
            params.append([v, h])
            freqs.append(f)
            zs.append([zin.real, zin.imag])
            conditions.append(float(result.condition_number))
        except Exception as exc:
            skipped.append({"sample": i, "V_mm": float(v), "H_mm": float(h),
                            "frequency_hz": float(f), "reason": str(exc)})

        if i % 10 == 0 or i == a.samples:
            print(f"{i}/{a.samples} solved={len(features)} skipped={len(skipped)} elapsed={time.time()-start:.1f}s", flush=True)

    if len(features) < 20:
        raise RuntimeError(f"Only {len(features)} valid samples; need >=20.")

    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        features=np.asarray(features, dtype=np.float32),
        current_targets_a=np.asarray(targets, dtype=np.float32),
        parameters_mm=np.asarray(params, dtype=np.float32),
        frequencies_hz=np.asarray(freqs, dtype=np.float64),
        impedances_ohm=np.asarray(zs, dtype=np.float64),
        condition_numbers=np.asarray(conditions, dtype=np.float64),
        path_s_normalized=np.linspace(0.0, 1.0, PATH_POINTS, dtype=np.float32),
    )
    metadata = {
        "dataset_type": REPRESENTATION,
        "solver": SOLVER_LABEL,
        "samples_requested": a.samples,
        "samples_written": len(features),
        "samples_skipped": len(skipped),
        "path_points": PATH_POINTS,
        "vertical_range_mm": [a.v_min, a.v_max],
        "horizontal_range_mm": [a.h_min, a.h_max],
        "frequency_range_hz": [a.f_min_ghz * 1e9, a.f_max_ghz * 1e9],
        "wire_radius_mm": a.wire_radius_mm,
        "quadrature_order": a.quadrature_order,
        "include_pec_image": bool(a.include_pec_image),
        "target_source": "reconstruct_nodal_currents(result), linearly resampled in physical arclength; not sampled from the 96x96 raster",
        "feature_channels": ["V/200", "H/120", "log10(f_GHz)", "s/total_length", "x/120", "y/200", "horizontal_arm_flag", "total_length/wavelength"],
        "physical_validation": "NOT_ESTABLISHED",
        "warning": "Direct labels remove 2-D raster target loss but remain labels from this experimental thin-wire solver. Mesh convergence and independent physical validation are still required.",
        "skipped_samples": skipped,
        "runtime_seconds": time.time() - start,
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nWrote: {output.resolve()}")
    print(f"Metadata: {output.with_suffix('.json').resolve()}")
    print("PHYSICAL VALIDATION: NOT ESTABLISHED")


if __name__ == "__main__":
    main()
