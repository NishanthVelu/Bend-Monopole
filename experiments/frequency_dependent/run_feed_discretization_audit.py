"""
Feed discretization sensitivity audit.
Diagnostic only: does not modify the production MoM solver.

Run from the Bend_Monopole_PDE repository root:
    python experiments/frequency_dependent/run_feed_discretization_audit.py

Compares:
  1) Existing point-node delta-gap excitation.
  2) Uniform distributed impressed-field port over a fixed 5 mm physical support.

PEC is disabled in this first experiment to isolate feed discretization.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from physics import thin_wire_mpiemom as mom


# ----------------------------- Fixed experiment -----------------------------
FREQUENCY_HZ = 1.0e9
VOLTAGE_V = 1.0 + 0.0j
VERTICAL_LENGTH_MM = 60.0
HORIZONTAL_LENGTH_MM = 25.0
BEND_ANGLE_DEG = 90.0
WIRE_RADIUS_MM = 1.0
MESH_SIZES_MM = (5.0, 2.5, 1.25)
QUADRATURE_ORDER = 64
INCLUDE_PEC_IMAGE = False

PORT_START_M = 0.0
PORT_SUPPORT_LENGTH_M = 5.0e-3
PORT_INTEGRATION_ORDER = 64
PROFILE_NAME = "uniform_fixed_5mm_support"

# Common physical arclength coordinates for comparing current profiles.
PROFILE_STEP_MM = 0.25

REPO_ROOT = Path.cwd()
OUTPUT_DIR = REPO_ROOT / "experiments" / "frequency_dependent" / "feed_discretization_audits"


def solver_sha256() -> str:
    source_path = Path(mom.__file__).resolve()
    digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    return digest


def uniform_profile(s_m: np.ndarray) -> np.ndarray:
    """Dimensionless, real, constant impressed-field shape on the support."""
    return np.ones_like(s_m, dtype=float)


def relative_residual(Z: np.ndarray, I: np.ndarray, V: np.ndarray) -> float:
    numerator = np.linalg.norm(Z @ I - V)
    denominator = max(float(np.linalg.norm(V)), np.finfo(float).tiny)
    return float(numerator / denominator)


def mesh_arclength_mm(mesh) -> np.ndarray:
    xyz = np.asarray(
        [[node.x_m, node.y_m, node.z_m] for node in mesh.nodes],
        dtype=float,
    )
    increments = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    return np.concatenate(([0.0], np.cumsum(increments))) * 1000.0


def complex_record(value: complex) -> tuple[float, float, float, float]:
    value = complex(value)
    return (
        float(value.real),
        float(value.imag),
        float(abs(value)),
        float(np.degrees(np.angle(value))),
    )


def main() -> None:
    if mom.SOLVER_VERSION != "adjacent-near-singular-pec-vector-v2":
        raise RuntimeError(
            "Unexpected solver version: "
            f"{mom.SOLVER_VERSION!r}. Stop and inspect before running."
        )

    before_hash = solver_sha256()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = OUTPUT_DIR / f"feed_discretization_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)

    port = mom.DistributedFeedPort(
        support_start_m=PORT_START_M,
        support_length_m=PORT_SUPPORT_LENGTH_M,
        raw_profile=uniform_profile,
        profile_name=PROFILE_NAME,
        integration_order=PORT_INTEGRATION_ORDER,
        phasor_convention="peak",
    )

    summary_rows: list[dict] = []
    profile_rows: list[dict] = []
    common_s_mm = np.arange(
        0.0,
        VERTICAL_LENGTH_MM + HORIZONTAL_LENGTH_MM + PROFILE_STEP_MM / 2.0,
        PROFILE_STEP_MM,
    )

    for mesh_size_mm in MESH_SIZES_MM:
        mesh = mom.build_mesh(
            vertical_length_mm=VERTICAL_LENGTH_MM,
            horizontal_length_mm=HORIZONTAL_LENGTH_MM,
            bend_angle_deg=BEND_ANGLE_DEG,
            segment_length_mm=mesh_size_mm,
            wire_radius_mm=WIRE_RADIUS_MM,
        )

        # Both solves use exactly the same mesh, frequency, voltage,
        # quadrature order, geometry and free-space boundary setting.
        cases = (
            ("point_node", None),
            ("distributed_uniform_5mm", port),
        )

        for feed_model, feed_port in cases:
            result = mom.solve_mom(
                mesh,
                frequency_hz=FREQUENCY_HZ,
                voltage_V=VOLTAGE_V,
                quadrature_order=QUADRATURE_ORDER,
                include_pec_image=INCLUDE_PEC_IMAGE,
                feed_port=feed_port,
            )

            zin = complex(result.input_impedance_ohm)
            if feed_model == "point_node":
                measured_port_current = complex(result.feed_current_A)
                work_identity_error = None
                input_power = None
            else:
                if result.port_current_A is None:
                    raise RuntimeError("Distributed solve did not return port_current_A")
                measured_port_current = complex(result.port_current_A)
                work_identity_error = result.port_work_identity_relative_error
                input_power = result.input_power_W

            if abs(measured_port_current) == 0 or not np.isfinite(measured_port_current):
                raise RuntimeError(
                    f"Invalid extracted current for {feed_model}, mesh={mesh_size_mm} mm"
                )

            # Independent check of the solver's reported impedance.
            independently_calculated_zin = VOLTAGE_V / measured_port_current
            zin_consistency = abs(zin - independently_calculated_zin) / max(
                abs(independently_calculated_zin), np.finfo(float).tiny
            )

            residual = relative_residual(result.Z, result.I, result.V)
            s_mesh_mm = mesh_arclength_mm(mesh)
            nodal_current = mom.reconstruct_nodal_currents(result)

            # Interpolate complex current onto a shared physical arclength grid.
            # The final open endpoint is explicitly zero per solver convention.
            current_common = (
                np.interp(common_s_mm, s_mesh_mm, nodal_current.real)
                + 1j * np.interp(common_s_mm, s_mesh_mm, nodal_current.imag)
            )

            r, x, zmag, zphase = complex_record(zin)
            ir, ii, imag, iphase = complex_record(measured_port_current)

            summary_rows.append(
                {
                    "feed_model": feed_model,
                    "mesh_size_mm": mesh_size_mm,
                    "frequency_hz": FREQUENCY_HZ,
                    "vertical_length_mm": VERTICAL_LENGTH_MM,
                    "horizontal_length_mm": HORIZONTAL_LENGTH_MM,
                    "bend_angle_deg": BEND_ANGLE_DEG,
                    "wire_radius_mm": WIRE_RADIUS_MM,
                    "quadrature_order": QUADRATURE_ORDER,
                    "pec_image_enabled": INCLUDE_PEC_IMAGE,
                    "element_count": len(mesh.elements),
                    "unknown_count": len(result.I),
                    "zin_real_ohm": r,
                    "zin_imag_ohm": x,
                    "zin_magnitude_ohm": zmag,
                    "zin_phase_deg": zphase,
                    "extracted_current_real_A": ir,
                    "extracted_current_imag_A": ii,
                    "extracted_current_magnitude_A": imag,
                    "extracted_current_phase_deg": iphase,
                    "feed_node_current_real_A": float(result.feed_current_A.real),
                    "feed_node_current_imag_A": float(result.feed_current_A.imag),
                    "condition_number": float(result.condition_number),
                    "relative_linear_residual": residual,
                    "zin_extraction_relative_check": float(zin_consistency),
                    "port_work_identity_relative_error": work_identity_error,
                    "input_power_W_peak_phasor": input_power,
                    "excitation_mode": result.excitation_mode,
                    "distributed_support_start_m": PORT_START_M if feed_port else None,
                    "distributed_support_length_m": PORT_SUPPORT_LENGTH_M if feed_port else None,
                    "distributed_profile": PROFILE_NAME if feed_port else None,
                    "distributed_normalization_integral": (
                        mom.distributed_port_coefficients(mesh, port)[1]
                        if feed_port else None
                    ),
                }
            )

            for s_mm, current in zip(common_s_mm, current_common):
                profile_rows.append(
                    {
                        "feed_model": feed_model,
                        "mesh_size_mm": mesh_size_mm,
                        "arclength_mm": float(s_mm),
                        "current_real_A": float(current.real),
                        "current_imag_A": float(current.imag),
                        "current_magnitude_A": float(abs(current)),
                        "current_phase_deg": float(np.degrees(np.angle(current))),
                    }
                )

            print(
                f"{feed_model:26s} mesh={mesh_size_mm:5.2f} mm | "
                f"Zin={zin.real: .8f}{zin.imag:+.8f}j ohm | "
                f"|Iport|={abs(measured_port_current):.8e} A | "
                f"cond={result.condition_number:.6g} | residual={residual:.3e}"
            )

    after_hash = solver_sha256()
    if before_hash != after_hash:
        raise RuntimeError(
            "Production solver SHA256 changed during the audit. "
            "Stop and investigate immediately."
        )

    summary_path = run_dir / "feed_discretization_summary.csv"
    profile_path = run_dir / "feed_discretization_current_profiles.csv"
    metadata_path = run_dir / "experiment_metadata.json"

    def write_csv(path: Path, rows: list[dict]) -> None:
        if not rows:
            raise RuntimeError(f"No rows to write: {path}")
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(summary_path, summary_rows)
    write_csv(profile_path, profile_rows)

    metadata = {
        "created_local": datetime.now().astimezone().isoformat(),
        "solver_version": mom.SOLVER_VERSION,
        "solver_sha256_before": before_hash,
        "solver_sha256_after": after_hash,
        "solver_unchanged": before_hash == after_hash,
        "frequency_hz": FREQUENCY_HZ,
        "voltage_V": {"real": VOLTAGE_V.real, "imag": VOLTAGE_V.imag},
        "geometry": {
            "vertical_length_mm": VERTICAL_LENGTH_MM,
            "horizontal_length_mm": HORIZONTAL_LENGTH_MM,
            "bend_angle_deg": BEND_ANGLE_DEG,
            "wire_radius_mm": WIRE_RADIUS_MM,
        },
        "mesh_sizes_mm": list(MESH_SIZES_MM),
        "quadrature_order": QUADRATURE_ORDER,
        "pec_image_enabled": INCLUDE_PEC_IMAGE,
        "feed_models": [
            "point_node",
            {
                "name": "distributed_uniform_5mm",
                "support_start_m": PORT_START_M,
                "support_length_m": PORT_SUPPORT_LENGTH_M,
                "profile": PROFILE_NAME,
                "integration_order": PORT_INTEGRATION_ORDER,
                "phasor_convention": "peak",
                "physical_model_status": "synthetic numerical diagnostic; not coaxial feed validation",
            },
        ],
        "current_profile_common_grid_step_mm": PROFILE_STEP_MM,
        "row_counts": {
            "summary": len(summary_rows),
            "current_profiles": len(profile_rows),
        },
        "interpretation_limitations": [
            "This compares feed discretizations, not independent physical feed models.",
            "The distributed port is a fixed-support impressed-field diagnostic.",
            "A small linear residual verifies the assembled linear solve, not EFIE physical accuracy.",
            "PEC image is disabled; conclusions do not validate the PEC boundary formulation.",
            "Mesh convergence must be assessed separately for each feed model.",
        ],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nAUDIT COMPLETE")
    print("Output directory:", run_dir)
    print("Summary CSV:", summary_path)
    print("Current profiles CSV:", profile_path)
    print("Metadata:", metadata_path)
    print("Production solver unchanged:", before_hash == after_hash)
    print("SHA256:", after_hash)


if __name__ == "__main__":
    main()
