"""
Controlled feed-mesh refinement and transition audit for Bent_Monopole_PDE.

Place this file at:
  experiments/frequency_dependent/run_controlled_feed_mesh_audit.py

Run from the repository root:
  python experiments/frequency_dependent/run_controlled_feed_mesh_audit.py

The production solver is imported but never modified. Each run writes to a
new timestamped directory. No existing project outputs are overwritten.

This is a numerical discretization-sensitivity experiment, not independent
physical validation. The 5 mm distributed port is a synthetic diagnostic
port, not a validated coaxial-feed model.
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from physics.thin_wire_mpiemom import (
    WireNode,
    WireElement,
    ThinWireMesh,
    DistributedFeedPort,
    solve_mom,
    reconstruct_nodal_currents,
    SOLVER_VERSION,
)

# ----------------------------- Fixed physics -----------------------------
FREQUENCY_HZ = 1.0e9
VERTICAL_LENGTH_MM = 60.0
HORIZONTAL_LENGTH_MM = 25.0
BEND_ANGLE_DEG = 90.0
WIRE_RADIUS_MM = 1.0
QUADRATURE_ORDER = 32
INCLUDE_PEC_IMAGE = True
IMAGE_SCALAR_SIGN = -1.0
VOLTAGE_V = 1.0 + 0.0j

FEED_SUPPORT_MM = 5.0
FEED_PROFILE_NAME = "uniform_fixed_5mm"
COARSE_MM = 2.5
TRANSITION_LENGTH_MM = 5.0

# The same arclength regions are used for every mesh.
REGIONS_MM = {
    "feed_0_5mm": (0.0, 5.0),
    "vertical_5_55mm": (5.0, 55.0),
    "bend_55_65mm": (55.0, 65.0),
    "horizontal_65_85mm": (65.0, 85.0),
}

# Cases requested in the controlled experiment, plus comparison controls.
CASES = [
    {"name": "uniform_2p5mm_control", "kind": "uniform", "step_mm": 2.5},
    {"name": "uniform_1p25mm_reference", "kind": "uniform", "step_mm": 1.25},
    {"name": "A_feed_1p25_abrupt", "kind": "feed_abrupt", "feed_step_mm": 1.25},
    {"name": "B_feed_0p833_graded", "kind": "feed_graded", "feed_step_mm": 5.0 / 6.0},
    {"name": "C_feed_0p625_graded", "kind": "feed_graded", "feed_step_mm": 0.625},
    {"name": "D_feed_0p625_abrupt", "kind": "feed_abrupt", "feed_step_mm": 0.625},
    {"name": "E_feed_0p5_graded", "kind": "feed_graded", "feed_step_mm": 0.5},
]


def uniform_steps(length_mm: float, target_step_mm: float) -> list[float]:
    """Partition a length into equal elements no longer than target_step_mm."""
    n = int(np.ceil(length_mm / target_step_mm - 1e-12))
    if n < 1:
        raise ValueError("A mesh interval must contain at least one element")
    return [float(length_mm / n)] * n


def graded_transition_steps(
    length_mm: float, first_scale_mm: float, last_scale_mm: float
) -> list[float]:
    """
    Create a monotone geometric-style transition over a fixed interval.

    The raw geometric sequence is normalized to sum exactly to length_mm.
    Actual element lengths are recorded in the output so the transition is
    auditable rather than assumed from its nominal endpoints.
    """
    if length_mm <= 0:
        return []
    if first_scale_mm <= 0 or last_scale_mm <= 0:
        raise ValueError("Transition scales must be positive")
    n = max(4, int(np.ceil(length_mm / max((first_scale_mm + last_scale_mm) / 2, 1e-12))))
    raw = np.geomspace(first_scale_mm, last_scale_mm, num=n, dtype=float)
    steps = raw * (length_mm / float(np.sum(raw)))
    # Correct floating-point accumulation at the final element.
    steps[-1] += length_mm - float(np.sum(steps))
    if np.any(steps <= 0):
        raise ValueError("Invalid graded transition element length")
    return [float(v) for v in steps]


def cumulative_nodes(steps: list[float], start_mm: float = 0.0) -> np.ndarray:
    if not steps or any(v <= 0 for v in steps):
        raise ValueError("Mesh step list must contain positive values")
    vals = [float(start_mm)]
    for step in steps:
        vals.append(vals[-1] + float(step))
    return np.asarray(vals, dtype=float)


def arm_nodes_from_steps(steps: list[float], expected_length_mm: float) -> np.ndarray:
    vals = cumulative_nodes(steps)
    # Snap the endpoint to its exact intended coordinate, avoiding accumulated
    # floating-point drift while preserving all preceding element lengths.
    vals[-1] = float(expected_length_mm)
    if not np.isclose(vals[-1], expected_length_mm, atol=1e-9):
        raise ValueError("Arm mesh does not terminate at the requested length")
    if np.any(np.diff(vals) <= 0):
        raise ValueError("Mesh coordinates are not strictly increasing")
    return vals


def make_mesh(case: dict) -> ThinWireMesh:
    """Construct a custom nonuniform mesh using the solver's public dataclasses."""
    v = VERTICAL_LENGTH_MM
    h = HORIZONTAL_LENGTH_MM
    kind = case["kind"]

    if kind == "uniform":
        vertical_steps = uniform_steps(v, case["step_mm"])
        horizontal_steps = uniform_steps(h, case["step_mm"])
    elif kind in ("feed_abrupt", "feed_graded"):
        fine = float(case["feed_step_mm"])
        feed_steps = uniform_steps(FEED_SUPPORT_MM, fine)
        remaining_vertical = v - FEED_SUPPORT_MM

        if kind == "feed_abrupt":
            vertical_steps = feed_steps + uniform_steps(remaining_vertical, COARSE_MM)
        else:
            transition = graded_transition_steps(
                TRANSITION_LENGTH_MM, fine, COARSE_MM
            )
            far_vertical = v - FEED_SUPPORT_MM - TRANSITION_LENGTH_MM
            vertical_steps = (
                feed_steps
                + transition
                + uniform_steps(far_vertical, COARSE_MM)
            )
        horizontal_steps = uniform_steps(h, COARSE_MM)
    else:
        raise ValueError(f"Unknown case kind: {kind}")

    yvals = arm_nodes_from_steps(vertical_steps, v)
    xvals = arm_nodes_from_steps(horizontal_steps, h)

    nodes: list[WireNode] = []
    elements: list[WireElement] = []

    def add_node(x_mm: float, y_mm: float) -> int:
        idx = len(nodes)
        nodes.append(WireNode(idx, x_mm * 1e-3, y_mm * 1e-3, 0.0))
        return idx

    def add_element(start_idx: int, end_idx: int) -> None:
        a, b = nodes[start_idx], nodes[end_idx]
        dx = b.x_m - a.x_m
        dy = b.y_m - a.y_m
        dz = b.z_m - a.z_m
        length = float(np.sqrt(dx * dx + dy * dy + dz * dz))
        if length <= 0:
            raise ValueError("Zero-length element")
        elements.append(
            WireElement(
                len(elements), start_idx, end_idx, length,
                dx / length, dy / length, dz / length
            )
        )

    vertical_ids = [add_node(0.0, float(y)) for y in yvals]
    for a, b in zip(vertical_ids[:-1], vertical_ids[1:]):
        add_element(a, b)

    previous = vertical_ids[-1]
    for x in xvals[1:]:
        current = add_node(float(x), v)
        add_element(previous, current)
        previous = current

    return ThinWireMesh(
        nodes=nodes,
        elements=elements,
        feed_node=0,
        open_end_node=len(nodes) - 1,
        radius_m=WIRE_RADIUS_MM * 1e-3,
    )


def arc_coordinates_mm(mesh: ThinWireMesh) -> np.ndarray:
    xyz = np.asarray([[n.x_m, n.y_m, n.z_m] for n in mesh.nodes], dtype=float)
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))] * 1e3


def relative_complex_l2(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(b))
    return float(np.linalg.norm(a - b) / max(denom, np.finfo(float).tiny) * 100.0)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    repo_root = Path.cwd()
    solver_path = repo_root / "physics" / "thin_wire_mpiemom.py"
    if not solver_path.is_file():
        raise FileNotFoundError(
            "Run this script from the Bend_Monopole_PDE repository root; "
            f"expected {solver_path}"
        )

    output_root = (
        repo_root / "experiments" / "frequency_dependent"
        / "controlled_feed_mesh_audits"
    )
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = output_root / f"controlled_feed_mesh_{stamp}"
    output_dir.mkdir(parents=False, exist_ok=False)

    solver_hash_before = sha256_file(solver_path)
    port = DistributedFeedPort(
        support_start_m=0.0,
        support_length_m=FEED_SUPPORT_MM * 1e-3,
        raw_profile=lambda s: np.ones_like(s, dtype=float),
        profile_name=FEED_PROFILE_NAME,
        integration_order=64,
        phasor_convention="peak",
    )

    print("=" * 96)
    print("CONTROLLED FEED-MESH REFINEMENT / TRANSITION AUDIT — PEC ON")
    print("=" * 96)
    print(
        f"Frequency={FREQUENCY_HZ/1e9:.3f} GHz | Geometry={VERTICAL_LENGTH_MM:g}"
        f"+{HORIZONTAL_LENGTH_MM:g} mm | Q{QUADRATURE_ORDER} | PEC={INCLUDE_PEC_IMAGE}"
    )
    print(
        f"Feed support={FEED_SUPPORT_MM:g} mm | transition length={TRANSITION_LENGTH_MM:g} mm"
        f" | coarse target={COARSE_MM:g} mm"
    )
    print(f"Output: {output_dir}")

    solved: dict[str, dict] = {}
    summary_rows: list[dict] = []
    profile_rows: list[dict] = []
    mesh_element_rows: list[dict] = []

    for case in CASES:
        name = case["name"]
        mesh = make_mesh(case)
        result = solve_mom(
            mesh,
            frequency_hz=FREQUENCY_HZ,
            voltage_V=VOLTAGE_V,
            quadrature_order=QUADRATURE_ORDER,
            include_pec_image=INCLUDE_PEC_IMAGE,
            image_scalar_sign=IMAGE_SCALAR_SIGN,
            feed_port=port,
        )
        residual = float(
            np.linalg.norm(result.Z @ result.I - result.V)
            / max(np.linalg.norm(result.V), np.finfo(float).tiny)
        )
        currents = reconstruct_nodal_currents(result)
        arc = arc_coordinates_mm(mesh)
        element_lengths = np.asarray([e.length_m * 1e3 for e in mesh.elements], dtype=float)

        solved[name] = {
            "arc": arc, "currents": currents, "result": result,
            "mesh": mesh, "case": case,
        }

        summary_rows.append({
            "mesh_case": name,
            "mesh_kind": case["kind"],
            "nominal_feed_step_mm": case.get("feed_step_mm", case.get("step_mm", "")),
            "transition_length_mm": (
                TRANSITION_LENGTH_MM if case["kind"] == "feed_graded" else 0.0
            ),
            "n_elements": mesh.n_elements,
            "n_nodes": mesh.n_nodes,
            "min_element_mm": float(np.min(element_lengths)),
            "max_element_mm": float(np.max(element_lengths)),
            "mean_element_mm": float(np.mean(element_lengths)),
            "zin_real_ohm": float(result.input_impedance_ohm.real),
            "zin_imag_ohm": float(result.input_impedance_ohm.imag),
            "zin_magnitude_ohm": float(abs(result.input_impedance_ohm)),
            "port_current_real_A": float(result.port_current_A.real),
            "port_current_imag_A": float(result.port_current_A.imag),
            "port_current_magnitude_A": float(abs(result.port_current_A)),
            "condition_number_2": float(result.condition_number),
            "relative_linear_residual": residual,
            "port_work_identity_relative_error": float(result.port_work_identity_relative_error),
            "input_power_W": float(result.input_power_W),
        })

        for idx, (element, length_mm) in enumerate(zip(mesh.elements, element_lengths)):
            mesh_element_rows.append({
                "mesh_case": name,
                "element_index": idx,
                "start_node": element.start_node,
                "end_node": element.end_node,
                "length_mm": float(length_mm),
                "midpoint_arclength_mm": float((arc[idx] + arc[idx + 1]) / 2.0),
            })

        for s_mm, current in zip(arc, currents):
            profile_rows.append({
                "mesh_case": name,
                "arclength_mm": float(s_mm),
                "current_real_A": float(current.real),
                "current_imag_A": float(current.imag),
                "current_magnitude_A": float(abs(current)),
                "current_phase_deg": (
                    float(np.angle(current, deg=True)) if abs(current) > 0 else 0.0
                ),
            })

        print(
            f"{name:29s} elements={mesh.n_elements:3d} "
            f"min/max={np.min(element_lengths):.4f}/{np.max(element_lengths):.4f} mm "
            f"Zin={result.input_impedance_ohm.real:+.6f}"
            f"{result.input_impedance_ohm.imag:+.6f}j ohm "
            f"cond={result.condition_number:.4e} residual={residual:.3e}"
        )

    # Uniform 1.25 mm is a numerical comparison reference only.
    reference_name = "uniform_1p25mm_reference"
    ref = solved[reference_name]
    common_s = np.linspace(0.0, VERTICAL_LENGTH_MM + HORIZONTAL_LENGTH_MM, 1701)
    ref_i = np.interp(common_s, ref["arc"], ref["currents"].real) + 1j * np.interp(
        common_s, ref["arc"], ref["currents"].imag
    )

    error_rows: list[dict] = []
    zref = ref["result"].input_impedance_ohm
    for case in CASES:
        name = case["name"]
        item = solved[name]
        current_i = np.interp(common_s, item["arc"], item["currents"].real) + 1j * np.interp(
            common_s, item["arc"], item["currents"].imag
        )
        row = {
            "mesh_case": name,
            "reference_mesh": reference_name,
            "global_complex_current_relative_l2_percent": relative_complex_l2(current_i, ref_i),
        }
        for region, (lo, hi) in REGIONS_MM.items():
            mask = (common_s >= lo) & (common_s <= hi)
            row[f"{region}_complex_l2_percent"] = relative_complex_l2(
                current_i[mask], ref_i[mask]
            )
        z = item["result"].input_impedance_ohm
        row["zin_complex_delta_vs_reference_percent"] = float(
            abs(z - zref) / max(abs(zref), np.finfo(float).tiny) * 100.0
        )
        error_rows.append(row)

    solver_hash_after = sha256_file(solver_path)
    metadata = {
        "experiment": "controlled_feed_mesh_refinement_transition_audit",
        "timestamp": stamp,
        "solver_version": SOLVER_VERSION,
        "solver_sha256_before": solver_hash_before,
        "solver_sha256_after": solver_hash_after,
        "solver_unchanged": solver_hash_before == solver_hash_after,
        "frequency_hz": FREQUENCY_HZ,
        "vertical_length_mm": VERTICAL_LENGTH_MM,
        "horizontal_length_mm": HORIZONTAL_LENGTH_MM,
        "bend_angle_deg": BEND_ANGLE_DEG,
        "wire_radius_mm": WIRE_RADIUS_MM,
        "quadrature_order": QUADRATURE_ORDER,
        "include_pec_image": INCLUDE_PEC_IMAGE,
        "image_scalar_sign": IMAGE_SCALAR_SIGN,
        "feed_model": FEED_PROFILE_NAME,
        "feed_support_mm": FEED_SUPPORT_MM,
        "transition_length_mm": TRANSITION_LENGTH_MM,
        "coarse_target_step_mm": COARSE_MM,
        "case_definitions": CASES,
        "reference_note": "Uniform 1.25 mm is a numerical comparison reference, not validated ground truth.",
        "feed_port_note": "Synthetic fixed-support work-conjugate port; not a coaxial feed model.",
        "region_definitions_arclength_mm": REGIONS_MM,
        "limitations": [
            "Thin-wire equivalent-radius model, not finite-width strip EFIE.",
            "PEC image formulation is not independently physically validated.",
            "A small linear residual is not evidence of physical correctness.",
            "Mesh grading is a discretization sensitivity test, not a proven accuracy improvement.",
            "The uniform 1.25 mm comparison mesh is not independently validated ground truth.",
        ],
    }

    write_csv(output_dir / "controlled_feed_mesh_summary.csv", summary_rows)
    write_csv(output_dir / "controlled_feed_mesh_current_profiles.csv", profile_rows)
    write_csv(output_dir / "controlled_feed_mesh_profile_errors.csv", error_rows)
    write_csv(output_dir / "controlled_feed_mesh_element_lengths.csv", mesh_element_rows)
    (output_dir / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    if not metadata["solver_unchanged"]:
        raise RuntimeError(
            "Production solver hash changed during the audit; stop and investigate."
        )

    print("\nPROFILE / IMPEDANCE ERRORS VS UNIFORM 1.25 mm (REFERENCE ONLY)")
    for row in error_rows:
        print(
            f"{row['mesh_case']:29s} "
            f"global={row['global_complex_current_relative_l2_percent']:.4f}% "
            f"feed={row['feed_0_5mm_complex_l2_percent']:.4f}% "
            f"bend={row['bend_55_65mm_complex_l2_percent']:.4f}% "
            f"horizontal={row['horizontal_65_85mm_complex_l2_percent']:.4f}% "
            f"dZ={row['zin_complex_delta_vs_reference_percent']:.4f}%"
        )

    print("\nSolver unchanged:", metadata["solver_unchanged"])
    print("Saved:", output_dir)
    print("No existing project files or outputs were overwritten.")


if __name__ == "__main__":
    main()
