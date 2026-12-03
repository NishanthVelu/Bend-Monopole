"""
Uniform-mesh convergence and graded-feed candidate comparison.

Place at:
  experiments/frequency_dependent/run_uniform_mesh_convergence_audit.py

Run from the repository root:
  python experiments/frequency_dependent/run_uniform_mesh_convergence_audit.py

The production solver is imported only; it is never edited. Outputs are
written to a unique timestamped directory. No existing outputs are overwritten.

Important: the finest uniform mesh (0.5 mm) is a numerical comparison
reference, not independently validated ground truth. This audit evaluates
discretization stability, not physical accuracy.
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

# Fixed physical/numerical settings: held constant across every case.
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

REGIONS_MM = {
    "feed_0_5mm": (0.0, 5.0),
    "vertical_5_55mm": (5.0, 55.0),
    "bend_55_65mm": (55.0, 65.0),
    "horizontal_65_85mm": (65.0, 85.0),
}

CASES = [
    {"name": "uniform_1p25mm", "kind": "uniform", "step_mm": 1.25},
    {"name": "uniform_0p8333mm", "kind": "uniform", "step_mm": 60.0 / 72.0},
    {"name": "uniform_0p625mm", "kind": "uniform", "step_mm": 0.625},
    {"name": "uniform_0p5mm_reference", "kind": "uniform", "step_mm": 0.5},
    {"name": "graded_C_feed_0p625mm", "kind": "feed_graded", "feed_step_mm": 0.625},
    {"name": "graded_E_feed_0p5mm", "kind": "feed_graded", "feed_step_mm": 0.5},
]


def uniform_steps(length_mm: float, target_step_mm: float) -> list[float]:
    n = int(np.ceil(length_mm / target_step_mm - 1e-12))
    if n < 1:
        raise ValueError("A mesh interval must contain at least one element")
    return [float(length_mm / n)] * n


def graded_transition_steps(
    length_mm: float, first_scale_mm: float, last_scale_mm: float
) -> list[float]:
    # A geometric progression is normalized to fill the transition exactly.
    n = max(4, int(np.ceil(length_mm / ((first_scale_mm + last_scale_mm) / 2.0))))
    raw = np.geomspace(first_scale_mm, last_scale_mm, num=n, dtype=float)
    steps = raw * (length_mm / float(np.sum(raw)))
    steps[-1] += length_mm - float(np.sum(steps))
    if np.any(steps <= 0):
        raise ValueError("Invalid graded transition")
    return [float(x) for x in steps]


def cumulative_nodes(steps: list[float]) -> np.ndarray:
    if not steps or any(x <= 0 for x in steps):
        raise ValueError("Mesh steps must be positive")
    values = [0.0]
    for step in steps:
        values.append(values[-1] + float(step))
    return np.asarray(values, dtype=float)


def make_mesh(case: dict) -> ThinWireMesh:
    v = VERTICAL_LENGTH_MM
    h = HORIZONTAL_LENGTH_MM

    if case["kind"] == "uniform":
        vsteps = uniform_steps(v, case["step_mm"])
        hsteps = uniform_steps(h, case["step_mm"])
    elif case["kind"] == "feed_graded":
        fine = float(case["feed_step_mm"])
        vsteps = (
            uniform_steps(FEED_SUPPORT_MM, fine)
            + graded_transition_steps(TRANSITION_LENGTH_MM, fine, COARSE_MM)
            + uniform_steps(v - FEED_SUPPORT_MM - TRANSITION_LENGTH_MM, COARSE_MM)
        )
        hsteps = uniform_steps(h, COARSE_MM)
    else:
        raise ValueError(f"Unsupported mesh kind: {case['kind']}")

    yvals = cumulative_nodes(vsteps)
    xvals = cumulative_nodes(hsteps)
    yvals[-1] = v
    xvals[-1] = h
    if np.any(np.diff(yvals) <= 0) or np.any(np.diff(xvals) <= 0):
        raise ValueError("Mesh coordinates must be strictly increasing")

    nodes: list[WireNode] = []
    elements: list[WireElement] = []

    def add_node(x_mm: float, y_mm: float) -> int:
        idx = len(nodes)
        nodes.append(WireNode(idx, x_mm * 1e-3, y_mm * 1e-3, 0.0))
        return idx

    def add_element(start_idx: int, end_idx: int) -> None:
        a, b = nodes[start_idx], nodes[end_idx]
        dx, dy, dz = b.x_m - a.x_m, b.y_m - a.y_m, b.z_m - a.z_m
        length = float(np.sqrt(dx * dx + dy * dy + dz * dz))
        if length <= 0:
            raise ValueError("Zero-length element")
        elements.append(WireElement(
            len(elements), start_idx, end_idx, length,
            dx / length, dy / length, dz / length
        ))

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


def interp_complex(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    return np.interp(x, xp, fp.real) + 1j * np.interp(x, xp, fp.imag)


def rel_l2_percent(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), np.finfo(float).tiny) * 100.0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    root = Path.cwd()
    solver_path = root / "physics" / "thin_wire_mpiemom.py"
    if not solver_path.is_file():
        raise FileNotFoundError(
            "Run from repository root; expected production solver at " + str(solver_path)
        )

    output_root = (
        root / "experiments" / "frequency_dependent"
        / "uniform_mesh_convergence_audits"
    )
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = output_root / f"uniform_mesh_convergence_{stamp}"
    out.mkdir(parents=False, exist_ok=False)

    hash_before = sha256_file(solver_path)
    port = DistributedFeedPort(
        support_start_m=0.0,
        support_length_m=FEED_SUPPORT_MM * 1e-3,
        raw_profile=lambda s: np.ones_like(s, dtype=float),
        profile_name=FEED_PROFILE_NAME,
        integration_order=64,
        phasor_convention="peak",
    )

    print("=" * 96)
    print("UNIFORM MESH CONVERGENCE / GRADED-FEED CANDIDATE AUDIT — PEC ON")
    print("=" * 96)
    print(
        f"Frequency={FREQUENCY_HZ/1e9:.3f} GHz | Geometry={VERTICAL_LENGTH_MM:g}"
        f"+{HORIZONTAL_LENGTH_MM:g} mm | Q{QUADRATURE_ORDER} | PEC={INCLUDE_PEC_IMAGE}"
    )
    print(f"Feed={FEED_PROFILE_NAME}, support={FEED_SUPPORT_MM:g} mm")
    print(f"Output: {out}")

    solved: dict[str, dict] = {}
    summary_rows: list[dict] = []
    profile_rows: list[dict] = []
    element_rows: list[dict] = []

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
        lengths = np.asarray([e.length_m * 1e3 for e in mesh.elements])

        solved[name] = {
            "mesh": mesh, "result": result, "arc": arc, "currents": currents,
            "lengths": lengths, "case": case,
        }

        summary_rows.append({
            "mesh_case": name,
            "mesh_kind": case["kind"],
            "nominal_step_mm": case.get("step_mm", case.get("feed_step_mm", "")),
            "n_elements": mesh.n_elements,
            "n_nodes": mesh.n_nodes,
            "min_element_mm": float(lengths.min()),
            "max_element_mm": float(lengths.max()),
            "mean_element_mm": float(lengths.mean()),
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

        for idx, (element, length) in enumerate(zip(mesh.elements, lengths)):
            element_rows.append({
                "mesh_case": name,
                "element_index": idx,
                "start_node": element.start_node,
                "end_node": element.end_node,
                "length_mm": float(length),
                "start_arclength_mm": float(arc[idx]),
                "end_arclength_mm": float(arc[idx + 1]),
                "midpoint_arclength_mm": float((arc[idx] + arc[idx + 1]) / 2.0),
            })

        for s, current in zip(arc, currents):
            profile_rows.append({
                "mesh_case": name,
                "arclength_mm": float(s),
                "current_real_A": float(current.real),
                "current_imag_A": float(current.imag),
                "current_magnitude_A": float(abs(current)),
                "current_phase_deg": float(np.angle(current, deg=True)) if abs(current) else 0.0,
            })

        print(
            f"{name:29s} elements={mesh.n_elements:3d} "
            f"min/max={lengths.min():.4f}/{lengths.max():.4f} mm "
            f"Zin={result.input_impedance_ohm.real:+.6f}"
            f"{result.input_impedance_ohm.imag:+.6f}j ohm "
            f"cond={result.condition_number:.4e} residual={residual:.3e}"
        )

    # Common arclength sampling avoids comparing arrays of different lengths.
    sample_s = np.linspace(0.0, VERTICAL_LENGTH_MM + HORIZONTAL_LENGTH_MM, 3401)
    finest_name = "uniform_0p5mm_reference"
    finest = solved[finest_name]
    finest_i = interp_complex(sample_s, finest["arc"], finest["currents"])
    z_finest = finest["result"].input_impedance_ohm

    error_rows: list[dict] = []
    for case in CASES:
        name = case["name"]
        item = solved[name]
        current = interp_complex(sample_s, item["arc"], item["currents"])
        z = item["result"].input_impedance_ohm
        row = {
            "mesh_case": name,
            "reference_mesh": finest_name,
            "global_complex_current_relative_l2_percent": rel_l2_percent(current, finest_i),
            "zin_complex_delta_vs_0p5mm_percent": float(abs(z-z_finest) / abs(z_finest) * 100.0),
        }
        for region, (lo, hi) in REGIONS_MM.items():
            mask = (sample_s >= lo) & (sample_s <= hi)
            row[f"{region}_complex_l2_percent"] = rel_l2_percent(current[mask], finest_i[mask])
        error_rows.append(row)

    # Successive uniform-mesh changes: useful convergence diagnostics, not a
    # substitute for a proven asymptotic convergence study.
    uniform_names = [
        "uniform_1p25mm", "uniform_0p8333mm",
        "uniform_0p625mm", "uniform_0p5mm_reference",
    ]
    convergence_rows: list[dict] = []
    for coarse_name, fine_name in zip(uniform_names[:-1], uniform_names[1:]):
        coarse, fine = solved[coarse_name], solved[fine_name]
        ci = interp_complex(sample_s, coarse["arc"], coarse["currents"])
        fi = interp_complex(sample_s, fine["arc"], fine["currents"])
        zc = coarse["result"].input_impedance_ohm
        zf = fine["result"].input_impedance_ohm
        convergence_rows.append({
            "coarser_mesh": coarse_name,
            "finer_mesh": fine_name,
            "coarser_elements": coarse["mesh"].n_elements,
            "finer_elements": fine["mesh"].n_elements,
            "zin_complex_relative_change_percent": float(abs(zf-zc) / abs(zf) * 100.0),
            "current_profile_complex_relative_l2_percent": rel_l2_percent(ci, fi),
            "coarser_zin_real_ohm": float(zc.real),
            "coarser_zin_imag_ohm": float(zc.imag),
            "finer_zin_real_ohm": float(zf.real),
            "finer_zin_imag_ohm": float(zf.imag),
        })

    hash_after = sha256_file(solver_path)
    metadata = {
        "experiment": "uniform_mesh_convergence_and_graded_feed_candidate_audit",
        "timestamp": stamp,
        "solver_version": SOLVER_VERSION,
        "solver_sha256_before": hash_before,
        "solver_sha256_after": hash_after,
        "solver_unchanged": hash_before == hash_after,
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
        "cases": CASES,
        "reference_note": "Uniform 0.5 mm is a numerical comparison reference, not validated ground truth.",
        "feed_port_note": "Synthetic fixed-support work-conjugate port; not a coaxial feed model.",
        "region_definitions_arclength_mm": REGIONS_MM,
        "limitations": [
            "Thin-wire equivalent-radius model, not finite-width strip EFIE.",
            "PEC image formulation is not independently physically validated.",
            "Small linear residuals do not establish physical correctness.",
            "Finite mesh comparisons do not establish asymptotic convergence.",
            "Uniform 0.5 mm is a comparison reference, not independently validated ground truth.",
        ],
    }

    write_csv(out / "uniform_mesh_summary.csv", summary_rows)
    write_csv(out / "uniform_mesh_current_profiles.csv", profile_rows)
    write_csv(out / "uniform_mesh_profile_errors_vs_0p5mm.csv", error_rows)
    write_csv(out / "uniform_mesh_successive_convergence.csv", convergence_rows)
    write_csv(out / "uniform_mesh_element_lengths.csv", element_rows)
    (out / "experiment_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if not metadata["solver_unchanged"]:
        raise RuntimeError("Production solver hash changed during the audit.")

    print("\nERRORS VS UNIFORM 0.5 mm REFERENCE (REFERENCE ONLY)")
    for row in error_rows:
        print(
            f"{row['mesh_case']:29s} "
            f"global={row['global_complex_current_relative_l2_percent']:.4f}% "
            f"feed={row['feed_0_5mm_complex_l2_percent']:.4f}% "
            f"bend={row['bend_55_65mm_complex_l2_percent']:.4f}% "
            f"horizontal={row['horizontal_65_85mm_complex_l2_percent']:.4f}% "
            f"dZ={row['zin_complex_delta_vs_0p5mm_percent']:.4f}%"
        )

    print("\nSUCCESSIVE UNIFORM-MESH CHANGES")
    for row in convergence_rows:
        print(
            f"{row['coarser_mesh']} -> {row['finer_mesh']}: "
            f"dZ={row['zin_complex_relative_change_percent']:.4f}% "
            f"current-profile change={row['current_profile_complex_relative_l2_percent']:.4f}%"
        )

    print("\nSolver unchanged:", metadata["solver_unchanged"])
    print("Saved:", out)
    print("No existing project files or outputs were overwritten.")


if __name__ == "__main__":
    main()
