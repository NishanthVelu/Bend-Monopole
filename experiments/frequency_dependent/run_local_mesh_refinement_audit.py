"""
Non-destructive local-mesh refinement audit for Bent_Monopole_PDE.

Place this file at:
  experiments/frequency_dependent/run_local_mesh_refinement_audit.py

Run from the repository root:
  python experiments/frequency_dependent/run_local_mesh_refinement_audit.py

The production solver is imported but never modified. Outputs are written to a
new timestamped directory under:
  experiments/frequency_dependent/local_mesh_refinement_audits/

This is a numerical mesh-sensitivity experiment, not independent physical
validation. The 5 mm distributed port is the project's existing synthetic
work-conjugate diagnostic port; it is not a validated coax/feed model.
"""
from __future__ import annotations

import csv
import json
import hashlib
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

# ----------------------------- Fixed case -----------------------------
FREQUENCY_HZ = 1.0e9
VERTICAL_LENGTH_MM = 60.0
HORIZONTAL_LENGTH_MM = 25.0
WIRE_RADIUS_MM = 1.0
BEND_ANGLE_DEG = 90.0
QUADRATURE_ORDER = 32
INCLUDE_PEC_IMAGE = True
IMAGE_SCALAR_SIGN = -1.0
VOLTAGE_V = 1.0 + 0.0j

COARSE_MM = 2.5
FINE_MM = 1.25
LOCAL_MM = 0.625
FEED_SUPPORT_MM = 5.0
FEED_PROFILE_NAME = "uniform_fixed_5mm"

# Region boundaries are measured along conductor arclength:
# feed [0,5], vertical [5,55], bend [55,65], horizontal [65,85].
REGIONS_MM = {
    "feed_0_5mm": (0.0, 5.0),
    "vertical_5_55mm": (5.0, 55.0),
    "bend_55_65mm": (55.0, 65.0),
    "horizontal_65_85mm": (65.0, 85.0),
}


def axis_nodes(length_mm: float, zones: list[tuple[float, float, float]]) -> np.ndarray:
    """Generate exact zone endpoints and uniform subdivisions per zone."""
    vals = [0.0]
    for start, stop, step in zones:
        if not np.isclose(vals[-1], start, atol=1e-10):
            raise ValueError(f"Non-contiguous mesh zones: {vals[-1]} != {start}")
        n = int(np.ceil((stop - start) / step))
        part = np.linspace(start, stop, n + 1)[1:]
        vals.extend(float(v) for v in part)
    arr = np.asarray(vals, dtype=float)
    if not np.isclose(arr[0], 0.0) or not np.isclose(arr[-1], length_mm):
        raise ValueError("Axis nodes do not span the requested arm length")
    if np.any(np.diff(arr) <= 0):
        raise ValueError("Mesh nodes are not strictly increasing")
    return arr


def make_mesh(kind: str) -> ThinWireMesh:
    """Construct a solver-compatible nonuniform mesh without editing solver."""
    v = VERTICAL_LENGTH_MM
    h = HORIZONTAL_LENGTH_MM

    if kind == "uniform_2p5mm":
        vz = [(0.0, v, COARSE_MM)]
        hz = [(0.0, h, COARSE_MM)]
    elif kind == "uniform_1p25mm":
        vz = [(0.0, v, FINE_MM)]
        hz = [(0.0, h, FINE_MM)]
    elif kind == "feed_local":
        vz = [(0.0, 5.0, LOCAL_MM), (5.0, v, COARSE_MM)]
        hz = [(0.0, h, COARSE_MM)]
    elif kind == "bend_local":
        vz = [(0.0, 55.0, COARSE_MM), (55.0, v, LOCAL_MM)]
        hz = [(0.0, 5.0, LOCAL_MM), (5.0, h, COARSE_MM)]
    elif kind == "feed_and_bend_local":
        vz = [
            (0.0, 5.0, LOCAL_MM),
            (5.0, 55.0, COARSE_MM),
            (55.0, v, LOCAL_MM),
        ]
        hz = [(0.0, 5.0, LOCAL_MM), (5.0, h, COARSE_MM)]
    else:
        raise ValueError(f"Unknown mesh kind: {kind}")

    yvals = axis_nodes(v, vz)
    xvals = axis_nodes(h, hz)

    nodes: list[WireNode] = []
    elements: list[WireElement] = []

    def add_node(x_mm: float, y_mm: float) -> int:
        idx = len(nodes)
        nodes.append(WireNode(idx, x_mm * 1e-3, y_mm * 1e-3, 0.0))
        return idx

    def add_element(start_idx: int, end_idx: int) -> None:
        a, b = nodes[start_idx], nodes[end_idx]
        dx, dy, dz = b.x_m-a.x_m, b.y_m-a.y_m, b.z_m-a.z_m
        length = float(np.sqrt(dx*dx + dy*dy + dz*dz))
        if length <= 0:
            raise ValueError("Zero-length element")
        elements.append(WireElement(
            len(elements), start_idx, end_idx, length,
            dx/length, dy/length, dz/length
        ))

    vertical_ids = [add_node(0.0, float(y)) for y in yvals]
    for a, b in zip(vertical_ids[:-1], vertical_ids[1:]):
        add_element(a, b)

    previous = vertical_ids[-1]
    for x in xvals[1:]:
        current = add_node(float(x), v)
        add_element(previous, current)
        previous = current

    mesh = ThinWireMesh(
        nodes=nodes,
        elements=elements,
        feed_node=0,
        open_end_node=len(nodes)-1,
        radius_m=WIRE_RADIUS_MM * 1e-3,
    )
    return mesh


def arc_coordinates_mm(mesh: ThinWireMesh) -> np.ndarray:
    xyz = np.asarray([[n.x_m, n.y_m, n.z_m] for n in mesh.nodes])
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))] * 1e3


def relative_complex_l2(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(b)
    return float(np.linalg.norm(a-b) / max(denom, np.finfo(float).tiny) * 100.0)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    repo_root = Path.cwd()
    solver_path = repo_root / "physics" / "thin_wire_mpiemom.py"
    if not solver_path.is_file():
        raise FileNotFoundError(
            "Run this script from the Bend_Monopole_PDE repository root; "
            f"expected {solver_path}"
        )

    out_root = repo_root / "experiments" / "frequency_dependent" / "local_mesh_refinement_audits"
    out_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_dir = out_root / f"local_mesh_refinement_{stamp}"
    out_dir.mkdir(parents=False, exist_ok=False)

    solver_hash_before = sha256_file(solver_path)

    port = DistributedFeedPort(
        support_start_m=0.0,
        support_length_m=FEED_SUPPORT_MM * 1e-3,
        raw_profile=lambda s: np.ones_like(s, dtype=float),
        profile_name=FEED_PROFILE_NAME,
        integration_order=64,
        phasor_convention="peak",
    )

    mesh_kinds = [
        "uniform_2p5mm",
        "uniform_1p25mm",
        "feed_local",
        "bend_local",
        "feed_and_bend_local",
    ]

    records = []
    profiles = []
    solved = {}

    print("=" * 88)
    print("LOCAL MESH REFINEMENT AUDIT — DISTRIBUTED 5 mm FEED / PEC ON")
    print("=" * 88)
    print(f"Frequency: {FREQUENCY_HZ/1e9:.3f} GHz | Geometry: {VERTICAL_LENGTH_MM:g}+{HORIZONTAL_LENGTH_MM:g} mm")
    print(f"Quadrature: Q{QUADRATURE_ORDER} | Radius: {WIRE_RADIUS_MM:g} mm | PEC: {INCLUDE_PEC_IMAGE}")
    print(f"Output: {out_dir}")

    for kind in mesh_kinds:
        mesh = make_mesh(kind)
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

        solved[kind] = {
            "arc": arc,
            "currents": currents,
            "result": result,
            "mesh": mesh,
        }

        records.append({
            "mesh_kind": kind,
            "frequency_hz": FREQUENCY_HZ,
            "vertical_length_mm": VERTICAL_LENGTH_MM,
            "horizontal_length_mm": HORIZONTAL_LENGTH_MM,
            "pec_image": INCLUDE_PEC_IMAGE,
            "quadrature_order": QUADRATURE_ORDER,
            "n_elements": mesh.n_elements,
            "n_nodes": mesh.n_nodes,
            "min_element_mm": min(e.length_m for e in mesh.elements) * 1e3,
            "max_element_mm": max(e.length_m for e in mesh.elements) * 1e3,
            "zin_real_ohm": result.input_impedance_ohm.real,
            "zin_imag_ohm": result.input_impedance_ohm.imag,
            "zin_magnitude_ohm": abs(result.input_impedance_ohm),
            "port_current_real_A": result.port_current_A.real,
            "port_current_imag_A": result.port_current_A.imag,
            "port_current_magnitude_A": abs(result.port_current_A),
            "condition_number_2": result.condition_number,
            "relative_linear_residual": residual,
            "port_work_identity_relative_error": result.port_work_identity_relative_error,
            "input_power_W": result.input_power_W,
        })

        for s_mm, current in zip(arc, currents):
            profiles.append({
                "mesh_kind": kind,
                "arclength_mm": float(s_mm),
                "current_real_A": float(current.real),
                "current_imag_A": float(current.imag),
                "current_magnitude_A": float(abs(current)),
                "current_phase_deg": float(np.angle(current, deg=True)) if abs(current) > 0 else 0.0,
            })

        print(
            f"{kind:22s} elements={mesh.n_elements:3d} "
            f"Zin={result.input_impedance_ohm.real:+.6f}"
            f"{result.input_impedance_ohm.imag:+.6f}j ohm "
            f"cond={result.condition_number:.4e} residual={residual:.3e}"
        )

    # Use uniform 1.25 mm as a numerical comparison reference, not as truth.
    ref = solved["uniform_1p25mm"]
    common_s = np.linspace(0.0, VERTICAL_LENGTH_MM + HORIZONTAL_LENGTH_MM, 681)
    ref_i = np.interp(common_s, ref["arc"], ref["currents"].real) + 1j * np.interp(
        common_s, ref["arc"], ref["currents"].imag
    )

    profile_error_rows = []
    for kind, item in solved.items():
        cur = item["currents"]
        arc = item["arc"]
        cur_i = np.interp(common_s, arc, cur.real) + 1j * np.interp(common_s, arc, cur.imag)
        row = {
            "mesh_kind": kind,
            "reference_mesh": "uniform_1p25mm",
            "global_complex_current_relative_l2_percent": relative_complex_l2(cur_i, ref_i),
        }
        for region, (lo, hi) in REGIONS_MM.items():
            mask = (common_s >= lo) & (common_s <= hi)
            row[f"{region}_complex_l2_percent"] = relative_complex_l2(cur_i[mask], ref_i[mask])
        profile_error_rows.append(row)

    # Compare each mesh's impedance to the uniform fine-mesh reference.
    zref = solved["uniform_1p25mm"]["result"].input_impedance_ohm
    for row in records:
        z = complex(row["zin_real_ohm"], row["zin_imag_ohm"])
        row["zin_complex_delta_vs_uniform_1p25mm_percent"] = float(
            abs(z-zref) / max(abs(zref), np.finfo(float).tiny) * 100.0
        )

    def write_csv(name: str, rows: list[dict]) -> None:
        if not rows:
            return
        fields = list(rows[0].keys())
        with (out_dir / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    write_csv("local_mesh_summary.csv", records)
    write_csv("local_mesh_current_profiles.csv", profiles)
    write_csv("local_mesh_current_profile_errors.csv", profile_error_rows)

    metadata = {
        "experiment": "local_mesh_refinement_audit",
        "timestamp": stamp,
        "solver_version": SOLVER_VERSION,
        "solver_sha256_before": solver_hash_before,
        "solver_sha256_after": sha256_file(solver_path),
        "solver_unchanged": solver_hash_before == sha256_file(solver_path),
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
        "feed_port_note": "Synthetic fixed-support work-conjugate port; not a coaxial feed model.",
        "mesh_cases": mesh_kinds,
        "reference_note": "Uniform 1.25 mm is a numerical comparison reference, not validated ground truth.",
        "region_definitions_arclength_mm": REGIONS_MM,
        "limitations": [
            "Thin-wire equivalent-radius model, not finite-width strip EFIE.",
            "PEC image formulation is not independently physically validated.",
            "A small linear residual is not evidence of physical correctness.",
            "Local transitions change the discretization and must be checked for stability.",
        ],
    }
    (out_dir / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    if not metadata["solver_unchanged"]:
        raise RuntimeError("Production solver hash changed during the audit; investigate immediately.")

    print("\nCURRENT-PROFILE ERROR VS UNIFORM 1.25 mm (comparison reference only)")
    for row in profile_error_rows:
        print(
            f"{row['mesh_kind']:22s} global={row['global_complex_current_relative_l2_percent']:.4f}% "
            f"feed={row['feed_0_5mm_complex_l2_percent']:.4f}% "
            f"bend={row['bend_55_65mm_complex_l2_percent']:.4f}% "
            f"horizontal={row['horizontal_65_85mm_complex_l2_percent']:.4f}%"
        )

    print("\nSolver unchanged:", metadata["solver_unchanged"])
    print("Saved:", out_dir)
    print("No existing project files or outputs were overwritten.")


if __name__ == "__main__":
    main()
