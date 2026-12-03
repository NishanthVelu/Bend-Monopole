from pathlib import Path
import sys

# Add repository root to Python import path.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from physics.thin_wire_mpiemom import build_mesh, solve_mom
import numpy as np

cases = [
    (60.0, 15.0),
    (60.0, 30.0),
    (61.0, 15.0),
    (61.0, 30.0),
]

meshes = [2.5, 1.25, 0.625]
C0 = 299792458.0

print("Project root:", PROJECT_ROOT)

for v, h in cases:
    f = C0 / (4 * v * 1e-3)

    print("\n" + "=" * 95)
    print(f"GEOMETRY: V={v} mm, H={h} mm, F={f/1e9:.6f} GHz")

    for seg in meshes:
        mesh = build_mesh(
            vertical_length_mm=v,
            horizontal_length_mm=h,
            bend_angle_deg=90.0,
            segment_length_mm=seg,
            wire_radius_mm=1.0
        )

        result = solve_mom(
            mesh,
            frequency_hz=f,
            voltage_V=1+0j,
            quadrature_order=32,
            include_pec_image=False
        )

        feed = mesh.nodes[mesh.feed_node]
        lengths = np.array([e.length_m * 1000 for e in mesh.elements])

        residual = (
            np.linalg.norm(result.Z @ result.I - result.V)
            / max(np.linalg.norm(result.V), 1e-30)
        )

        print(f"\nSEGMENT TARGET: {seg} mm")
        print(f"Elements: {mesh.n_elements}")
        print(f"Nodes: {mesh.n_nodes}")
        print(f"Feed node index: {mesh.feed_node}")
        print(
            f"Feed coordinates (mm): "
            f"x={feed.x_m*1000:.8f}, y={feed.y_m*1000:.8f}"
        )
        print(f"Minimum element length: {lengths.min():.8f} mm")
        print(f"Maximum element length: {lengths.max():.8f} mm")
        print(f"Input impedance: {result.input_impedance_ohm}")
        print(f"Feed current: {result.feed_current_A}")
        print(f"Port current: {result.port_current_A}")
        print(f"Input power: {result.input_power_W}")
        print(
            f"Port work identity error: "
            f"{result.port_work_identity_relative_error}"
        )
        print(f"Excitation mode: {result.excitation_mode}")
        print(f"Condition number: {result.condition_number:.6f}")
        print(f"Linear residual: {residual:.4e}")

print("\nDIAGNOSTIC COMPLETE")
