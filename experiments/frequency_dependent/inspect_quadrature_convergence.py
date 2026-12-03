from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from physics.thin_wire_mpiemom import build_mesh, solve_mom

C0 = 299792458.0

cases = [
    (60.0, 15.0, 0.625),
    (61.0, 15.0, 0.625),
    (60.0, 30.0, 0.625),
]

orders = [16, 32, 64, 128, 256]

for v, h, seg in cases:
    frequency = C0 / (4 * v * 1e-3)

    mesh = build_mesh(
        vertical_length_mm=v,
        horizontal_length_mm=h,
        bend_angle_deg=90.0,
        segment_length_mm=seg,
        wire_radius_mm=1.0
    )

    print("\n" + "=" * 100)
    print(f"V={v} mm | H={h} mm | Mesh={seg} mm")
    print(f"Frequency={frequency/1e9:.8f} GHz")
    print(f"Elements={mesh.n_elements}")

    previous_z = None

    for q in orders:
        result = solve_mom(
            mesh,
            frequency_hz=frequency,
            voltage_V=1+0j,
            quadrature_order=q,
            include_pec_image=False
        )

        z = complex(result.input_impedance_ohm)
        residual = np.linalg.norm(result.Z @ result.I - result.V) / np.linalg.norm(result.V)

        if previous_z is None:
            change = float("nan")
        else:
            change = abs(z - previous_z) / max(abs(z), 1e-15) * 100

        print(
            f"Q={q:3d} | "
            f"R={z.real:13.7f} | "
            f"X={z.imag:13.7f} | "
            f"Condition={result.condition_number:12.4f} | "
            f"Residual={residual:.3e} | "
            f"Change from previous Q={change:.6f}%"
        )

        previous_z = z

print("\nQUADRATURE CONVERGENCE AUDIT COMPLETE")
