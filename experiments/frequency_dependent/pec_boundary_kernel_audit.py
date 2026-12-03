"""
PEC image-boundary kernel audit for Bend_Monopole_PDE.

Read-only with respect to production solver source. Creates one timestamped CSV.
This is a kernel-level image-identity check, NOT independent full-wave validation.
"""

from __future__ import annotations

import csv
import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np
import physics.thin_wire_mpiemom as mom

FREQUENCY_HZ = 1.0e9
VOLTAGE_V = 1.0 + 0.0j
VERTICAL_LENGTH_MM = 60.0
HORIZONTAL_LENGTH_MM = 25.0
BEND_ANGLE_DEG = 90.0
WIRE_RADIUS_MM = 1.0
QUADRATURE_ORDER = 64
MESH_SIZES_MM = (5.0, 2.5, 1.25)
IMAGE_SCALAR_SIGN = -1.0

# Points on the PEC plane y=0, excluding the feed-gap vicinity.
OBSERVATION_XZ_MM = (
    (5.0, 0.0), (15.0, 0.0), (30.0, 0.0), (50.0, 0.0),
    (75.0, 0.0), (100.0, 0.0), (150.0, 0.0), (250.0, 0.0),
    (15.0, 20.0), (50.0, 20.0), (100.0, 20.0),
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel_norm(value, reference) -> float:
    return float(np.linalg.norm(value) /
                 max(float(np.linalg.norm(reference)), 1.0e-300))


def evaluate_plane_potentials(mesh, nodal_current, obs_xyz, scalar_sign):
    """
    Evaluate A and a scalar-source potential proxy at one y=0 point.

    A = integral I(s) t(s) G(R) ds
    Phi_proxy = integral dI/ds G(R) ds

    The scalar proxy's physical prefactor/sign is immaterial to this test:
    direct and image scalar kernels must cancel for image sign -1.
    """
    A_direct = np.zeros(3, dtype=complex)
    A_image = np.zeros(3, dtype=complex)
    phi_direct = 0.0j
    phi_image_raw = 0.0j

    for element in mesh.elements:
        points, weights, b_left, b_right, _ = mom.element_quadrature(
            mesh, element.index, QUADRATURE_ORDER
        )
        i0 = nodal_current[element.start_node]
        i1 = nodal_current[element.end_node]
        current_q = b_left * i0 + b_right * i1
        dI_ds = (i1 - i0) / element.length_m

        tangent = np.array([element.tx, element.ty, element.tz])
        image_tangent = np.array([-element.tx, element.ty, -element.tz])

        image_points = points.copy()
        image_points[:, 1] *= -1.0

        r_direct = np.linalg.norm(points - obs_xyz[None, :], axis=1)
        r_image = np.linalg.norm(image_points - obs_xyz[None, :], axis=1)

        G_direct = mom.green_regularized(
            r_direct, frequency_hz=FREQUENCY_HZ,
            radius_m=mesh.radius_m
        )
        G_image = mom.green_regularized(
            r_image, frequency_hz=FREQUENCY_HZ,
            radius_m=mesh.radius_m
        )

        A_direct += np.sum(weights * current_q * G_direct) * tangent
        A_image += np.sum(weights * current_q * G_image) * image_tangent

        phi_direct += np.sum(weights * dI_ds * G_direct)
        phi_image_raw += np.sum(weights * dI_ds * G_image)

    A_t_direct = A_direct[[0, 2]]
    A_t_total = (A_direct + A_image)[[0, 2]]
    phi_total = phi_direct + scalar_sign * phi_image_raw

    return {
        "A_t_direct_norm": float(np.linalg.norm(A_t_direct)),
        "A_t_cancel_relative": rel_norm(A_t_total, A_t_direct),
        "phi_direct_abs": float(abs(phi_direct)),
        "phi_cancel_relative": float(abs(phi_total) /
                                     max(abs(phi_direct), 1.0e-300)),
    }


def main():
    solver_path = Path(mom.__file__).resolve()
    hash_before = sha256(solver_path)

    out_dir = Path("experiments") / "frequency_dependent"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = out_dir / f"pec_boundary_kernel_audit_{stamp}.csv"

    rows = []
    print("=" * 84)
    print("PEC IMAGE BOUNDARY KERNEL AUDIT")
    print("=" * 84)
    print("Solver:", solver_path)
    print("Solver version:", getattr(mom, "SOLVER_VERSION", "unknown"))
    print("Solver SHA256 before:", hash_before)
    print("Geometry: vertical=60 mm, horizontal=25 mm, bend=90 deg")
    print("Frequency: 1 GHz | Q=64 | PEC image on | scalar image sign=-1")
    print()

    for h_mm in MESH_SIZES_MM:
        mesh = mom.build_mesh(
            vertical_length_mm=VERTICAL_LENGTH_MM,
            horizontal_length_mm=HORIZONTAL_LENGTH_MM,
            bend_angle_deg=BEND_ANGLE_DEG,
            segment_length_mm=h_mm,
            wire_radius_mm=WIRE_RADIUS_MM,
        )
        result = mom.solve_mom(
            mesh,
            frequency_hz=FREQUENCY_HZ,
            voltage_V=VOLTAGE_V,
            quadrature_order=QUADRATURE_ORDER,
            include_pec_image=True,
            image_scalar_sign=IMAGE_SCALAR_SIGN,
            feed_port=None,
        )
        nodal_current = mom.reconstruct_nodal_currents(result)
        residual = float(np.linalg.norm(result.Z @ result.I - result.V) /
                         max(np.linalg.norm(result.V),
                             np.finfo(float).eps))

        print(f"MESH {h_mm:g} mm | Zin={result.input_impedance_ohm} "
              f"| cond={result.condition_number:.6g} "
              f"| residual={residual:.3e}")

        for x_mm, z_mm in OBSERVATION_XZ_MM:
            obs = np.array([x_mm, 0.0, z_mm], dtype=float) * 1.0e-3
            good = evaluate_plane_potentials(
                mesh, nodal_current, obs, scalar_sign=-1.0
            )
            wrong_scalar = evaluate_plane_potentials(
                mesh, nodal_current, obs, scalar_sign=+1.0
            )

            row = {
                "mesh_mm": h_mm,
                "frequency_hz": FREQUENCY_HZ,
                "quadrature_order": QUADRATURE_ORDER,
                "observation_x_mm": x_mm,
                "observation_y_mm": 0.0,
                "observation_z_mm": z_mm,
                "zin_real_ohm": float(result.input_impedance_ohm.real),
                "zin_imag_ohm": float(result.input_impedance_ohm.imag),
                "condition_number": float(result.condition_number),
                "scaled_linear_residual": residual,
                "A_t_direct_norm": good["A_t_direct_norm"],
                "A_t_cancellation_relative": good["A_t_cancel_relative"],
                "scalar_phi_cancellation_relative": good["phi_cancel_relative"],
                "wrong_scalar_sign_phi_relative":
                    wrong_scalar["phi_cancel_relative"],
            }
            rows.append(row)

            print(
                f"  plane point ({x_mm:g},0,{z_mm:g}) mm | "
                f"A_t cancel={good['A_t_cancel_relative']:.3e} | "
                f"Phi cancel={good['phi_cancel_relative']:.3e} | "
                f"wrong-sign Phi residual="
                f"{wrong_scalar['phi_cancel_relative']:.3e}"
            )

    # Exclusive create: no existing audit is overwritten.
    with out_csv.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    hash_after = sha256(solver_path)
    print()
    print("CSV:", out_csv)
    print("Rows:", len(rows))
    print("Solver SHA256 after:", hash_after)
    print("Production solver unchanged:", hash_before == hash_after)
    print()
    print("Interpretation:")
    print("- Correct image signs should cancel tangential A and scalar Phi on y=0.")
    print("- Wrong scalar sign is a negative control and should not cancel.")
    print("- This is a kernel-level boundary identity, not a full E-field audit.")
    print("- It does not establish mesh convergence or physical validation.")


if __name__ == "__main__":
    main()
