"""
EFIE fine-grained interaction sensitivity sweep.

Run from repository root:
    python -m experiments.frequency_dependent.run_efie_fine_alpha_sweep

Tests alpha = 0.000, 0.025, ..., 1.000 for same-arm, across-bend,
and combined diagnostic softening, on two 5 GHz / 30 mm configurations.

This is a diagnostic only. It does not modify production solver code,
existing datasets, or prior audit outputs. Existing output filenames are
preserved; a numbered CSV is created if the default already exists.
"""
import csv
import numpy as np
from pathlib import Path

import physics.thin_wire_mpiemom as mom
from design_space.wavelength_scaling import calculate_quarter_wave_design


CASES = [
    (5.0, 30.0, 0.625),
    (5.0, 30.0, 0.3125),
]
WIRE_RADIUS_MM = 1.0
QUADRATURE_ORDER = 32
ALPHAS = [round(i * 0.025, 3) for i in range(41)]

SCENARIOS = {
    "same_arm": ("same_arm",),
    "across_bend": ("across_bend",),
    "combined": ("same_arm", "across_bend"),
}

PORT = mom.DistributedFeedPort(
    support_start_m=0.0,
    support_length_m=0.005,
    raw_profile=lambda s: np.ones_like(s),
    profile_name="uniform_5mm",
    integration_order=32,
    phasor_convention="peak",
)


def classify_pair(em, en):
    if em.index == en.index:
        return "self"
    if mom._is_adjacent(em, en):
        return "adjacent"
    tm = np.array([em.tx, em.ty, em.tz], dtype=float)
    tn = np.array([en.tx, en.ty, en.tz], dtype=float)
    return (
        "same_arm"
        if abs(float(np.dot(tm, tn))) >= 1.0 - 1e-8
        else "across_bend"
    )


def assemble_diagnostic_matrix(mesh, frequency_hz, alpha, softened_categories):
    k = mom.wavenumber(frequency_hz)
    eta = mom.ETA0

    unknown_nodes = list(range(mesh.open_end_node))
    node_to_col = {node: col for col, node in enumerate(unknown_nodes)}
    Z = np.zeros((len(unknown_nodes), len(unknown_nodes)), dtype=complex)

    qdata = [
        mom.element_quadrature(mesh, element.index, QUADRATURE_ORDER)
        for element in mesh.elements
    ]
    radius = mesh.radius_m

    for em in mesh.elements:
        xm, wm, bml, bmr, sm = qdata[em.index]
        dphi_m = {
            em.start_node: -1.0 / em.length_m,
            em.end_node: 1.0 / em.length_m,
        }
        tm = np.array([em.tx, em.ty, em.tz])

        for en in mesh.elements:
            category = classify_pair(em, en)

            if category == "adjacent":
                (
                    xmo, wmo, bmol, bmor,
                    xns, wns, bnsl, bnsr,
                ) = mom._adjacent_pair_quadrature(
                    mesh, em, en, base_order=QUADRATURE_ORDER
                )
                sm_pair = None
                sn_pair = None
            else:
                xmo, wmo, bmol, bmor = xm, wm, bml, bmr
                xns, wns, bnsl, bnsr, sn_pair = qdata[en.index]
                sm_pair = sm

            obs_basis = [
                (em.start_node, bmol),
                (em.end_node, bmor),
            ]
            src_basis = [
                (en.start_node, bnsl),
                (en.end_node, bnsr),
            ]
            dphi_n = {
                en.start_node: -1.0 / en.length_m,
                en.end_node: 1.0 / en.length_m,
            }
            tn = np.array([en.tx, en.ty, en.tz])

            R = np.linalg.norm(
                xmo[:, None, :] - xns[None, :, :], axis=2
            )

            if category == "self":
                ds = sm_pair[:, None] - sn_pair[None, :]
                R_kernel = np.sqrt(ds**2 + radius**2)
            elif category == "adjacent":
                R_kernel = np.sqrt(R**2 + radius**2)
            else:
                R_kernel = R.copy()
                if category in softened_categories and alpha > 0.0:
                    mask = R_kernel < radius
                    softened = np.sqrt(R_kernel**2 + radius**2)
                    R_kernel = np.where(
                        mask,
                        (1.0 - alpha) * R_kernel + alpha * softened,
                        R_kernel,
                    )

            G = mom.green_regularized(
                R_kernel,
                frequency_hz=frequency_hz,
                radius_m=radius,
            )
            W = wmo[:, None] * wns[None, :]
            tangent_dot = float(np.dot(tm, tn))

            for node_m, phi_m in obs_basis:
                if node_m not in node_to_col:
                    continue
                col_m = node_to_col[node_m]

                for node_n, phi_n in src_basis:
                    if node_n not in node_to_col:
                        continue
                    col_n = node_to_col[node_n]

                    A_integral = np.sum(
                        W * phi_m[:, None] * phi_n[None, :]
                        * tangent_dot * G
                    )
                    phi_integral = np.sum(
                        W * dphi_m[node_m] * dphi_n[node_n] * G
                    )
                    Z[col_m, col_n] += (
                        1j * k * eta * A_integral
                        - 1j * eta / k * phi_integral
                    )

    return Z


def solve_metrics(Z, V, coefficients):
    current = np.linalg.solve(Z, V)
    port_current = mom.work_conjugate_port_current(coefficients, current)
    if abs(port_current) < 1e-30:
        raise ValueError("Port current is too small to calculate impedance.")

    zin = 1.0 / port_current
    residual = np.linalg.norm(Z @ current - V) / max(
        np.linalg.norm(V), 1e-30
    )
    return {
        "R_ohm": float(zin.real),
        "X_ohm": float(zin.imag),
        "Z_magnitude_ohm": float(abs(zin)),
        "condition_number": float(np.linalg.cond(Z)),
        "relative_residual": float(residual),
    }


def unique_output_path(path):
    if not path.exists():
        return path
    for index in range(1, 1000):
        candidate = path.with_name(
            f"{path.stem}_{index:02d}{path.suffix}"
        )
        if not candidate.exists():
            return candidate
    raise RuntimeError("Could not find an unused output filename.")


def main():
    rows = []

    for frequency_ghz, horizontal_mm, mesh_mm in CASES:
        design = calculate_quarter_wave_design(frequency_ghz)
        mesh = mom.build_mesh(
            vertical_length_mm=design.vertical_length_mm,
            horizontal_length_mm=horizontal_mm,
            segment_length_mm=mesh_mm,
            wire_radius_mm=WIRE_RADIUS_MM,
        )

        print("\n" + "=" * 88)
        print(
            f"CASE {frequency_ghz:g} GHz | H={horizontal_mm:g} mm | "
            f"mesh={mesh_mm:g} mm | elements={len(mesh.elements)}"
        )
        print("=" * 88)

        V, coefficients, _ = mom.distributed_port_excitation(
            mesh, PORT, voltage_V=1.0 + 0.0j
        )
        Z_production = mom.assemble_galerkin_matrix(
            mesh,
            frequency_hz=design.frequency_hz,
            quadrature_order=QUADRATURE_ORDER,
            include_pec_image=False,
        )
        baseline = solve_metrics(Z_production, V, coefficients)

        Z_reconstructed = assemble_diagnostic_matrix(
            mesh, design.frequency_hz, 0.0, ()
        )
        reproduction_error = (
            np.linalg.norm(Z_reconstructed - Z_production, "fro")
            / max(np.linalg.norm(Z_production, "fro"), 1e-30)
        )
        print("Production baseline:", baseline)
        print(f"Matrix reproduction error: {reproduction_error:.10e}")

        if not np.isfinite(reproduction_error) or reproduction_error > 1e-10:
            raise RuntimeError(
                "Diagnostic matrix failed production reproduction; "
                "stopping this case."
            )

        previous = {name: None for name in SCENARIOS}

        for scenario, categories in SCENARIOS.items():
            previous[scenario] = None

        for alpha in ALPHAS:
            for scenario, categories in SCENARIOS.items():
                Z_test = assemble_diagnostic_matrix(
                    mesh, design.frequency_hz, alpha, categories
                )
                metrics = solve_metrics(Z_test, V, coefficients)

                matrix_change = (
                    np.linalg.norm(Z_test - Z_production, "fro")
                    / max(np.linalg.norm(Z_production, "fro"), 1e-30)
                )
                delta_z = complex(
                    metrics["R_ohm"] - baseline["R_ohm"],
                    metrics["X_ohm"] - baseline["X_ohm"],
                )
                impedance_change = (
                    100.0 * abs(delta_z)
                    / max(baseline["Z_magnitude_ohm"], 1e-30)
                )

                prior = previous[scenario]
                if prior is None:
                    step_delta = 0.0
                else:
                    step_delta = abs(
                        complex(
                            metrics["R_ohm"] - prior["R_ohm"],
                            metrics["X_ohm"] - prior["X_ohm"],
                        )
                    )
                step_delta_percent = (
                    100.0 * step_delta
                    / max(baseline["Z_magnitude_ohm"], 1e-30)
                )

                row = {
                    "frequency_ghz": frequency_ghz,
                    "horizontal_mm": horizontal_mm,
                    "mesh_size_mm": mesh_mm,
                    "elements": len(mesh.elements),
                    "scenario": scenario,
                    "alpha": alpha,
                    **metrics,
                    "relative_matrix_change": float(matrix_change),
                    "impedance_change_percent": float(impedance_change),
                    "consecutive_impedance_step_ohm": float(step_delta),
                    "consecutive_impedance_step_percent": float(step_delta_percent),
                    "baseline_R_ohm": baseline["R_ohm"],
                    "baseline_X_ohm": baseline["X_ohm"],
                    "baseline_condition_number": baseline["condition_number"],
                    "baseline_relative_residual": baseline["relative_residual"],
                    "matrix_reproduction_error": float(reproduction_error),
                }
                rows.append(row)
                previous[scenario] = metrics

                print(
                    f"alpha={alpha:5.3f} | {scenario:12s} | "
                    f"Z={metrics['R_ohm']:10.6f}"
                    f"{metrics['X_ohm']:+11.6f}j | "
                    f"dZ={impedance_change:9.4f}% | "
                    f"step={step_delta_percent:8.4f}% | "
                    f"cond={metrics['condition_number']:.3e} | "
                    f"res={metrics['relative_residual']:.3e}"
                )

    output_dir = Path("experiments/frequency_dependent")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = unique_output_path(
        output_dir / "efie_interaction_fine_alpha_sweep.csv"
    )
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 88)
    print("FINE-GRAINED ALPHA SWEEP COMPLETE")
    print("Rows:", len(rows), "(2 meshes x 3 scenarios x 41 alpha values)")
    print("CSV:", output.resolve())
    print("Production solver and existing datasets were not modified.")
    print("=" * 88)


if __name__ == "__main__":
    main()
