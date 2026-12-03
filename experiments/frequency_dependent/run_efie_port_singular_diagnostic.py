"""
EFIE port-current and singular-value sensitivity diagnostic.

Run from the Bend_Monopole_PDE repository root:
    $env:PYTHONPATH = (Get-Location).Path
    python -m experiments.frequency_dependent.run_efie_port_singular_diagnostic

This is a diagnostic-only reconstruction. It does not modify the production
solver, geometry, checkpoints, datasets, or earlier audit files.
"""

import csv
import numpy as np
from pathlib import Path

import physics.thin_wire_mpiemom as mom
from design_space.wavelength_scaling import calculate_quarter_wave_design


FREQUENCY_GHZ = 5.0
HORIZONTAL_MM = 30.0
WIRE_RADIUS_MM = 1.0
QUADRATURE_ORDER = 32
ALPHA_STEP = 0.005

# Focused windows around the sharp responses seen in the 41-point sweep.
# The intervals are selected from the observed diagnostics, not physical limits.
WINDOWS = {
    0.625: {
        "same_arm": [(0.350, 0.450)],
        "across_bend": [(0.250, 0.325)],
        "combined": [(0.475, 0.550)],
    },
    0.3125: {
        "same_arm": [(0.125, 0.175), (0.375, 0.450)],
        "across_bend": [(0.850, 1.000)],
        "combined": [
            (0.250, 0.350),
            (0.400, 0.450),
            (0.500, 0.650),
            (0.700, 0.750),
            (0.800, 0.850),
        ],
    },
}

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


def assemble_diagnostic_matrix(mesh, frequency_hz, alpha, categories):
    k = mom.wavenumber(frequency_hz)
    eta = mom.ETA0
    unknown_nodes = list(range(mesh.open_end_node))
    node_to_col = {node: col for col, node in enumerate(unknown_nodes)}
    Z = np.zeros((len(unknown_nodes), len(unknown_nodes)), dtype=complex)
    qdata = [
        mom.element_quadrature(mesh, e.index, QUADRATURE_ORDER)
        for e in mesh.elements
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
                sm_pair = sn_pair = None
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
                if category in categories and alpha > 0.0:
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
                cm = node_to_col[node_m]

                for node_n, phi_n in src_basis:
                    if node_n not in node_to_col:
                        continue
                    cn = node_to_col[node_n]

                    A = np.sum(
                        W * phi_m[:, None] * phi_n[None, :]
                        * tangent_dot * G
                    )
                    P = np.sum(
                        W * dphi_m[node_m] * dphi_n[node_n] * G
                    )
                    Z[cm, cn] += 1j * k * eta * A - 1j * eta / k * P

    return Z


def make_alpha_values(intervals):
    values = set()
    for low, high in intervals:
        count = int(round((high - low) / ALPHA_STEP))
        for i in range(count + 1):
            values.add(round(low + i * ALPHA_STEP, 3))
    return sorted(values)


def unique_output_path(path):
    if not path.exists():
        return path
    for i in range(1, 1000):
        candidate = path.with_name(f"{path.stem}_{i:02d}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError("No unused output filename found.")


def main():
    design = calculate_quarter_wave_design(FREQUENCY_GHZ)
    rows = []

    for mesh_mm, scenario_windows in WINDOWS.items():
        mesh = mom.build_mesh(
            vertical_length_mm=design.vertical_length_mm,
            horizontal_length_mm=HORIZONTAL_MM,
            segment_length_mm=mesh_mm,
            wire_radius_mm=WIRE_RADIUS_MM,
        )
        V, coefficients, _ = mom.distributed_port_excitation(
            mesh, PORT, voltage_V=1.0 + 0.0j
        )
        Z_prod = mom.assemble_galerkin_matrix(
            mesh,
            frequency_hz=design.frequency_hz,
            quadrature_order=QUADRATURE_ORDER,
            include_pec_image=False,
        )

        baseline_current = np.linalg.solve(Z_prod, V)
        baseline_port_current = mom.work_conjugate_port_current(
            coefficients, baseline_current
        )
        baseline_zin = 1.0 / baseline_port_current
        baseline_s = np.linalg.svd(Z_prod, compute_uv=False)
        baseline_smax = float(baseline_s[0])
        baseline_smin = float(baseline_s[-1])

        print("\n" + "=" * 92)
        print(
            f"CASE: {FREQUENCY_GHZ:g} GHz | H={HORIZONTAL_MM:g} mm | "
            f"mesh={mesh_mm:g} mm | elements={len(mesh.elements)}"
        )
        print(
            f"Baseline Zin={baseline_zin.real:.8f}"
            f"{baseline_zin.imag:+.8f}j ohm | "
            f"|Iport|={abs(baseline_port_current):.8e} A | "
            f"phase={np.angle(baseline_port_current, deg=True):.5f} deg"
        )

        # Confirm the diagnostic assembly reproduces the production matrix.
        Z0 = assemble_diagnostic_matrix(
            mesh, design.frequency_hz, 0.0, ()
        )
        reproduction_error = (
            np.linalg.norm(Z0 - Z_prod, "fro")
            / max(np.linalg.norm(Z_prod, "fro"), 1e-30)
        )
        print(f"Matrix reproduction error: {reproduction_error:.10e}")
        if not np.isfinite(reproduction_error) or reproduction_error > 1e-10:
            raise RuntimeError(
                "Diagnostic reconstruction failed; stopping this mesh."
            )

        for scenario, intervals in scenario_windows.items():
            categories = SCENARIOS[scenario]
            alphas = make_alpha_values(intervals)
            previous_alpha = None
            previous_zin = None

            print(f"\nScenario: {scenario} | alpha samples: {len(alphas)}")

            for alpha in alphas:
                Z = assemble_diagnostic_matrix(
                    mesh, design.frequency_hz, alpha, categories
                )
                current = np.linalg.solve(Z, V)
                port_current = mom.work_conjugate_port_current(
                    coefficients, current
                )
                if abs(port_current) < 1e-30:
                    raise RuntimeError("Port current too small for Zin.")

                zin = 1.0 / port_current
                residual = np.linalg.norm(Z @ current - V) / max(
                    np.linalg.norm(V), 1e-30
                )

                # Singular values are computed directly, rather than inferred
                # from a condition estimate, to retain both spectral endpoints.
                singular_values = np.linalg.svd(Z, compute_uv=False)
                smax = float(singular_values[0])
                smin = float(singular_values[-1])
                cond_svd = smax / max(smin, 1e-300)

                matrix_change = (
                    np.linalg.norm(Z - Z_prod, "fro")
                    / max(np.linalg.norm(Z_prod, "fro"), 1e-30)
                )
                dz = zin - baseline_zin
                impedance_change = (
                    100.0 * abs(dz) / max(abs(baseline_zin), 1e-30)
                )
                if previous_zin is None:
                    step_change = 0.0
                else:
                    step_change = (
                        100.0 * abs(zin - previous_zin)
                        / max(abs(baseline_zin), 1e-30)
                    )

                row = {
                    "frequency_ghz": FREQUENCY_GHZ,
                    "horizontal_mm": HORIZONTAL_MM,
                    "mesh_size_mm": mesh_mm,
                    "elements": len(mesh.elements),
                    "scenario": scenario,
                    "alpha": alpha,
                    "port_current_real_A": float(port_current.real),
                    "port_current_imag_A": float(port_current.imag),
                    "port_current_magnitude_A": float(abs(port_current)),
                    "port_current_phase_deg": float(
                        np.angle(port_current, deg=True)
                    ),
                    "port_current_magnitude_ratio_to_baseline": float(
                        abs(port_current) / max(abs(baseline_port_current), 1e-300)
                    ),
                    "R_ohm": float(zin.real),
                    "X_ohm": float(zin.imag),
                    "Z_magnitude_ohm": float(abs(zin)),
                    "impedance_change_percent": float(impedance_change),
                    "consecutive_impedance_step_percent": float(step_change),
                    "sigma_max": smax,
                    "sigma_min": smin,
                    "sigma_min_ratio_to_baseline": float(
                        smin / max(baseline_smin, 1e-300)
                    ),
                    "sigma_max_ratio_to_baseline": float(
                        smax / max(baseline_smax, 1e-300)
                    ),
                    "condition_number_svd": float(cond_svd),
                    "condition_number_numpy": float(np.linalg.cond(Z)),
                    "relative_residual": float(residual),
                    "relative_matrix_change": float(matrix_change),
                    "baseline_port_current_magnitude_A": float(
                        abs(baseline_port_current)
                    ),
                    "baseline_port_current_phase_deg": float(
                        np.angle(baseline_port_current, deg=True)
                    ),
                    "baseline_R_ohm": float(baseline_zin.real),
                    "baseline_X_ohm": float(baseline_zin.imag),
                    "baseline_sigma_min": baseline_smin,
                    "baseline_sigma_max": baseline_smax,
                    "matrix_reproduction_error": float(reproduction_error),
                }
                rows.append(row)

                print(
                    f"alpha={alpha:.3f} | |Iport|={abs(port_current):.4e} A | "
                    f"phase={np.angle(port_current,deg=True):8.3f} deg | "
                    f"sigma_min={smin:.3e} | cond={cond_svd:.3e} | "
                    f"dZ={impedance_change:8.3f}% | res={residual:.2e}"
                )

                previous_alpha = alpha
                previous_zin = zin

    output_dir = Path("experiments/frequency_dependent")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = unique_output_path(
        output_dir / "efie_port_current_singular_diagnostic.csv"
    )
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 92)
    print("PORT-CURRENT / SINGULAR-VALUE DIAGNOSTIC COMPLETE")
    print("Measurements:", len(rows))
    print("CSV:", output.resolve())
    print("Production solver and existing datasets were not modified.")
    print("=" * 92)


if __name__ == "__main__":
    main()
