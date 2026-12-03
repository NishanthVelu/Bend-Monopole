
"""
Generate an experimental bent-monopole dataset using the project's
thin-wire Method of Moments solver.

IMPORTANT:
- This is an equivalent thin-wire centreline model.
- It is NOT a finite-width surface-current MoM model.
- PEC image interactions are optional.
- Passing numerical checks does not establish physical accuracy.
- Existing datasets are never overwritten unless the same output path
  is explicitly supplied.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physics.thin_wire_mpiemom import (
    build_mesh,
    solve_mom,
    reconstruct_nodal_currents,
)


def rasterize(
    mesh,
    nodal_current,
    grid_size,
    x_min,
    x_max,
    y_min,
    y_max,
):
    """Rasterize complex nodal current onto a fixed 2-D grid."""

    x_axis = np.linspace(
        x_min, x_max, grid_size, dtype=np.float32
    )
    y_axis = np.linspace(
        y_min, y_max, grid_size, dtype=np.float32
    )

    X, Y = np.meshgrid(x_axis, y_axis)

    metal = np.zeros(
        (grid_size, grid_size), dtype=np.float32
    )
    feed = np.zeros_like(metal)

    target = np.zeros(
        (2, grid_size, grid_size), dtype=np.float32
    )

    for elem in mesh.elements:

        n0 = mesh.nodes[elem.start_node]
        n1 = mesh.nodes[elem.end_node]

        x0, y0 = n0.x_m * 1e3, n0.y_m * 1e3
        x1, y1 = n1.x_m * 1e3, n1.y_m * 1e3

        i0 = nodal_current[elem.start_node]
        i1 = nodal_current[elem.end_node]

        pixel_mm = min(
            (x_max - x_min) / max(grid_size - 1, 1),
            (y_max - y_min) / max(grid_size - 1, 1),
        )

        count = max(
            3,
            int(
                np.ceil(
                    elem.length_m * 1e3
                    / max(pixel_mm, 1e-12)
                )
            ) + 1,
        )

        for t in np.linspace(0.0, 1.0, count):

            x = x0 + t * (x1 - x0)
            y = y0 + t * (y1 - y0)

            ix = int(
                np.clip(
                    round(
                        (x - x_min)
                        / (x_max - x_min)
                        * (grid_size - 1)
                    ),
                    0,
                    grid_size - 1,
                )
            )

            iy = int(
                np.clip(
                    round(
                        (y - y_min)
                        / (y_max - y_min)
                        * (grid_size - 1)
                    ),
                    0,
                    grid_size - 1,
                )
            )

            metal[iy, ix] = 1.0

            value = (1.0 - t) * i0 + t * i1

            target[0, iy, ix] = value.real
            target[1, iy, ix] = value.imag

    # Feed node.
    fx = mesh.nodes[mesh.feed_node].x_m * 1e3
    fy = mesh.nodes[mesh.feed_node].y_m * 1e3

    ix = int(
        np.clip(
            round(
                (fx - x_min)
                / (x_max - x_min)
                * (grid_size - 1)
            ),
            0,
            grid_size - 1,
        )
    )

    iy = int(
        np.clip(
            round(
                (fy - y_min)
                / (y_max - y_min)
                * (grid_size - 1)
            ),
            0,
            grid_size - 1,
        )
    )

    feed[iy, ix] = 1.0

    x_norm = (
        2.0 * (X - x_min) / (x_max - x_min) - 1.0
    )

    y_norm = (
        2.0 * (Y - y_min) / (y_max - y_min) - 1.0
    )

    inputs = np.stack(
        [metal, feed, x_norm, y_norm]
    ).astype(np.float32)

    return inputs, target, metal


def validate_mom_result(
    result,
    max_condition_number,
    residual_tolerance,
):
    """
    Check numerical admissibility of a MoM result.

    Negative input resistance is recorded separately because the
    solver's excitation and time-harmonic sign conventions must be
    independently checked before using it as a rejection criterion.
    """

    Z = np.asarray(result.Z, dtype=np.complex128)
    V = np.asarray(result.V, dtype=np.complex128)
    I = np.asarray(result.I, dtype=np.complex128)

    zin = complex(result.input_impedance_ohm)
    condition = float(result.condition_number)

    finite_matrix = bool(np.isfinite(Z).all())
    finite_voltage = bool(np.isfinite(V).all())
    finite_current = bool(np.isfinite(I).all())

    finite_impedance = bool(
        np.isfinite(zin.real)
        and np.isfinite(zin.imag)
    )

    finite_condition = bool(np.isfinite(condition))

    if finite_matrix and finite_voltage and finite_current:
        residual = float(
            np.linalg.norm(Z @ I - V)
            / max(np.linalg.norm(V), 1e-30)
        )
    else:
        residual = float("inf")

    checks = {
        "finite_matrix": finite_matrix,
        "finite_voltage": finite_voltage,
        "finite_current": finite_current,
        "finite_impedance": finite_impedance,
        "finite_condition_number": finite_condition,
        "condition_number_acceptable": (
            finite_condition
            and condition <= max_condition_number
        ),
        "finite_residual": bool(np.isfinite(residual)),
        "residual_acceptable": (
            np.isfinite(residual)
            and residual <= residual_tolerance
        ),
    }

    return {
        "checks": checks,
        "residual": residual,
        "passed": all(checks.values()),
        "positive_input_resistance": bool(zin.real > 0.0),
    }


def parse_float_list(value):
    values = [float(x.strip()) for x in value.split(",")]

    if not values:
        raise ValueError("At least one geometry value is required.")

    if not np.isfinite(values).all():
        raise ValueError("Geometry values must be finite.")

    return values


def main():

    parser = argparse.ArgumentParser(
        description="Generate experimental bent-monopole MoM data."
    )

    parser.add_argument(
        "--out",
        default="data/processed/bend_monopole_candidate.npz",
    )

    parser.add_argument(
        "--metadata",
        default="data/metadata/bend_monopole_candidate.json",
    )

    parser.add_argument(
        "--grid-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--frequency-hz",
        type=float,
        default=1.0e9,
    )

    parser.add_argument(
        "--segment-length-mm",
        type=float,
        default=2.5,
    )

    parser.add_argument(
        "--quadrature-order",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--wire-radius-mm",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--vertical-lengths",
        default="50,55,60,65,70,75,80",
    )

    parser.add_argument(
        "--horizontal-lengths",
        default="10,12.5,15,17.5,20,22.5,25,27.5,30",
    )

    parser.add_argument(
        "--include-pec-image",
        action="store_true",
    )

    parser.add_argument(
        "--allow-unvalidated",
        action="store_true",
    )

    parser.add_argument(
        "--strict-quality",
        action="store_true",
    )

    parser.add_argument(
        "--max-condition-number",
        type=float,
        default=1.0e8,
    )

    parser.add_argument(
        "--residual-tolerance",
        type=float,
        default=1.0e-9,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    if not args.allow_unvalidated:
        parser.error(
            "Solver physical validation is unresolved. "
            "Use --allow-unvalidated to label this dataset experimental."
        )

    if args.grid_size < 8:
        parser.error("--grid-size must be at least 8.")

    if args.frequency_hz <= 0:
        parser.error("--frequency-hz must be positive.")

    if args.segment_length_mm <= 0:
        parser.error("--segment-length-mm must be positive.")

    if args.quadrature_order < 2:
        parser.error("--quadrature-order must be at least 2.")

    if args.wire_radius_mm <= 0:
        parser.error("--wire-radius-mm must be positive.")

    if args.max_condition_number <= 0:
        parser.error("--max-condition-number must be positive.")

    if args.residual_tolerance <= 0:
        parser.error("--residual-tolerance must be positive.")

    verticals = parse_float_list(args.vertical_lengths)
    horizontals = parse_float_list(args.horizontal_lengths)

    if min(verticals) <= 0 or min(horizontals) < 0:
        parser.error("Invalid antenna dimensions.")

    x_min = -10.0
    x_max = max(horizontals) + 10.0
    y_min = -5.0
    y_max = max(verticals) + 10.0

    output_path = (ROOT / args.out).resolve()
    metadata_path = (ROOT / args.metadata).resolve()

    if output_path.exists() and not args.overwrite:
        parser.error(
            f"Output already exists: {output_path}. "
            "Choose another name or explicitly use --overwrite."
        )

    if metadata_path.exists() and not args.overwrite:
        parser.error(
            f"Metadata already exists: {metadata_path}. "
            "Choose another name or explicitly use --overwrite."
        )

    inputs = []
    targets = []
    masks = []
    parameters = []
    rows = []

    start_time = time.time()

    print("=" * 72)
    print("BENT MONOPOLE DATASET GENERATION")
    print("=" * 72)

    for vertical_length in verticals:

        for horizontal_length in horizontals:

            mesh = build_mesh(
                vertical_length_mm=vertical_length,
                horizontal_length_mm=horizontal_length,
                bend_angle_deg=90.0,
                segment_length_mm=args.segment_length_mm,
                wire_radius_mm=args.wire_radius_mm,
            )

            result = solve_mom(
                mesh,
                frequency_hz=args.frequency_hz,
                quadrature_order=args.quadrature_order,
                include_pec_image=args.include_pec_image,
            )

            quality = validate_mom_result(
                result,
                max_condition_number=args.max_condition_number,
                residual_tolerance=args.residual_tolerance,
            )

            if not quality["passed"]:

                failed = [
                    key
                    for key, value in quality["checks"].items()
                    if not value
                ]

                message = (
                    f"Quality failure for V={vertical_length}, "
                    f"H={horizontal_length}: {failed}"
                )

                if args.strict_quality:
                    raise RuntimeError(message)

                print("WARNING:", message)

            currents = reconstruct_nodal_currents(result)

            x, y, metal = rasterize(
                mesh,
                currents,
                args.grid_size,
                x_min,
                x_max,
                y_min,
                y_max,
            )

            v_norm = (
                (vertical_length - min(verticals))
                / max(max(verticals) - min(verticals), 1.0)
            )

            h_norm = (
                (horizontal_length - min(horizontals))
                / max(max(horizontals) - min(horizontals), 1.0)
            )

            parameter_channels = np.stack([
                np.full_like(x[0], 2.0 * v_norm - 1.0),
                np.full_like(x[0], 2.0 * h_norm - 1.0),
            ])

            inputs.append(
                np.concatenate([x, parameter_channels], axis=0)
            )

            targets.append(y)
            masks.append(metal)

            parameters.append([
                vertical_length,
                horizontal_length,
            ])

            zin = complex(result.input_impedance_ohm)

            rows.append({
                "vertical_length_mm": vertical_length,
                "horizontal_length_mm": horizontal_length,
                "n_nodes": mesh.n_nodes,
                "n_elements": mesh.n_elements,
                "zin_real_ohm": float(zin.real),
                "zin_imag_ohm": float(zin.imag),
                "zin_magnitude_ohm": float(abs(zin)),
                "condition_number": float(result.condition_number),
                "linear_residual": float(quality["residual"]),
                "quality_passed": bool(quality["passed"]),
                "positive_input_resistance": bool(
                    quality["positive_input_resistance"]
                ),
                "quality_checks": quality["checks"],
                "feed_current_real_A": float(
                    result.feed_current_A.real
                ),
                "feed_current_imag_A": float(
                    result.feed_current_A.imag
                ),
            })

            print(
                f"V={vertical_length:6.2f} mm "
                f"H={horizontal_length:6.2f} mm | "
                f"Zin={zin.real:+.5f}{zin.imag:+.5f}j Ω | "
                f"cond={result.condition_number:.4e} | "
                f"residual={quality['residual']:.3e} | "
                f"quality={'PASS' if quality['passed'] else 'WARN'}"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        inputs=np.asarray(inputs, dtype=np.float32),
        targets=np.asarray(targets, dtype=np.float32),
        masks=np.asarray(masks, dtype=np.float32),
        parameters=np.asarray(parameters, dtype=np.float32),
        x_bounds_mm=np.asarray([x_min, x_max], dtype=np.float32),
        y_bounds_mm=np.asarray([y_min, y_max], dtype=np.float32),
    )

    metadata = {
        "status": "EXPERIMENTAL_UNVALIDATED_SOLVER_LABELS",
        "solver": "physics.thin_wire_mpiemom",
        "solver_model": (
            "Thin-wire centreline approximation; "
            "not finite-width strip MoM."
        ),
        "frequency_hz": args.frequency_hz,
        "wire_radius_mm": args.wire_radius_mm,
        "bend_angle_deg": 90.0,
        "include_pec_image": bool(args.include_pec_image),
        "quadrature_order": args.quadrature_order,
        "segment_length_mm": args.segment_length_mm,
        "grid_size": args.grid_size,
        "input_channels": [
            "metal_mask",
            "feed_mask",
            "x_normalized",
            "y_normalized",
            "vertical_length_parameter",
            "horizontal_length_parameter",
        ],
        "target_channels": [
            "current_real_A",
            "current_imag_A",
        ],
        "quality_gate": {
            "strict": bool(args.strict_quality),
            "max_condition_number": args.max_condition_number,
            "residual_tolerance": args.residual_tolerance,
        },
        "samples": rows,
        "runtime_seconds": time.time() - start_time,
        "warning": (
            "Numerical checks do not establish physical validation. "
            "Do not use for engineering decisions until independently validated."
        ),
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("DATASET GENERATION COMPLETED")
    print("=" * 72)
    print("Samples:", len(rows))
    print("Quality passes:", sum(r["quality_passed"] for r in rows))
    print("Positive resistance:", sum(
        r["positive_input_resistance"] for r in rows
    ))
    print("Dataset:", output_path)
    print("Metadata:", metadata_path)
    print("Status: EXPERIMENTAL — NOT PHYSICALLY VALIDATED")


if __name__ == "__main__":
    main()
