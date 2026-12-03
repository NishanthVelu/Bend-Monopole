"""On-demand thin-wire MoM prediction for user-entered bent-monopole geometries.

This backend removes the frozen-dataset lookup restriction. It solves the
requested geometry/frequency directly with the project's thin-wire EFIE MoM
solver. Results are solver outputs, not CNO predictions.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from physics.thin_wire_mpiemom import (
    build_mesh,
    solve_mom,
    reconstruct_nodal_currents,
    C0,
)


@dataclass
class OnDemandMoMResult:
    vertical_length_mm: float
    horizontal_length_mm: float
    frequency_hz: float
    wavelength_mm: float
    segment_length_mm: float
    n_elements: int
    impedance_ohm: complex
    feed_current_a: complex
    condition_number: float
    distance_mm: np.ndarray
    current_a: np.ndarray
    node_xyz_mm: np.ndarray
    solver_result: object
    warnings: list[str]


def _validate_inputs(v_mm: float, h_mm: float, frequency_hz: float, radius_mm: float) -> None:
    vals = (v_mm, h_mm, frequency_hz, radius_mm)
    if not all(math.isfinite(float(x)) for x in vals):
        raise ValueError("All dimensions and frequency must be finite numbers.")
    if v_mm <= 0:
        raise ValueError("Vertical arm length V must be greater than zero.")
    if h_mm < 0:
        raise ValueError("Horizontal arm length H cannot be negative.")
    if frequency_hz <= 0:
        raise ValueError("Operating frequency must be greater than zero.")
    if radius_mm <= 0:
        raise ValueError("Conductor radius must be greater than zero.")


def solve_user_geometry(
    vertical_length_mm: float,
    horizontal_length_mm: float,
    frequency_hz: float,
    *,
    wire_radius_mm: float = 1.0,
    quadrature_order: int = 8,
    include_pec_image: bool = False,
    max_elements: int = 1200,
) -> OnDemandMoMResult:
    """Solve any finite positive 90-degree geometry within practical resources.

    The input is not clipped to the training dataset. Mesh spacing is selected
    from wavelength and a 2.5 mm nominal ceiling. Because the current solver
    assembles a dense matrix, a transparent element-count guard prevents an
    accidental multi-gigabyte solve.
    """
    v = float(vertical_length_mm)
    h = float(horizontal_length_mm)
    f = float(frequency_hz)
    radius = float(wire_radius_mm)
    _validate_inputs(v, h, f, radius)

    wavelength_mm = C0 / f * 1000.0
    segment_mm = min(2.5, wavelength_mm / 20.0)
    if not math.isfinite(segment_mm) or segment_mm <= 0:
        raise ValueError("Could not determine a stable mesh spacing for this frequency.")

    estimated_elements = max(1, math.ceil(v / segment_mm)) + (math.ceil(h / segment_mm) if h > 0 else 0)
    if estimated_elements > max_elements:
        raise ValueError(
            f"This request requires approximately {estimated_elements:,} MoM segments, "
            f"exceeding the current dense-solver safety limit of {max_elements:,}. "
            "The input is not restricted by the training range; this limit is due to "
            "the computational cost of the current dense EFIE solver. Use a scalable "
            "iterative/sparse solver to handle larger electrical sizes."
        )

    mesh = build_mesh(
        vertical_length_mm=v,
        horizontal_length_mm=h,
        bend_angle_deg=90.0,
        segment_length_mm=segment_mm,
        wire_radius_mm=radius,
    )
    if mesh.n_elements > max_elements:
        raise ValueError(
            f"Generated mesh has {mesh.n_elements:,} elements; safety limit is {max_elements:,}."
        )

    result = solve_mom(
        mesh,
        frequency_hz=f,
        voltage_V=1.0 + 0.0j,
        quadrature_order=int(quadrature_order),
        include_pec_image=bool(include_pec_image),
    )
    nodal_current = reconstruct_nodal_currents(result)

    nodes = mesh.nodes
    distance = [0.0]
    for i in range(1, len(nodes)):
        a, b = nodes[i - 1], nodes[i]
        ds_mm = math.sqrt(
            (b.x_m - a.x_m) ** 2 +
            (b.y_m - a.y_m) ** 2 +
            (b.z_m - a.z_m) ** 2
        ) * 1000.0
        distance.append(distance[-1] + ds_mm)

    warnings = [
        "Result is a direct thin-wire EFIE/MoM solve, not a trained-CNO prediction.",
        "The solver uses a 1 mm wire radius by default and a point-node feed excitation.",
        "PEC image interaction is disabled to match the current dataset configuration.",
        "Numerical execution does not by itself establish physical validation or mesh convergence.",
    ]
    if radius / wavelength_mm > 0.02:
        warnings.append(
            "Wire radius is relatively large compared with wavelength; check thin-wire model validity."
        )
    if min(v, max(h, 1e-12)) < 2.0 * radius:
        warnings.append(
            "At least one arm dimension is comparable to the wire diameter; thin-wire assumptions may be poor."
        )
    if result.condition_number > 1e10:
        warnings.append("EFIE matrix is poorly conditioned; treat the result with caution.")

    return OnDemandMoMResult(
        vertical_length_mm=v,
        horizontal_length_mm=h,
        frequency_hz=f,
        wavelength_mm=wavelength_mm,
        segment_length_mm=segment_mm,
        n_elements=mesh.n_elements,
        impedance_ohm=complex(result.input_impedance_ohm),
        feed_current_a=complex(result.feed_current_A),
        condition_number=float(result.condition_number),
        distance_mm=np.asarray(distance, dtype=float),
        current_a=np.asarray(nodal_current, dtype=complex),
        node_xyz_mm=np.asarray([[n.x_m, n.y_m, n.z_m] for n in nodes], dtype=float) * 1000.0,
        solver_result=result,
        warnings=warnings,
    )
