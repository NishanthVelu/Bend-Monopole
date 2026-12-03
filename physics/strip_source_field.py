
"""Prescribed voltage-gap source field for the strip monopole.

This module defines a one-dimensional source field along the path
from the PEC ground plane to the strip feed edge.

It validates the source voltage by integrating E_z along that path.
It does NOT construct a complete 3D incident field or an EFIE RHS.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from physics.strip_3d_geometry import (
    Strip3DGeometry,
    build_strip_3d_geometry,
)


@dataclass(frozen=True)
class GapSourceField:
    """Prescribed field along a straight source path."""

    gap_m: float
    source_voltage_v: complex
    field_z_v_per_m: complex
    ground_z_m: float
    strip_z_m: float
    field_direction: tuple[float, float, float]
    source_type: str
    model_status: str

    def evaluate_ez(self, z_m: np.ndarray | float) -> np.ndarray:
        """Evaluate E_z along the source path.

        The field is uniform for 0 <= z <= gap. Values outside
        the gap are zero. This is a one-dimensional path model,
        not a spatially complete electromagnetic field.
        """
        z = np.asarray(z_m, dtype=float)

        if not np.all(np.isfinite(z)):
            raise ValueError("z coordinates must be finite.")

        result = np.zeros(z.shape, dtype=np.complex128)
        in_gap = (z >= self.ground_z_m) & (z <= self.strip_z_m)
        result[in_gap] = self.field_z_v_per_m

        return result

    def line_integral_v(self, number_of_points: int = 1001) -> complex:
        """Numerically integrate E_z dz from ground to strip."""
        if number_of_points < 2:
            raise ValueError("number_of_points must be at least 2.")

        z = np.linspace(
            self.ground_z_m,
            self.strip_z_m,
            number_of_points,
        )
        ez = self.evaluate_ez(z)

        return complex(np.trapezoid(ez, z))


def build_gap_source_field(
    geometry: Strip3DGeometry,
    source_voltage_v: complex = 1.0 + 0.0j,
) -> GapSourceField:
    """Build a prescribed uniform field along the voltage-gap path."""

    voltage = complex(source_voltage_v)
    gap_m = float(geometry.feed_gap_mm) * 1e-3
    ground_z_m = float(geometry.ground_plane_z_m)

    if not np.isfinite(voltage.real) or not np.isfinite(voltage.imag):
        raise ValueError("Source voltage must be finite.")

    if not np.isfinite(gap_m) or gap_m <= 0.0:
        raise ValueError("Feed gap must be finite and positive.")

    if not np.isfinite(ground_z_m):
        raise ValueError("Ground-plane coordinate must be finite.")

    if not np.isclose(ground_z_m, 0.0, atol=1e-12):
        raise ValueError("This model requires the ground plane at z=0.")

    if not np.isclose(
        geometry.minimum_ground_clearance_m,
        gap_m,
        atol=1e-12,
    ):
        raise ValueError(
            "Minimum ground clearance must equal the specified feed gap."
        )

    # The source field is oriented from ground toward the strip (+z).
    ez = voltage / gap_m

    return GapSourceField(
        gap_m=gap_m,
        source_voltage_v=voltage,
        field_z_v_per_m=ez,
        ground_z_m=ground_z_m,
        strip_z_m=ground_z_m + gap_m,
        field_direction=(0.0, 0.0, 1.0),
        source_type="prescribed_uniform_voltage_gap_path",
        model_status="PATH_INTEGRAL_VALIDATED_EFIE_RHS_NOT_ASSEMBLED",
    )


def build_default_gap_source_field(
    vertical_length_mm: float,
    horizontal_length_mm: float,
    width_mm: float = 2.0,
    max_cell_size_mm: float = 2.5,
    feed_gap_mm: float = 1.0,
    source_voltage_v: complex = 1.0 + 0.0j,
) -> GapSourceField:
    """Build provisional geometry and its prescribed gap-path field."""

    geometry = build_strip_3d_geometry(
        vertical_length_mm=vertical_length_mm,
        horizontal_length_mm=horizontal_length_mm,
        width_mm=width_mm,
        max_cell_size_mm=max_cell_size_mm,
        feed_gap_mm=feed_gap_mm,
    )

    return build_gap_source_field(
        geometry=geometry,
        source_voltage_v=source_voltage_v,
    )
