
"""Geometric voltage-gap source definition for the strip monopole.

This module defines and validates a uniform voltage-gap source model.
It does not assemble an EFIE excitation vector or solve for currents.

Coordinates:
    Strip: x-z plane, y = 0
    Ground plane: z = 0
    Strip feed edge: z = gap
    Positive source field: +z, from ground toward the strip
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from physics.strip_3d_geometry import (
    Strip3DGeometry,
    build_strip_3d_geometry,
)


@dataclass(frozen=True)
class VoltageGapSource:
    """Validated geometry and parameters for a voltage-gap source."""

    feed_edges: np.ndarray
    ground_terminal_vertices_m: np.ndarray
    strip_terminal_vertices_m: np.ndarray
    edge_lengths_m: np.ndarray
    normalized_edge_weights: np.ndarray

    total_feed_width_m: float
    gap_m: float
    source_voltage_v: complex
    nominal_field_v_per_m: complex
    field_direction: tuple[float, float, float]

    source_type: str
    ground_plane_model: str
    model_status: str


def build_voltage_gap_source(
    geometry: Strip3DGeometry,
    source_voltage_v: complex = 1.0 + 0.0j,
) -> VoltageGapSource:
    """Build a uniform voltage-gap source description.

    The nominal field is V/gap, directed along +z. Ground-terminal
    points are the projections of feed-edge vertices onto z=0.

    IMPORTANT:
        nominal_field_v_per_m is a geometric source-model quantity.
        It is not yet an EFIE right-hand-side vector.
    """

    vertices = np.asarray(geometry.vertices_m, dtype=float)
    feed_edges = np.asarray(geometry.feed_edges, dtype=np.int64)

    voltage = complex(source_voltage_v)
    gap_m = float(geometry.feed_gap_mm) * 1e-3

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices_m must have shape (N, 3).")

    if len(vertices) == 0:
        raise ValueError("Geometry contains no vertices.")

    if not np.all(np.isfinite(vertices)):
        raise ValueError("Geometry vertices must be finite.")

    if feed_edges.ndim != 2 or feed_edges.shape[1] != 2:
        raise ValueError("feed_edges must have shape (K, 2).")

    if len(feed_edges) == 0:
        raise ValueError("At least one feed edge is required.")

    if np.any(feed_edges < 0) or np.any(feed_edges >= len(vertices)):
        raise ValueError("Feed edge references an invalid vertex.")

    if not np.isfinite(voltage.real) or not np.isfinite(voltage.imag):
        raise ValueError("Source voltage must be finite.")

    if not np.isfinite(gap_m) or gap_m <= 0.0:
        raise ValueError("Feed gap must be finite and positive.")

    if not np.isclose(
        geometry.ground_plane_z_m, 0.0, atol=1e-12
    ):
        raise ValueError(
            "This source model requires the ground plane at z=0."
        )

    # The strip lies in the x-z plane.
    if not np.allclose(vertices[:, 1], 0.0, atol=1e-12):
        raise ValueError("Strip must lie in the x-z plane (y=0).")

    feed_points = vertices[feed_edges]

    # The upper terminal must be at the bottom of the strip.
    if not np.allclose(
        feed_points[:, :, 2], gap_m, atol=1e-12
    ):
        raise ValueError(
            "Feed edges must lie at the specified gap height."
        )

    # Each ground terminal point is directly below a feed-edge vertex.
    ground_terminal_vertices = feed_points.copy()
    ground_terminal_vertices[:, :, 2] = 0.0

    # A uniform nominal field across the gap:
    # integral(E dot dl) = V, using a straight +z path.
    nominal_field = voltage / gap_m

    edge_lengths = np.linalg.norm(
        feed_points[:, 1, :] - feed_points[:, 0, :],
        axis=1,
    )

    if np.any(~np.isfinite(edge_lengths)) or np.any(edge_lengths <= 0.0):
        raise ValueError("Feed edges must have positive finite lengths.")

    # Reject duplicate feed edges, regardless of vertex ordering.
    canonical_edges = [
        tuple(sorted(map(int, edge)))
        for edge in feed_edges
    ]

    if len(set(canonical_edges)) != len(canonical_edges):
        raise ValueError("Duplicate feed edges detected.")

    total_width = float(np.sum(edge_lengths))
    if not np.isfinite(total_width) or total_width <= 0.0:
        raise ValueError("Total feed width must be positive and finite.")

    weights = edge_lengths / total_width

    if not np.isclose(np.sum(weights), 1.0, atol=1e-12):
        raise RuntimeError("Feed-edge weights do not sum to one.")

    expected_width_m = float(geometry.width_mm) * 1e-3
    if not np.isclose(
        total_width, expected_width_m, rtol=1e-9, atol=1e-12
    ):
        raise ValueError(
            "Total feed-edge length does not match the strip width."
        )

    if not np.isclose(
        geometry.minimum_ground_clearance_m,
        gap_m,
        atol=1e-12,
    ):
        raise ValueError(
            "Minimum ground clearance does not match the feed gap."
        )

    return VoltageGapSource(
        feed_edges=np.asarray(canonical_edges, dtype=np.int64),
        ground_terminal_vertices_m=ground_terminal_vertices,
        strip_terminal_vertices_m=feed_points.copy(),
        edge_lengths_m=edge_lengths,
        normalized_edge_weights=weights,
        total_feed_width_m=total_width,
        gap_m=gap_m,
        source_voltage_v=voltage,
        nominal_field_v_per_m=nominal_field,
        field_direction=(0.0, 0.0, 1.0),
        source_type="uniform_voltage_gap",
        ground_plane_model=geometry.ground_plane_model,
        model_status="GEOMETRY_VALIDATED_EFIE_EXCITATION_NOT_ASSEMBLED",
    )


def build_default_voltage_gap_source(
    vertical_length_mm: float,
    horizontal_length_mm: float,
    width_mm: float = 2.0,
    max_cell_size_mm: float = 2.5,
    feed_gap_mm: float = 1.0,
    source_voltage_v: complex = 1.0 + 0.0j,
) -> VoltageGapSource:
    """Build the provisional geometry and its voltage-gap source."""

    geometry = build_strip_3d_geometry(
        vertical_length_mm=vertical_length_mm,
        horizontal_length_mm=horizontal_length_mm,
        width_mm=width_mm,
        max_cell_size_mm=max_cell_size_mm,
        feed_gap_mm=feed_gap_mm,
    )

    return build_voltage_gap_source(
        geometry=geometry,
        source_voltage_v=source_voltage_v,
    )
