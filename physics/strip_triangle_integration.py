
"""Triangle-pair quadrature for surface EFIE assembly.

This module supports regular, well-separated triangle pairs only.
It deliberately rejects self, touching, and conservatively classified
near interactions. It does not claim to implement singularity subtraction
or a complete singular/near-singular integration scheme.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class TriangleQuadrature:
    """Physical quadrature points and weights for one triangle."""

    points_m: np.ndarray
    weights_m2: np.ndarray
    area_m2: float


def _validate_triangle(
    vertices_m: np.ndarray,
    name: str = "triangle",
) -> np.ndarray:
    """Validate and return three finite 3D triangle vertices."""
    vertices = np.asarray(vertices_m, dtype=float)

    if vertices.shape != (3, 3):
        raise ValueError(f"{name} must have shape (3, 3).")

    if not np.all(np.isfinite(vertices)):
        raise ValueError(f"{name} coordinates must be finite.")

    cross = np.cross(
        vertices[1] - vertices[0],
        vertices[2] - vertices[0],
    )
    area = 0.5 * float(np.linalg.norm(cross))

    if not np.isfinite(area) or area <= 0.0:
        raise ValueError(f"{name} must have positive finite area.")

    return vertices


def triangle_quadrature(
    vertices_m: np.ndarray,
) -> TriangleQuadrature:
    """Return a 7-point degree-5 Dunavant rule on a physical triangle.

    The reference weights sum to one. Physical weights therefore sum
    to the triangle area, measured in square metres.
    """
    vertices = _validate_triangle(vertices_m)

    # Barycentric coordinates and normalized weights for the 7-point rule.
    barycentric = np.array([
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [0.059715871789770, 0.470142064105115, 0.470142064105115],
        [0.470142064105115, 0.059715871789770, 0.470142064105115],
        [0.470142064105115, 0.470142064105115, 0.059715871789770],
        [0.797426985353087, 0.101286507323456, 0.101286507323456],
        [0.101286507323456, 0.797426985353087, 0.101286507323456],
        [0.101286507323456, 0.101286507323456, 0.797426985353087],
    ])

    normalized_weights = np.array([
        0.225000000000000,
        0.132394152788506,
        0.132394152788506,
        0.132394152788506,
        0.125939180544827,
        0.125939180544827,
        0.125939180544827,
    ])

    area = 0.5 * float(np.linalg.norm(
        np.cross(
            vertices[1] - vertices[0],
            vertices[2] - vertices[0],
        )
    ))

    points = barycentric @ vertices
    weights = normalized_weights * area

    return TriangleQuadrature(
        points_m=points,
        weights_m2=weights,
        area_m2=area,
    )


def _diameter(vertices: np.ndarray) -> float:
    """Maximum distance between triangle vertices."""
    differences = vertices[:, None, :] - vertices[None, :, :]
    return float(np.max(np.linalg.norm(differences, axis=2)))


def _validate_regular_pair(
    receiver_vertices_m: np.ndarray,
    source_vertices_m: np.ndarray,
    receiver_vertex_ids: tuple[int, int, int] | None,
    source_vertex_ids: tuple[int, int, int] | None,
    near_distance_factor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reject pairs that require singular or near-singular treatment."""
    receiver = _validate_triangle(receiver_vertices_m, "receiver triangle")
    source = _validate_triangle(source_vertices_m, "source triangle")

    if not np.isfinite(near_distance_factor) or near_distance_factor < 0.0:
        raise ValueError("near_distance_factor must be finite and nonnegative.")

    if receiver_vertex_ids is not None and source_vertex_ids is not None:
        if len(set(receiver_vertex_ids) & set(source_vertex_ids)) > 0:
            raise ValueError(
                "Triangles share a vertex; use singular/near-singular "
                "integration instead."
            )

    receiver_center = np.mean(receiver, axis=0)
    source_center = np.mean(source, axis=0)
    center_distance = float(np.linalg.norm(receiver_center - source_center))

    scale = max(_diameter(receiver), _diameter(source))
    if center_distance <= near_distance_factor * scale:
        raise ValueError(
            "Triangle pair is classified as near-singular; "
            "use a dedicated near-interaction integration method."
        )

    return receiver, source


def integrate_regular_triangle_pair(
    receiver_vertices_m: np.ndarray,
    source_vertices_m: np.ndarray,
    kernel: Callable[[np.ndarray, np.ndarray], complex | np.ndarray],
    *,
    receiver_vertex_ids: tuple[int, int, int] | None = None,
    source_vertex_ids: tuple[int, int, int] | None = None,
    near_distance_factor: float = 2.0,
) -> complex | np.ndarray:
    """Integrate a kernel over a regular triangle pair.

    Computes:
        integral_receiver integral_source
            kernel(r, r') dS' dS

    The kernel receives two 3D points in metres. It may return a scalar
    or a fixed-shape numeric array, such as a 3x3 Green tensor.

    The result is multiplied by both physical triangle areas through
    the quadrature weights. The function rejects self, shared-vertex,
    and conservatively classified near interactions.
    """
    receiver, source = _validate_regular_pair(
        receiver_vertices_m,
        source_vertices_m,
        receiver_vertex_ids,
        source_vertex_ids,
        near_distance_factor,
    )

    receiver_quad = triangle_quadrature(receiver)
    source_quad = triangle_quadrature(source)

    result = None

    for i, receiver_point in enumerate(receiver_quad.points_m):
        for j, source_point in enumerate(source_quad.points_m):
            distance = float(np.linalg.norm(receiver_point - source_point))

            if distance <= 0.0:
                raise ValueError(
                    "Coincident quadrature points encountered; "
                    "singularity-aware integration is required."
                )

            value = np.asarray(
                kernel(receiver_point, source_point),
                dtype=np.complex128,
            )

            if not np.all(np.isfinite(value)):
                raise ValueError("Kernel returned non-finite values.")

            if result is None:
                result = np.zeros(value.shape, dtype=np.complex128)
            elif result.shape != value.shape:
                raise ValueError("Kernel output shape changed during integration.")

            result += (
                receiver_quad.weights_m2[i]
                * source_quad.weights_m2[j]
                * value
            )

    if result is None:
        raise RuntimeError("Quadrature produced no evaluations.")

    if result.ndim == 0:
        return complex(result)

    return result
