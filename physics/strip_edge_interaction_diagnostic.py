from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from physics.strip_em_kernel import (
    image_point,
    scalar_green_function,
    vector_potential_green_tensor,
)
from physics.strip_triangle_integration import triangle_quadrature
from physics.strip_rwg_evaluation import (
    evaluate_rwg_on_triangle,
    evaluate_rwg_divergence,
)


@dataclass(frozen=True)
class SharedEdgeDiagnosticResult:
    """Experimental quadrature results; not a validated EFIE interaction."""

    refinement_level: int
    direct_vector: complex
    direct_scalar: complex
    image_vector: complex
    image_scalar: complex

    @property
    def total_vector(self) -> complex:
        return self.direct_vector + self.image_vector

    @property
    def total_scalar(self) -> complex:
        return self.direct_scalar + self.image_scalar


def _validate_triangle(triangle: np.ndarray, name: str) -> np.ndarray:
    triangle = np.asarray(triangle, dtype=float)

    if triangle.shape != (3, 3):
        raise ValueError(f"{name} must have shape (3, 3).")
    if not np.all(np.isfinite(triangle)):
        raise ValueError(f"{name} contains non-finite coordinates.")

    area = 0.5 * np.linalg.norm(
        np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
    )
    if not np.isfinite(area) or area <= 0.0:
        raise ValueError(f"{name} must have positive finite area.")

    if np.min(triangle[:, 2]) <= 0.0:
        raise ValueError(
            f"{name} must lie strictly above the PEC plane z=0."
        )

    return triangle


def _subdivide_triangle(triangle: np.ndarray) -> list[np.ndarray]:
    """Split a triangle into four equal-area child triangles."""
    a, b, c = triangle
    ab = 0.5 * (a + b)
    bc = 0.5 * (b + c)
    ca = 0.5 * (c + a)

    return [
        np.array([a, ab, ca]),
        np.array([ab, b, bc]),
        np.array([ca, bc, c]),
        np.array([ab, bc, ca]),
    ]


def _uniform_subtriangles(
    triangle: np.ndarray, refinement_level: int
) -> list[np.ndarray]:
    pieces = [triangle]

    for _ in range(refinement_level):
        pieces = [
            child
            for piece in pieces
            for child in _subdivide_triangle(piece)
        ]

    return pieces


def integrate_shared_edge_diagnostic(
    receiver_bf,
    source_bf,
    receiver_triangle_index: int,
    source_triangle_index: int,
    receiver_triangle_ids: tuple[int, int, int],
    source_triangle_ids: tuple[int, int, int],
    receiver_triangle_m: np.ndarray,
    source_triangle_m: np.ndarray,
    global_vertices_m: np.ndarray,
    frequency_hz: float,
    *,
    refinement_level: int = 0,
) -> SharedEdgeDiagnosticResult:
    """Estimate direct and PEC-image integrals for two shared-edge triangles.

    WARNING:
        This uses uniformly refined product quadrature. It does not apply a
        singularity-removing coordinate transform, singularity subtraction,
        or an error-controlled adaptive algorithm. Treat results as
        convergence diagnostics only, not as validated EFIE matrix entries.

    The receiver and source triangle IDs must share exactly two vertex IDs.
    Both triangles must lie strictly above the PEC ground plane z=0.

    The returned integrals follow the existing RWG convention and the
    image convention used in strip_rwg_singular_integrals.py.
    """
    receiver = _validate_triangle(receiver_triangle_m, "receiver_triangle_m")
    source = _validate_triangle(source_triangle_m, "source_triangle_m")
    vertices = np.asarray(global_vertices_m, dtype=float)

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("global_vertices_m must have shape (N, 3).")
    if not np.all(np.isfinite(vertices)):
        raise ValueError("global_vertices_m contains non-finite values.")
    if len(set(receiver_triangle_ids) & set(source_triangle_ids)) != 2:
        raise ValueError("The supplied triangles must share exactly one edge.")
    if not isinstance(refinement_level, (int, np.integer)):
        raise ValueError("refinement_level must be an integer.")
    if refinement_level < 0 or refinement_level > 4:
        raise ValueError("refinement_level must be between 0 and 4.")
    if not np.isfinite(frequency_hz) or frequency_hz <= 0.0:
        raise ValueError("frequency_hz must be finite and positive.")

    for bf, triangle_index, name in (
        (receiver_bf, receiver_triangle_index, "receiver_bf"),
        (source_bf, source_triangle_index, "source_bf"),
    ):
        if triangle_index not in (bf.plus_triangle, bf.minus_triangle):
            raise ValueError(
                f"{name} must support its corresponding triangle index."
            )

    div_m = evaluate_rwg_divergence(
        receiver_bf, receiver_triangle_index
    )
    div_n = evaluate_rwg_divergence(
        source_bf, source_triangle_index
    )

    receiver_pieces = _uniform_subtriangles(receiver, refinement_level)
    source_pieces = _uniform_subtriangles(source, refinement_level)

    direct_vector = 0.0 + 0.0j
    direct_scalar = 0.0 + 0.0j
    image_vector = 0.0 + 0.0j
    image_scalar = 0.0 + 0.0j
    reflection = np.diag([-1.0, -1.0, 1.0])

    for receiver_piece in receiver_pieces:
        receiver_quad = triangle_quadrature(receiver_piece)

        for source_piece in source_pieces:
            source_quad = triangle_quadrature(source_piece)

            for i, observation in enumerate(receiver_quad.points_m):
                fm = evaluate_rwg_on_triangle(
                    receiver_bf,
                    receiver_triangle_index,
                    observation[None, :],
                    vertices,
                )[0]

                for j, source_point in enumerate(source_quad.points_m):
                    fn = evaluate_rwg_on_triangle(
                        source_bf,
                        source_triangle_index,
                        source_point[None, :],
                        vertices,
                    )[0]

                    weight = (
                        receiver_quad.weights_m2[i]
                        * source_quad.weights_m2[j]
                    )

                    # Direct Green-function contribution.
                    direct_tensor = vector_potential_green_tensor(
                        observation, source_point, frequency_hz
                    )
                    direct_g = scalar_green_function(
                        observation, source_point, frequency_hz
                    )

                    direct_vector += weight * np.dot(
                        fm, direct_tensor @ fn
                    )
                    direct_scalar += weight * div_m * div_n * direct_g

                    # PEC image contribution: reflect source across z=0.
                    reflected_source = image_point(source_point)
                    image_g = scalar_green_function(
                        observation, reflected_source, frequency_hz
                    )
                    image_tensor = image_g * reflection

                    image_vector += weight * np.dot(
                        fm, image_tensor @ fn
                    )
                    image_scalar -= weight * div_m * div_n * image_g

    values = (
        direct_vector,
        direct_scalar,
        image_vector,
        image_scalar,
    )
    if not all(
        np.isfinite(value.real) and np.isfinite(value.imag)
        for value in values
    ):
        raise FloatingPointError("Non-finite shared-edge diagnostic result.")

    return SharedEdgeDiagnosticResult(
        refinement_level=int(refinement_level),
        direct_vector=complex(direct_vector),
        direct_scalar=complex(direct_scalar),
        image_vector=complex(image_vector),
        image_scalar=complex(image_scalar),
    )
