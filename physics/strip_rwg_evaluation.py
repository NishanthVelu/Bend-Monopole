
"""Evaluate RWG basis functions on triangular surface points.

The RWG basis convention matches physics.strip_rwg_basis:
    f_plus  = l / (2 A_plus)  * (r - r_free_plus)
    f_minus = -l / (2 A_minus) * (r - r_free_minus)

The mesh may be rigidly transformed into physical coordinates, provided
the supplied vertices, areas and evaluation points use the same frame.
"""

from __future__ import annotations

import numpy as np

from physics.strip_rwg_basis import RWGBasis, RWGBasisFunction


def evaluate_rwg_on_triangle(
    basis_function: RWGBasisFunction,
    triangle_index: int,
    points_m: np.ndarray,
    vertices_m: np.ndarray,
) -> np.ndarray:
    """Evaluate one RWG function at points on one of its support triangles.

    Returns an array with shape (number_of_points, 3), in inverse metres.
    Returns zero outside the function's two support triangles.
    """
    points = np.asarray(points_m, dtype=float)
    vertices = np.asarray(vertices_m, dtype=float)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_m must have shape (N, 3).")

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices_m must have shape (number_of_vertices, 3).")

    if not np.all(np.isfinite(points)) or not np.all(np.isfinite(vertices)):
        raise ValueError("Coordinates must be finite.")

    result = np.zeros((len(points), 3), dtype=float)

    if triangle_index == basis_function.plus_triangle:
        free_vertex = basis_function.plus_free_vertex
        area = basis_function.plus_area_m2
        sign = 1.0
    elif triangle_index == basis_function.minus_triangle:
        free_vertex = basis_function.minus_free_vertex
        area = basis_function.minus_area_m2
        sign = -1.0
    else:
        return result

    if free_vertex < 0 or free_vertex >= len(vertices):
        raise ValueError("Free-vertex index is outside vertices_m.")

    if not np.isfinite(area) or area <= 0.0:
        raise ValueError("Support triangle area must be positive and finite.")

    free_point = vertices[free_vertex]

    result = (
        sign
        * basis_function.edge_length_m
        / (2.0 * area)
        * (points - free_point[None, :])
    )

    return result


def evaluate_rwg_divergence(
    basis_function: RWGBasisFunction,
    triangle_index: int,
) -> float:
    """Return the constant surface divergence on a support triangle."""
    if triangle_index == basis_function.plus_triangle:
        return (
            basis_function.edge_length_m
            / basis_function.plus_area_m2
        )

    if triangle_index == basis_function.minus_triangle:
        return (
            -basis_function.edge_length_m
            / basis_function.minus_area_m2
        )

    return 0.0


def evaluate_all_rwg_on_triangle(
    basis: RWGBasis,
    triangle_index: int,
    points_m: np.ndarray,
    vertices_m: np.ndarray,
) -> np.ndarray:
    """Evaluate all basis functions on one triangle.

    Returns shape (number_of_basis_functions, number_of_points, 3).
    """
    points = np.asarray(points_m, dtype=float)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_m must have shape (N, 3).")

    values = np.zeros(
        (basis.number_of_functions, len(points), 3),
        dtype=float,
    )

    for index, function in enumerate(basis.functions):
        values[index] = evaluate_rwg_on_triangle(
            function,
            triangle_index,
            points,
            vertices_m,
        )

    return values
