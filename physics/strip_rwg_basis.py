
"""RWG basis metadata for a triangulated conducting surface.

This module identifies interior and boundary edges and constructs the
geometric data needed by Rao-Wilton-Glisson (RWG) basis functions.

It deliberately does not assemble an EFIE matrix or solve for currents.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np


Edge = tuple[int, int]


@dataclass(frozen=True)
class RWGBasisFunction:
    """One interior RWG basis function supported on two triangles.

    The plus/minus assignment is deterministic, based on triangle index.
    Its sign is a basis convention; the eventual EFIE assembly must use
    this same convention consistently.
    """

    edge: Edge
    edge_length_m: float
    plus_triangle: int
    minus_triangle: int
    plus_free_vertex: int
    minus_free_vertex: int
    plus_area_m2: float
    minus_area_m2: float


@dataclass(frozen=True)
class RWGBasis:
    """RWG basis functions and mesh-edge classification."""

    functions: tuple[RWGBasisFunction, ...]
    boundary_edges: tuple[Edge, ...]
    edge_to_triangles: dict[Edge, tuple[int, ...]]
    nonmanifold_edges: tuple[Edge, ...]
    triangle_areas_m2: np.ndarray

    @property
    def number_of_functions(self) -> int:
        return len(self.functions)

    @property
    def number_of_boundary_edges(self) -> int:
        return len(self.boundary_edges)


def _get_mesh_arrays(mesh: Any) -> tuple[np.ndarray, np.ndarray]:
    """Read vertices and triangles from a SurfaceMesh-like object."""

    if not hasattr(mesh, "vertices_m"):
        raise AttributeError("Mesh must provide a 'vertices_m' array.")

    if not hasattr(mesh, "triangles"):
        raise AttributeError("Mesh must provide a 'triangles' array.")

    vertices = np.asarray(mesh.vertices_m, dtype=float)
    triangles = np.asarray(mesh.triangles, dtype=int)

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices_m must have shape (number_of_vertices, 3).")

    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("triangles must have shape (number_of_triangles, 3).")

    if len(vertices) == 0 or len(triangles) == 0:
        raise ValueError("The surface mesh must contain vertices and triangles.")

    if not np.all(np.isfinite(vertices)):
        raise ValueError("Vertex coordinates must be finite.")

    if np.any(triangles < 0) or np.any(triangles >= len(vertices)):
        raise ValueError("Triangle indices contain invalid vertex references.")

    if np.any(
        (triangles[:, 0] == triangles[:, 1])
        | (triangles[:, 1] == triangles[:, 2])
        | (triangles[:, 2] == triangles[:, 0])
    ):
        raise ValueError("A triangle contains repeated vertex indices.")

    return vertices, triangles


def _triangle_areas(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Calculate triangle areas in square metres."""

    points = vertices[triangles]
    cross_products = np.cross(
        points[:, 1] - points[:, 0],
        points[:, 2] - points[:, 0],
    )
    areas = 0.5 * np.linalg.norm(cross_products, axis=1)

    if np.any(~np.isfinite(areas)) or np.any(areas <= 0.0):
        raise ValueError("Degenerate or invalid triangle detected.")

    return areas


def build_rwg_basis(mesh: Any) -> RWGBasis:
    """Build geometric RWG basis metadata from a triangular surface mesh.

    Edges shared by exactly two triangles receive one interior RWG
    function. Edges belonging to one triangle are recorded as boundary
    edges. Edges belonging to more than two triangles are flagged as
    non-manifold and are not used to create basis functions.
    """

    vertices, triangles = _get_mesh_arrays(mesh)
    areas = _triangle_areas(vertices, triangles)

    edge_incidence: dict[Edge, list[int]] = defaultdict(list)

    for triangle_index, triangle in enumerate(triangles):
        a, b, c = map(int, triangle)

        for first, second in ((a, b), (b, c), (c, a)):
            edge = (min(first, second), max(first, second))
            edge_incidence[edge].append(triangle_index)

    edge_to_triangles = {
        edge: tuple(sorted(indices))
        for edge, indices in edge_incidence.items()
    }

    boundary_edges = sorted(
        edge
        for edge, adjacent in edge_to_triangles.items()
        if len(adjacent) == 1
    )

    nonmanifold_edges = sorted(
        edge
        for edge, adjacent in edge_to_triangles.items()
        if len(adjacent) > 2
    )

    functions: list[RWGBasisFunction] = []

    for edge, adjacent in sorted(edge_to_triangles.items()):
        if len(adjacent) != 2:
            continue

        plus_triangle, minus_triangle = adjacent
        edge_a, edge_b = edge

        plus_vertices = set(map(int, triangles[plus_triangle]))
        minus_vertices = set(map(int, triangles[minus_triangle]))

        plus_free = plus_vertices - {edge_a, edge_b}
        minus_free = minus_vertices - {edge_a, edge_b}

        if len(plus_free) != 1 or len(minus_free) != 1:
            raise ValueError(
                f"Could not identify free vertices for edge {edge}."
            )

        edge_length = float(
            np.linalg.norm(vertices[edge_a] - vertices[edge_b])
        )

        if not np.isfinite(edge_length) or edge_length <= 0.0:
            raise ValueError(f"Invalid length for edge {edge}.")

        functions.append(
            RWGBasisFunction(
                edge=edge,
                edge_length_m=edge_length,
                plus_triangle=plus_triangle,
                minus_triangle=minus_triangle,
                plus_free_vertex=next(iter(plus_free)),
                minus_free_vertex=next(iter(minus_free)),
                plus_area_m2=float(areas[plus_triangle]),
                minus_area_m2=float(areas[minus_triangle]),
            )
        )

    return RWGBasis(
        functions=tuple(functions),
        boundary_edges=tuple(boundary_edges),
        edge_to_triangles=edge_to_triangles,
        nonmanifold_edges=tuple(nonmanifold_edges),
        triangle_areas_m2=areas,
    )


def rwg_divergence_magnitude(basis_function: RWGBasisFunction) -> tuple[float, float]:
    """Return the constant divergence magnitudes on the plus/minus triangles.

    For an RWG function:
        div(f+) = edge_length / area_plus
        div(f-) = -edge_length / area_minus

    The sign depends on the plus/minus convention used by this module.
    """

    return (
        basis_function.edge_length_m / basis_function.plus_area_m2,
        -basis_function.edge_length_m / basis_function.minus_area_m2,
    )
