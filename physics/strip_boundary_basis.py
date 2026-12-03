
"""Boundary-edge metadata for the strip-surface MoM model.

This module classifies boundary edges. It does not yet define
half-RWG functions or assemble an electromagnetic source.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from physics.strip_rwg_basis import RWGBasis, build_rwg_basis


@dataclass(frozen=True)
class BoundaryEdgeInfo:
    edge: tuple[int, int]
    adjacent_triangle: int
    edge_length_m: float
    is_feed_edge: bool


@dataclass(frozen=True)
class BoundaryBasisMetadata:
    interior_basis: RWGBasis
    feed_boundary_edges: tuple[BoundaryEdgeInfo, ...]
    other_boundary_edges: tuple[BoundaryEdgeInfo, ...]

    @property
    def number_of_feed_edges(self) -> int:
        return len(self.feed_boundary_edges)

    @property
    def number_of_other_boundary_edges(self) -> int:
        return len(self.other_boundary_edges)


def build_boundary_basis_metadata(mesh: Any) -> BoundaryBasisMetadata:
    """Classify feed and non-feed edges on the surface boundary."""

    basis = build_rwg_basis(mesh)
    vertices = np.asarray(mesh.vertices_m, dtype=float)

    if not hasattr(mesh, "feed_edges"):
        raise AttributeError("Mesh must provide a 'feed_edges' collection.")

    feed_edges = {
        tuple(sorted(map(int, edge)))
        for edge in mesh.feed_edges
    }

    boundary_set = set(basis.boundary_edges)

    invalid_feed_edges = feed_edges - boundary_set
    if invalid_feed_edges:
        raise ValueError(
            "Every feed edge must belong to the surface boundary. "
            f"Invalid feed edges: {sorted(invalid_feed_edges)}"
        )

    feed_info = []
    other_info = []

    for edge in basis.boundary_edges:
        adjacent = basis.edge_to_triangles[edge]

        if len(adjacent) != 1:
            raise ValueError(
                f"Boundary edge {edge} must have exactly one adjacent triangle."
            )

        a, b = edge
        length_m = float(np.linalg.norm(vertices[a] - vertices[b]))

        info = BoundaryEdgeInfo(
            edge=edge,
            adjacent_triangle=adjacent[0],
            edge_length_m=length_m,
            is_feed_edge=edge in feed_edges,
        )

        if info.is_feed_edge:
            feed_info.append(info)
        else:
            other_info.append(info)

    return BoundaryBasisMetadata(
        interior_basis=basis,
        feed_boundary_edges=tuple(feed_info),
        other_boundary_edges=tuple(other_info),
    )
