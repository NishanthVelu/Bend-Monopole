
"""Feed-edge definition for the flat-strip monopole surface mesh.

This module validates and describes the feed boundary. It does not
assemble the electromagnetic MoM excitation vector.

Coordinates are inherited from SurfaceMesh and expressed in metres.
"""

from dataclasses import dataclass
import numpy as np

from physics.strip_surface_mesh import SurfaceMesh


@dataclass
class EdgeFeedDefinition:
    """Geometric and numerical description of a bottom-edge feed."""

    feed_edges: np.ndarray
    adjacent_triangles: np.ndarray
    edge_lengths_m: np.ndarray
    normalized_edge_weights: np.ndarray
    total_feed_width_m: float
    source_voltage_v: complex
    feed_type: str
    ground_plane_model: str


def build_edge_feed(
    mesh: SurfaceMesh,
    source_voltage_v: complex = 1.0 + 0.0j,
) -> EdgeFeedDefinition:
    """Validate the bottom feed edge and construct normalized edge weights.

    The weights are proportional to feed-edge lengths and sum to one.
    They describe the feed geometry only. They are not a MoM RHS vector.

    Args:
        mesh: Validated SurfaceMesh object.
        source_voltage_v: Reference source voltage, in volts.

    Returns:
        EdgeFeedDefinition containing feed-edge connectivity and weights.
    """
    vertices = np.asarray(mesh.vertices_m, dtype=float)
    triangles = np.asarray(mesh.triangles, dtype=np.int64)
    feed_edges = np.asarray(mesh.feed_edges, dtype=np.int64)

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices_m must have shape (N, 3)")

    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("triangles must have shape (M, 3)")

    if feed_edges.ndim != 2 or feed_edges.shape[1] != 2:
        raise ValueError("feed_edges must have shape (K, 2)")

    if len(feed_edges) == 0:
        raise ValueError("The mesh has no feed edges")

    if not np.all(np.isfinite(vertices)):
        raise ValueError("Mesh vertices contain NaN or infinity")

    if not np.isfinite(source_voltage_v):
        raise ValueError("source_voltage_v must be finite")

    if np.any(feed_edges < 0) or np.any(feed_edges >= len(vertices)):
        raise ValueError("Feed edge references an invalid vertex")

    # Count triangle incidence for each undirected edge and identify
    # the triangle adjacent to every feed edge.
    edge_to_triangles = {}

    for tri_id, tri in enumerate(triangles):
        for i, j in ((0, 1), (1, 2), (2, 0)):
            edge = tuple(sorted((int(tri[i]), int(tri[j]))))
            edge_to_triangles.setdefault(edge, []).append(tri_id)

    adjacent_triangles = []
    canonical_feed_edges = []

    for edge_array in feed_edges:
        edge = tuple(sorted(map(int, edge_array)))
        canonical_feed_edges.append(edge)

        attached = edge_to_triangles.get(edge, [])

        if len(attached) != 1:
            raise ValueError(
                f"Feed edge {edge} must belong to exactly one triangle; "
                f"found {len(attached)}"
            )

        adjacent_triangles.append(attached[0])

    # Reject duplicate feed edges.
    if len(set(canonical_feed_edges)) != len(canonical_feed_edges):
        raise ValueError("Duplicate feed edges detected")

    feed_edges = np.asarray(canonical_feed_edges, dtype=np.int64)
    adjacent_triangles = np.asarray(adjacent_triangles, dtype=np.int64)

    # Confirm all feed edges lie on y=0.
    feed_points = vertices[feed_edges]

    if not np.allclose(feed_points[:, :, 1], 0.0, atol=1e-12):
        raise ValueError("All feed edges must lie on y=0")

    # Calculate edge lengths.
    edge_lengths_m = np.linalg.norm(
        feed_points[:, 1, :] - feed_points[:, 0, :],
        axis=1,
    )

    if np.any(edge_lengths_m <= 0.0):
        raise ValueError("Feed contains a zero-length edge")

    total_width_m = float(np.sum(edge_lengths_m))

    expected_width_m = mesh.width_mm * 1e-3

    if not np.isclose(
        total_width_m,
        expected_width_m,
        rtol=1e-9,
        atol=1e-12,
    ):
        raise ValueError(
            f"Feed edges span {total_width_m * 1000:.9f} mm; "
            f"expected {expected_width_m * 1000:.9f} mm"
        )

    # Geometric weights: each edge receives a fraction proportional
    # to its length. This is NOT the electromagnetic source RHS.
    weights = edge_lengths_m / total_width_m

    if not np.isclose(np.sum(weights), 1.0, atol=1e-12):
        raise RuntimeError("Normalized feed weights do not sum to one")

    return EdgeFeedDefinition(
        feed_edges=feed_edges,
        adjacent_triangles=adjacent_triangles,
        edge_lengths_m=edge_lengths_m,
        normalized_edge_weights=weights,
        total_feed_width_m=total_width_m,
        source_voltage_v=complex(source_voltage_v),
        feed_type="bottom_boundary_edge",
        ground_plane_model="infinite_ideal_PEC",
    )
