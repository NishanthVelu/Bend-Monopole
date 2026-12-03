
"""Place the flat-strip monopole above an infinite PEC ground plane.

The existing 2D surface mesh is interpreted in the following way:
    local x -> physical x
    local y -> physical z
    local z -> physical y = 0

The infinite PEC ground plane is z = 0.
The bottom feed edge is located at z = feed_gap_mm.
"""

from dataclasses import dataclass
import numpy as np

from physics.strip_surface_mesh import (
    SurfaceMesh,
    build_strip_surface_mesh,
)


@dataclass
class Strip3DGeometry:
    """3D strip geometry and its feed boundary."""

    vertices_m: np.ndarray
    triangles: np.ndarray
    feed_edges: np.ndarray
    width_mm: float
    vertical_length_mm: float
    horizontal_length_mm: float
    feed_gap_mm: float
    ground_plane_z_m: float
    ground_plane_model: str

    @property
    def feed_edge_lengths_m(self) -> np.ndarray:
        """Length of each feed edge in metres."""
        points = self.vertices_m[self.feed_edges]
        return np.linalg.norm(
            points[:, 1, :] - points[:, 0, :],
            axis=1,
        )

    @property
    def total_feed_width_m(self) -> float:
        """Total width represented by the feed edges."""
        return float(np.sum(self.feed_edge_lengths_m))

    @property
    def minimum_ground_clearance_m(self) -> float:
        """Minimum vertical separation from the PEC plane."""
        return float(
            np.min(self.vertices_m[:, 2]) - self.ground_plane_z_m
        )


def place_strip_above_ground(
    mesh: SurfaceMesh,
    feed_gap_mm: float = 1.0,
) -> Strip3DGeometry:
    """Map the planar L-shaped mesh into physical 3D coordinates.

    Args:
        mesh: Existing validated flat-strip surface mesh.
        feed_gap_mm: Positive distance between the strip bottom and
            the infinite PEC ground plane.

    Returns:
        Strip3DGeometry with coordinates in metres.

    Note:
        This function constructs geometry only. It does not assemble
        an EFIE matrix, PEC image Green's function, or source RHS.
    """
    gap = float(feed_gap_mm)

    if not np.isfinite(gap) or gap <= 0.0:
        raise ValueError(
            "feed_gap_mm must be finite and strictly positive"
        )

    vertices_2d = np.asarray(mesh.vertices_m, dtype=float)
    triangles = np.asarray(mesh.triangles, dtype=np.int64)
    feed_edges = np.asarray(mesh.feed_edges, dtype=np.int64)

    if vertices_2d.ndim != 2 or vertices_2d.shape[1] != 3:
        raise ValueError("Mesh vertices must have shape (N, 3)")

    if len(vertices_2d) == 0:
        raise ValueError("Mesh contains no vertices")

    if not np.all(np.isfinite(vertices_2d)):
        raise ValueError("Mesh vertices contain NaN or infinity")

    if np.any(triangles < 0) or np.any(triangles >= len(vertices_2d)):
        raise ValueError("Triangle references an invalid vertex")

    if np.any(feed_edges < 0) or np.any(feed_edges >= len(vertices_2d)):
        raise ValueError("Feed edge references an invalid vertex")

    # Local coordinates are in metres.
    # Physical coordinates: (x, y, z) = (local_x, 0, local_y + gap).
    vertices_3d = np.column_stack(
        (
            vertices_2d[:, 0],
            np.zeros(len(vertices_2d), dtype=float),
            vertices_2d[:, 1] + gap * 1e-3,
        )
    )

    ground_z_m = 0.0

    result = Strip3DGeometry(
        vertices_m=vertices_3d,
        triangles=triangles.copy(),
        feed_edges=feed_edges.copy(),
        width_mm=mesh.width_mm,
        vertical_length_mm=mesh.vertical_length_mm,
        horizontal_length_mm=mesh.horizontal_length_mm,
        feed_gap_mm=gap,
        ground_plane_z_m=ground_z_m,
        ground_plane_model="infinite_ideal_PEC_at_z0",
    )

    # Validate the placement before returning it.
    if not np.allclose(vertices_3d[:, 1], 0.0, atol=1e-12):
        raise RuntimeError("Strip is not in the intended x-z plane")

    if np.any(vertices_3d[:, 2] <= ground_z_m):
        raise RuntimeError(
            "Strip intersects or falls below the ground plane"
        )

    feed_points = vertices_3d[result.feed_edges]

    if not np.allclose(
        feed_points[:, :, 2],
        gap * 1e-3,
        atol=1e-12,
    ):
        raise RuntimeError(
            "Feed edge is not located at the requested feed gap"
        )

    expected_width_m = result.width_mm * 1e-3

    if not np.isclose(
        result.total_feed_width_m,
        expected_width_m,
        rtol=1e-9,
        atol=1e-12,
    ):
        raise RuntimeError("3D feed width does not match strip width")

    return result


def build_strip_3d_geometry(
    vertical_length_mm: float,
    horizontal_length_mm: float,
    width_mm: float = 2.0,
    max_cell_size_mm: float = 2.5,
    feed_gap_mm: float = 1.0,
) -> Strip3DGeometry:
    """Build a surface mesh and place it above the PEC ground plane."""
    mesh = build_strip_surface_mesh(
        vertical_length_mm=vertical_length_mm,
        horizontal_length_mm=horizontal_length_mm,
        width_mm=width_mm,
        max_cell_size_mm=max_cell_size_mm,
    )

    return place_strip_above_ground(
        mesh=mesh,
        feed_gap_mm=feed_gap_mm,
    )
