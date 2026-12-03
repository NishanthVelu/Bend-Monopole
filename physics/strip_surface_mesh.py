
"""Triangular surface mesh for a flat L-shaped monopole strip."""

from dataclasses import dataclass
from collections import Counter
import numpy as np


@dataclass
class SurfaceMesh:
    """Triangular surface mesh, with coordinates expressed in metres."""

    vertices_m: np.ndarray
    triangles: np.ndarray
    feed_edges: np.ndarray
    width_mm: float
    vertical_length_mm: float
    horizontal_length_mm: float

    @property
    def triangle_areas_m2(self) -> np.ndarray:
        """Return the area of each triangle in square metres."""
        points = self.vertices_m[self.triangles]
        cross = np.cross(
            points[:, 1] - points[:, 0],
            points[:, 2] - points[:, 0],
        )
        return 0.5 * np.linalg.norm(cross, axis=1)

    @property
    def total_area_m2(self) -> float:
        """Return the total triangle area in square metres."""
        return float(np.sum(self.triangle_areas_m2))

    @property
    def boundary_edges(self) -> np.ndarray:
        """Return edges belonging to exactly one triangle."""
        counts = Counter()

        for triangle in self.triangles:
            for i, j in ((0, 1), (1, 2), (2, 0)):
                edge = tuple(sorted((int(triangle[i]), int(triangle[j]))))
                counts[edge] += 1

        return np.asarray(
            [edge for edge, count in counts.items() if count == 1],
            dtype=np.int64,
        ).reshape(-1, 2)


def _axis_grid(
    breakpoints_mm: list[float],
    max_spacing_mm: float,
) -> np.ndarray:
    """Subdivide intervals while preserving every geometry breakpoint."""
    if max_spacing_mm <= 0:
        raise ValueError("max_spacing_mm must be positive")

    points = sorted(set(float(x) for x in breakpoints_mm))
    result = [points[0]]

    for start, end in zip(points[:-1], points[1:]):
        length = end - start

        if length <= 0:
            continue

        n_segments = max(1, int(np.ceil(length / max_spacing_mm)))
        interval = np.linspace(start, end, n_segments + 1)

        result.extend(interval[1:].tolist())

    return np.asarray(result, dtype=float)


def build_strip_surface_mesh(
    vertical_length_mm: float,
    horizontal_length_mm: float,
    width_mm: float = 2.0,
    max_cell_size_mm: float = 2.5,
) -> SurfaceMesh:
    """
    Construct a non-overlapping triangular mesh for the union of two strips.

    Vertical strip:
        x in [-width/2, width/2]
        y in [0, vertical_length]

    Horizontal strip:
        x in [0, horizontal_length]
        y in [vertical_length-width/2, vertical_length+width/2]

    The horizontal and vertical strips overlap geometrically at the bend.
    Cells are included only once, so the overlap is not double-counted.

    Coordinates returned in SurfaceMesh.vertices_m are in metres.

    max_cell_size_mm is interpreted here as the maximum permitted triangle
    edge length. Grid spacing is reduced by sqrt(2) so cell diagonals also
    satisfy this limit.
    """
    lv = float(vertical_length_mm)
    lh = float(horizontal_length_mm)
    width = float(width_mm)
    max_edge = float(max_cell_size_mm)

    if not np.isfinite([lv, lh, width, max_edge]).all():
        raise ValueError("All dimensions must be finite")

    if lv <= 0:
        raise ValueError("vertical_length_mm must be positive")

    if lh < 0:
        raise ValueError("horizontal_length_mm cannot be negative")

    if width <= 0:
        raise ValueError("width_mm must be positive")

    if max_edge <= 0:
        raise ValueError("max_cell_size_mm must be positive")

    half = width / 2.0

    # Every rectangular boundary is a grid breakpoint.
    x_breakpoints = [-half, 0.0, half]
    if lh > 0:
        x_breakpoints.append(lh)

    y_breakpoints = [0.0, lv]

    if lv > half:
        y_breakpoints.append(lv - half)

    y_breakpoints.append(lv + half)

    # Conservative spacing guarantees rectangular cell diagonals
    # do not exceed the requested maximum edge length.
    max_axis_spacing = max_edge / np.sqrt(2.0)

    xs = _axis_grid(x_breakpoints, max_axis_spacing)
    ys = _axis_grid(y_breakpoints, max_axis_spacing)

    vertices_mm = []
    vertex_lookup = {}
    triangles = []

    def vertex_id(x: float, y: float) -> int:
        """Return a shared vertex index for a grid coordinate."""
        key = (round(float(x), 12), round(float(y), 12))

        if key not in vertex_lookup:
            vertex_lookup[key] = len(vertices_mm)
            vertices_mm.append([float(x), float(y), 0.0])

        return vertex_lookup[key]

    # Midpoint inclusion constructs the union of the two rectangles.
    for ix in range(len(xs) - 1):
        x0, x1 = xs[ix], xs[ix + 1]
        xm = 0.5 * (x0 + x1)

        for iy in range(len(ys) - 1):
            y0, y1 = ys[iy], ys[iy + 1]
            ym = 0.5 * (y0 + y1)

            in_vertical = (
                -half <= xm <= half
                and 0.0 <= ym <= lv
            )

            in_horizontal = (
                lh > 0.0
                and 0.0 <= xm <= lh
                and lv - half <= ym <= lv + half
            )

            if not (in_vertical or in_horizontal):
                continue

            # Counter-clockwise triangles, sharing the same diagonal.
            v00 = vertex_id(x0, y0)
            v10 = vertex_id(x1, y0)
            v11 = vertex_id(x1, y1)
            v01 = vertex_id(x0, y1)

            triangles.append([v00, v10, v11])
            triangles.append([v00, v11, v01])

    vertices_mm = np.asarray(vertices_mm, dtype=float)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)

    if len(triangles) == 0:
        raise RuntimeError("Mesh generation produced no triangles")

    # Build the boundary edge set from triangle connectivity.
    edge_counts = Counter()

    for tri in triangles:
        for i, j in ((0, 1), (1, 2), (2, 0)):
            edge_counts[tuple(sorted((int(tri[i]), int(tri[j]))))] += 1

    boundary_edges = [
        edge for edge, count in edge_counts.items() if count == 1
    ]

    # The feed boundary is the bottom edge of the vertical strip at y=0.
    feed_edges = []

    for edge in boundary_edges:
        p0 = vertices_mm[edge[0]]
        p1 = vertices_mm[edge[1]]

        if np.isclose(p0[1], 0.0) and np.isclose(p1[1], 0.0):
            feed_edges.append(edge)

    if not feed_edges:
        raise RuntimeError("No feed edges found on y=0")

    return SurfaceMesh(
        vertices_m=vertices_mm * 1e-3,
        triangles=triangles,
        feed_edges=np.asarray(feed_edges, dtype=np.int64).reshape(-1, 2),
        width_mm=width,
        vertical_length_mm=lv,
        horizontal_length_mm=lh,
    )
