
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


InteractionType = Literal[
    "self",
    "edge_adjacent",
    "vertex_adjacent",
    "near",
    "regular",
]


@dataclass(frozen=True)
class TrianglePairClassification:
    """Geometric classification of a receiver/source triangle pair."""

    interaction_type: InteractionType
    minimum_distance_m: float
    receiver_diameter_m: float
    source_diameter_m: float
    shared_vertex_count: int


def _validate_triangle(
    vertices_m: np.ndarray,
    name: str,
) -> np.ndarray:
    vertices = np.asarray(vertices_m, dtype=float)

    if vertices.shape != (3, 3):
        raise ValueError(f"{name} must have shape (3, 3).")

    if not np.all(np.isfinite(vertices)):
        raise ValueError(f"{name} coordinates must be finite.")

    area_twice = np.linalg.norm(
        np.cross(
            vertices[1] - vertices[0],
            vertices[2] - vertices[0],
        )
    )

    if not np.isfinite(area_twice) or area_twice <= 0.0:
        raise ValueError(
            f"{name} must be a nondegenerate triangle."
        )

    return vertices


def _diameter(triangle: np.ndarray) -> float:
    """Return the maximum distance between triangle vertices."""

    differences = (
        triangle[:, None, :] - triangle[None, :, :]
    )

    return float(
        np.max(np.linalg.norm(differences, axis=2))
    )


def _point_segment_distance(
    point: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
) -> float:
    """Minimum distance from a point to a closed segment."""

    direction = end - start
    length_squared = float(
        np.dot(direction, direction)
    )

    if length_squared == 0.0:
        return float(np.linalg.norm(point - start))

    t = float(
        np.dot(point - start, direction) / length_squared
    )

    t = min(1.0, max(0.0, t))

    closest = start + t * direction

    return float(np.linalg.norm(point - closest))


def _point_triangle_distance(
    point: np.ndarray,
    triangle: np.ndarray,
) -> float:
    """Minimum Euclidean distance from a point to a closed triangle."""

    a, b, c = triangle

    ab = b - a
    ac = c - a
    ap = point - a

    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))

    if d1 <= 0.0 and d2 <= 0.0:
        return float(np.linalg.norm(ap))

    bp = point - b

    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))

    if d3 >= 0.0 and d4 <= d3:
        return float(np.linalg.norm(bp))

    vc = d1 * d4 - d3 * d2

    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)

        return float(
            np.linalg.norm(point - (a + v * ab))
        )

    cp = point - c

    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))

    if d6 >= 0.0 and d5 <= d6:
        return float(np.linalg.norm(cp))

    vb = d5 * d2 - d1 * d6

    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)

        return float(
            np.linalg.norm(point - (a + w * ac))
        )

    va = d3 * d6 - d5 * d4

    if (
        va <= 0.0
        and (d4 - d3) >= 0.0
        and (d5 - d6) >= 0.0
    ):
        denominator = (d4 - d3) + (d5 - d6)

        if denominator == 0.0:
            return min(
                _point_segment_distance(point, a, b),
                _point_segment_distance(point, b, c),
                _point_segment_distance(point, c, a),
            )

        w = (d4 - d3) / denominator

        return float(
            np.linalg.norm(point - (b + w * (c - b)))
        )

    # Perpendicular projection lies inside the triangle.
    normal = np.cross(ab, ac)

    return abs(float(np.dot(point - a, normal))) / float(
        np.linalg.norm(normal)
    )


def _segment_segment_distance(
    p1: np.ndarray,
    q1: np.ndarray,
    p2: np.ndarray,
    q2: np.ndarray,
) -> float:
    """Minimum distance between two closed 3D line segments."""

    u = q1 - p1
    v = q2 - p2
    w = p1 - p2

    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))

    eps = np.finfo(float).eps

    # Both segments degenerate into points.
    if a <= eps and c <= eps:
        return float(np.linalg.norm(p1 - p2))

    # First segment is a point.
    if a <= eps:
        return _point_segment_distance(p1, p2, q2)

    # Second segment is a point.
    if c <= eps:
        return _point_segment_distance(p2, p1, q1)

    denominator = a * c - b * b

    # Calculate the unconstrained closest point on segment 1.
    if denominator > eps * a * c:
        s = min(
            1.0,
            max(
                0.0,
                (b * e - c * d) / denominator,
            ),
        )
    else:
        # Nearly parallel segments.
        s = 0.0

    t = (b * s + e) / c

    # Clamp segment 2 and recompute segment 1.
    if t < 0.0:
        t = 0.0
        s = min(1.0, max(0.0, -d / a))

    elif t > 1.0:
        t = 1.0
        s = min(1.0, max(0.0, (b - d) / a))

    closest_1 = p1 + s * u
    closest_2 = p2 + t * v

    return float(
        np.linalg.norm(closest_1 - closest_2)
    )

def _segment_triangle_intersection(
    start: np.ndarray,
    end: np.ndarray,
    triangle: np.ndarray,
) -> bool:
    """
    Check whether a closed 3D segment intersects a triangle.

    Uses the Moller-Trumbore intersection algorithm.
    Coplanar cases are handled by the distance calculations
    in triangle_distance().
    """

    a, b, c = triangle

    direction = end - start
    edge1 = b - a
    edge2 = c - a

    h = np.cross(direction, edge2)
    determinant = float(np.dot(edge1, h))

    scale = (
        np.linalg.norm(direction)
        * np.linalg.norm(edge1)
        * np.linalg.norm(edge2)
    )

    if scale == 0.0:
        return False

    tolerance = 64.0 * np.finfo(float).eps * scale

    # Segment is parallel or nearly parallel to the triangle.
    if abs(determinant) <= tolerance:
        return False

    inverse_determinant = 1.0 / determinant

    s = start - a

    u = inverse_determinant * float(np.dot(s, h))

    q = np.cross(s, edge1)

    v = inverse_determinant * float(
        np.dot(direction, q)
    )

    t = inverse_determinant * float(
        np.dot(edge2, q)
    )

    barycentric_tolerance = 1e-12

    if u < -barycentric_tolerance:
        return False

    if v < -barycentric_tolerance:
        return False

    if u + v > 1.0 + barycentric_tolerance:
        return False

    if t < -barycentric_tolerance:
        return False

    if t > 1.0 + barycentric_tolerance:
        return False

    return True

def triangle_distance(
    triangle_a_m: np.ndarray,
    triangle_b_m: np.ndarray,
) -> float:
    """
    Calculate the minimum Euclidean distance between two
    nondegenerate triangles in 3D.

    Checks:
    1. Edge-through-triangle intersections.
    2. Vertex-to-triangle distances.
    3. Edge-to-edge distances.

    Returns zero when an intersection or contact is detected.
    """

    a = _validate_triangle(
        triangle_a_m,
        "triangle_a_m",
    )

    b = _validate_triangle(
        triangle_b_m,
        "triangle_b_m",
    )

    edges = (
        (0, 1),
        (1, 2),
        (2, 0),
    )

    # --------------------------------------------------
    # 1. Detect non-coplanar edge-through-face intersection
    # --------------------------------------------------

    for i, j in edges:
        if _segment_triangle_intersection(
            a[i],
            a[j],
            b,
        ):
            return 0.0

        if _segment_triangle_intersection(
            b[i],
            b[j],
            a,
        ):
            return 0.0

    # --------------------------------------------------
    # 2. Vertex-to-triangle distances
    # --------------------------------------------------

    distances = [
        _point_triangle_distance(point, b)
        for point in a
    ]

    distances.extend(
        _point_triangle_distance(point, a)
        for point in b
    )

    # --------------------------------------------------
    # 3. Edge-to-edge distances
    # --------------------------------------------------

    for ia, ja in edges:
        for ib, jb in edges:
            distances.append(
                _segment_segment_distance(
                    a[ia],
                    a[ja],
                    b[ib],
                    b[jb],
                )
            )

    return float(min(distances))


def classify_triangle_pair(
    receiver_triangle_m: np.ndarray,
    source_triangle_m: np.ndarray,
    *,
    receiver_vertex_ids: tuple[int, int, int] | None = None,
    source_vertex_ids: tuple[int, int, int] | None = None,
    same_triangle: bool = False,
    near_distance_factor: float = 2.0,
) -> TrianglePairClassification:
    """Classify a triangle pair using connectivity and distance."""

    receiver = _validate_triangle(
        receiver_triangle_m,
        "receiver_triangle_m",
    )

    source = _validate_triangle(
        source_triangle_m,
        "source_triangle_m",
    )

    if (
        not np.isfinite(near_distance_factor)
        or near_distance_factor < 0.0
    ):
        raise ValueError(
            "near_distance_factor must be finite and nonnegative."
        )

    if (
        (receiver_vertex_ids is None)
        != (source_vertex_ids is None)
    ):
        raise ValueError(
            "Supply both vertex-ID tuples or neither."
        )

    if receiver_vertex_ids is not None:
        if (
            len(receiver_vertex_ids) != 3
            or len(source_vertex_ids) != 3
        ):
            raise ValueError(
                "Each vertex-ID tuple must contain 3 IDs."
            )

        shared = len(
            set(receiver_vertex_ids)
            & set(source_vertex_ids)
        )

    else:
        shared = 0

    receiver_diameter = _diameter(receiver)
    source_diameter = _diameter(source)

    distance = triangle_distance(
        receiver,
        source,
    )

    if same_triangle:
        kind: InteractionType = "self"

    elif shared >= 2:
        kind = "edge_adjacent"

    elif shared == 1:
        kind = "vertex_adjacent"

    else:
        scale = max(
            receiver_diameter,
            source_diameter,
        )

        if distance <= near_distance_factor * scale:
            kind = "near"
        else:
            kind = "regular"

    return TrianglePairClassification(
        interaction_type=kind,
        minimum_distance_m=distance,
        receiver_diameter_m=receiver_diameter,
        source_diameter_m=source_diameter,
        shared_vertex_count=shared,
    )
