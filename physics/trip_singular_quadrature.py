
"""Duffy-transformed integration for weakly singular Green kernels.

Implements:
1. Integral over one triangle with a fixed observation point inside it.
2. Approximate double integral over a triangle against itself.

Kernel convention:
    G(R) = exp(-1j*k*R) / (4*pi*R)

The Duffy transformation cancels the 1/R singularity with its Jacobian.
This is a foundational method, not a complete singular/near-singular
RWG EFIE integration library.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss

from physics.strip_triangle_integration import triangle_quadrature


def _validate_triangle(vertices_m: np.ndarray) -> np.ndarray:
    vertices = np.asarray(vertices_m, dtype=float)

    if vertices.shape != (3, 3):
        raise ValueError("vertices_m must have shape (3, 3).")

    if not np.all(np.isfinite(vertices)):
        raise ValueError("Triangle coordinates must be finite.")

    area = 0.5 * np.linalg.norm(
        np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0])
    )

    if not np.isfinite(area) or area <= 0.0:
        raise ValueError("Triangle must have positive finite area.")

    return vertices


def _gauss_legendre_unit_interval(order: int) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(order, (int, np.integer)) or order < 2:
        raise ValueError("Quadrature order must be an integer >= 2.")

    nodes, weights = leggauss(order)
    return 0.5 * (nodes + 1.0), 0.5 * weights


def green_kernel(distance_m: float, wavenumber_rad_m: float) -> complex:
    """Evaluate exp(-j*k*R)/(4*pi*R) for positive separation."""
    distance = float(distance_m)
    k = float(wavenumber_rad_m)

    if not np.isfinite(distance) or distance <= 0.0:
        raise ValueError("distance_m must be finite and positive.")

    if not np.isfinite(k) or k < 0.0:
        raise ValueError("wavenumber_rad_m must be finite and nonnegative.")

    return complex(np.exp(-1j * k * distance) / (4.0 * np.pi * distance))


def integrate_green_over_triangle_duffy(
    observation_point_m: np.ndarray,
    triangle_vertices_m: np.ndarray,
    wavenumber_rad_m: float,
    *,
    order: int = 12,
) -> complex:
    """Compute integral_triangle G(|r-r'|) dS' by a Duffy transform.

    The observation point must lie inside the triangle, including its
    interior but excluding its boundary. The triangle is split into three
    subtriangles whose common vertex is the observation point.

    The radial Duffy coordinate cancels the 1/R kernel singularity.
    The returned value has units of metres.
    """
    triangle = _validate_triangle(triangle_vertices_m)
    point = np.asarray(observation_point_m, dtype=float)

    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError("observation_point_m must be a finite 3D point.")

    k = float(wavenumber_rad_m)
    if not np.isfinite(k) or k < 0.0:
        raise ValueError("wavenumber_rad_m must be finite and nonnegative.")

    # Check that the point lies in the triangle plane.
    a, b, c = triangle
    normal = np.cross(b - a, c - a)
    normal_norm = float(np.linalg.norm(normal))
    plane_distance = abs(float(np.dot(point - a, normal))) / normal_norm

    scale = max(
        float(np.linalg.norm(b - a)),
        float(np.linalg.norm(c - b)),
        float(np.linalg.norm(a - c)),
    )
    tolerance = max(1e-12 * scale, 1e-14)

    if plane_distance > tolerance:
        raise ValueError("Observation point must lie in the triangle plane.")

    # Barycentric coordinates determine whether the point is strictly
    # inside the triangle. Boundary cases need a separate treatment.
    matrix = np.column_stack((b - a, c - a))
    coordinates, *_ = np.linalg.lstsq(matrix, point - a, rcond=None)
    u_bary, v_bary = coordinates
    bary = np.array([1.0 - u_bary - v_bary, u_bary, v_bary])

    if np.any(bary <= 1e-10):
        raise ValueError(
            "Observation point must be strictly inside the triangle; "
            "boundary singularities require a specialized treatment."
        )

    nodes, weights = _gauss_legendre_unit_interval(order)
    total = 0.0 + 0.0j

    # Fan triangulation: (point, vertex_i, vertex_(i+1)).
    for i in range(3):
        vertex_1 = triangle[i]
        vertex_2 = triangle[(i + 1) % 3]

        edge_1 = vertex_1 - point
        edge_2 = vertex_2 - point
        jacobian_area = float(np.linalg.norm(np.cross(edge_1, edge_2)))

        if jacobian_area <= 0.0:
            continue

        for iu, radial in enumerate(nodes):
            for iv, angular in enumerate(nodes):
                direction = (
                    (1.0 - angular) * edge_1
                    + angular * edge_2
                )
                distance = float(radial * np.linalg.norm(direction))

                # The Duffy Jacobian contains radial, cancelling 1/R.
                # Evaluate the cancelled integrand directly to avoid
                # ever evaluating the original kernel at R = 0.
                rho = float(np.linalg.norm(direction))
                if rho <= 0.0:
                    raise RuntimeError("Degenerate Duffy subtriangle.")

                cancelled_kernel = (
                    np.exp(-1j * k * radial * rho)
                    / (4.0 * np.pi * rho)
                )

                total += (
                    weights[iu]
                    * weights[iv]
                    * radial
                    * jacobian_area
                    * cancelled_kernel
                )

    if not np.isfinite(total.real) or not np.isfinite(total.imag):
        raise FloatingPointError("Duffy integration produced non-finite output.")

    return complex(total)


def integrate_self_triangle_green(
    triangle_vertices_m: np.ndarray,
    wavenumber_rad_m: float,
    *,
    outer_order: int = 7,
    inner_order: int = 12,
) -> complex:
    """Approximate integral_T integral_T G(|r-r'|) dS' dS.

    Outer integration uses the existing triangle quadrature rule.
    Each outer point is strictly inside the triangle, and the inner
    integral uses Duffy-transformed quadrature.

    This is a useful baseline for convergence studies, but the fixed
    outer rule is not guaranteed to resolve every EFIE-weighted integral.
    """
    triangle = _validate_triangle(triangle_vertices_m)

    if not isinstance(outer_order, (int, np.integer)) or outer_order < 1:
        raise ValueError("outer_order must be an integer >= 1.")

    if outer_order != 7:
        raise ValueError(
            "The current outer integrator uses the existing 7-point "
            "triangle rule; outer_order must be 7."
        )

    outer = triangle_quadrature(triangle)
    total = 0.0 + 0.0j

    for point, weight in zip(outer.points_m, outer.weights_m2):
        inner = integrate_green_over_triangle_duffy(
            point,
            triangle,
            wavenumber_rad_m,
            order=inner_order,
        )
        total += weight * inner

    return complex(total)
