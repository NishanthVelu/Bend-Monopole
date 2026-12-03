from __future__ import annotations

import numpy as np

from physics.strip_em_kernel import (
    image_point,
    scalar_green_function,
    vector_potential_green_tensor,
    wavenumber,
)
from physics.strip_singular_quadrature import (
    _validate_triangle,
    _gauss_legendre_unit_interval,
)
from physics.strip_rwg_evaluation import (
    evaluate_rwg_on_triangle,
    evaluate_rwg_divergence,
)


def _duffy_triangle_rule(
    triangle_vertices_m: np.ndarray, order: int
) -> tuple[np.ndarray, np.ndarray]:
    """Generate interior quadrature points and area weights on a triangle."""
    tri = _validate_triangle(triangle_vertices_m)
    nodes, weights = _gauss_legendre_unit_interval(order)

    a, b, c = tri
    cross_norm = float(np.linalg.norm(np.cross(b - a, c - a)))
    if cross_norm <= 0.0:
        raise ValueError("Triangle has zero area.")

    points = []
    area_weights = []

    for i, u in enumerate(nodes):
        for j, v in enumerate(nodes):
            point = a + u * ((1.0 - v) * (b - a) + v * (c - a))
            weight = weights[i] * weights[j] * u * cross_norm
            points.append(point)
            area_weights.append(weight)

    return np.asarray(points), np.asarray(area_weights)


def _duffy_inner_weighted(
    observation_point_m: np.ndarray,
    triangle_vertices_m: np.ndarray,
    frequency_hz: float,
    source_basis: object | None,
    triangle_index: int,
    global_vertices_m: np.ndarray,
    order: int,
) -> complex | np.ndarray:
    """Integrate G(r,r') or G(r,r') f_n(r') over a triangle.

    The observation point must lie strictly inside the triangle.
    """
    tri = _validate_triangle(triangle_vertices_m)
    point = np.asarray(observation_point_m, dtype=float)
    vertices = np.asarray(global_vertices_m, dtype=float)

    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError("Observation point must be a finite 3D point.")
    if order < 2:
        raise ValueError("order must be >= 2.")

    nodes, weights = _gauss_legendre_unit_interval(order)
    k = wavenumber(frequency_hz)

    total = (
        0.0 + 0.0j
        if source_basis is None
        else np.zeros(3, dtype=np.complex128)
    )

    for i in range(3):
        edge1 = tri[i] - point
        edge2 = tri[(i + 1) % 3] - point
        jacobian = float(np.linalg.norm(np.cross(edge1, edge2)))

        if jacobian <= 1e-30:
            continue

        for iu, radial in enumerate(nodes):
            for iv, angular in enumerate(nodes):
                direction = (1.0 - angular) * edge1 + angular * edge2
                rho = float(np.linalg.norm(direction))
                if rho <= 1e-30:
                    continue

                source_point = point + radial * direction

                # The radial Jacobian cancels the 1/R singularity.
                kernel = np.exp(-1j * k * radial * rho) / (
                    4.0 * np.pi * rho
                )

                if source_basis is None:
                    integrand = kernel
                else:
                    source_value = evaluate_rwg_on_triangle(
                        source_basis,
                        triangle_index,
                        source_point[None, :],
                        vertices,
                    )[0]
                    integrand = kernel * source_value

                total += (
                    weights[iu]
                    * weights[iv]
                    * jacobian
                    * integrand
                )

    return complex(total) if np.ndim(total) == 0 else total


def integrate_rwg_self_triangle_pair(
    basis_m,
    basis_n,
    triangle_index: int,
    triangle_vertices_m: np.ndarray,
    global_vertices_m: np.ndarray,
    frequency_hz: float,
    *,
    order: int = 8,
) -> tuple[complex, complex]:
    """Return vector-potential and scalar-potential integrals for one triangle.

    Both basis functions must support triangle_index.

    Returns:
        vector_integral:
            Integral_T integral_T f_m(r) dot G_A(r,r') dot f_n(r') dS' dS
        scalar_integral:
            Integral_T integral_T div(f_m) G_phi(r,r') div(f_n) dS' dS

    The direct term uses Duffy integration. The PEC image term is integrated
    separately. Compare multiple orders before relying on these results.
    """
    triangle = _validate_triangle(triangle_vertices_m)
    vertices = np.asarray(global_vertices_m, dtype=float)

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("global_vertices_m must have shape (N, 3).")
    if not np.all(np.isfinite(vertices)):
        raise ValueError("global_vertices_m contains non-finite values.")
    if not isinstance(order, (int, np.integer)) or order < 2:
        raise ValueError("order must be an integer >= 2.")
    if not np.isfinite(frequency_hz) or frequency_hz <= 0:
        raise ValueError("frequency_hz must be finite and positive.")

    for basis in (basis_m, basis_n):
        if triangle_index not in (
            basis.plus_triangle,
            basis.minus_triangle,
        ):
            raise ValueError("Both RWG functions must support this triangle.")

    if np.max(triangle[:, 2]) <= 0.0 or np.min(triangle[:, 2]) <= 0.0:
        raise ValueError("PEC image integration requires triangle points above z=0.")

    k = wavenumber(float(frequency_hz))
    div_m = evaluate_rwg_divergence(basis_m, triangle_index)
    div_n = evaluate_rwg_divergence(basis_n, triangle_index)

    obs_points, obs_weights = _duffy_triangle_rule(triangle, order)

    direct_vector = 0.0 + 0.0j
    direct_scalar = 0.0 + 0.0j

    # Direct contribution: integrate the singular source kernel with Duffy.
    for point, weight in zip(obs_points, obs_weights):
        fm = evaluate_rwg_on_triangle(
            basis_m, triangle_index, point[None, :], vertices
        )[0]

        inner_scalar = _duffy_inner_weighted(
            point, triangle, frequency_hz, None,
            triangle_index, vertices, order,
        )
        inner_vector = _duffy_inner_weighted(
            point, triangle, frequency_hz, basis_n,
            triangle_index, vertices, order,
        )

        direct_scalar += weight * div_m * div_n * inner_scalar
        direct_vector += weight * np.dot(fm, inner_vector)

    # Image contribution: source points are reflected across z=0.
    # The image kernel is nonsingular for a triangle strictly above ground.
    image_vector = 0.0 + 0.0j
    image_scalar = 0.0 + 0.0j

    for point, weight_m in zip(obs_points, obs_weights):
        fm = evaluate_rwg_on_triangle(
            basis_m, triangle_index, point[None, :], vertices
        )[0]

        for source, weight_n in zip(obs_points, obs_weights):
            fn = evaluate_rwg_on_triangle(
                basis_n, triangle_index, source[None, :], vertices
            )[0]
            weight = weight_m * weight_n
            reflected = image_point(source)

            image_g = scalar_green_function(point, reflected, frequency_hz)
            image_tensor = image_g * np.diag([-1.0, -1.0, 1.0])

            image_vector += weight * np.dot(fm, image_tensor @ fn)
            image_scalar -= weight * div_m * div_n * image_g

    vector_integral = direct_vector + image_vector
    scalar_integral = direct_scalar + image_scalar

    if not (
        np.isfinite(vector_integral.real)
        and np.isfinite(vector_integral.imag)
        and np.isfinite(scalar_integral.real)
        and np.isfinite(scalar_integral.imag)
    ):
        raise FloatingPointError("RWG self-triangle integral is non-finite.")

    return complex(vector_integral), complex(scalar_integral)


def test_rwg_self_triangle_integral_is_finite_and_stable():
    flat_mesh = build_strip_surface_mesh(
        vertical_length_mm=60.0,
        horizontal_length_mm=25.0,
        width_mm=2.0,
        max_cell_size_mm=2.5,
    )
    mesh = place_strip_above_ground(flat_mesh, feed_gap_mm=1.0)
    basis = build_rwg_basis(mesh)

    vertices = mesh.vertices_m
    triangles = mesh.triangles

    # Find an interior RWG edge whose two supporting triangles
    # can be used for a self-triangle integration test.
    selected = None
    for bf in basis.functions:
        selected = (bf, bf, bf.plus_triangle)
        break

    assert selected is not None
    basis_m, basis_n, triangle_index = selected
    triangle_vertices = vertices[triangles[triangle_index]]

    results = []
    for order in (4, 6, 8):
        vector_value, scalar_value = integrate_rwg_self_triangle_pair(
            basis_m,
            basis_n,
            triangle_index,
            triangle_vertices,
            vertices,
            1.0e9,
            order=order,
        )

        assert np.isfinite(vector_value.real)
        assert np.isfinite(vector_value.imag)
        assert np.isfinite(scalar_value.real)
        assert np.isfinite(scalar_value.imag)

        results.append((vector_value, scalar_value))

    print("\nRWG self-triangle integral by quadrature order:")
    for order, (vector_value, scalar_value) in zip((4, 6, 8), results):
        print(
            f"order={order}: "
            f"vector={vector_value!r}, scalar={scalar_value!r}"
        )

    # Confirm that increasing the quadrature order changes the result
    # by a finite amount. This is a diagnostic, not yet a convergence
    # acceptance criterion.
    for previous, current in zip(results[:-1], results[1:]):
        assert np.isfinite(abs(current[0] - previous[0]))
        assert np.isfinite(abs(current[1] - previous[1]))

