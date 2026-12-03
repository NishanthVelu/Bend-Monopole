
from __future__ import annotations

"""Duffy-type integration for RWG triangle pairs sharing one vertex.

This routine is experimental. Validate convergence, reciprocity and
independent reference values before using it in production assembly.
"""

from dataclasses import dataclass

import numpy as np

from physics.strip_em_kernel import (
    image_point,
    scalar_green_function,
    wavenumber,
)
from physics.strip_rwg_evaluation import (
    evaluate_rwg_on_triangle,
    evaluate_rwg_divergence,
)


@dataclass(frozen=True)
class SharedVertexIntegralResult:
    direct_vector: complex
    direct_scalar: complex
    image_vector: complex
    image_scalar: complex

    @property
    def vector_total(self):
        return self.direct_vector + self.image_vector

    @property
    def scalar_total(self):
        return self.direct_scalar + self.image_scalar


def _gauss_unit(order):
    if not isinstance(order, (int, np.integer)) or order < 2:
        raise ValueError("order must be an integer >= 2")

    x, w = np.polynomial.legendre.leggauss(int(order))
    return 0.5 * (x + 1.0), 0.5 * w


def _validate_triangle(triangle, name):
    tri = np.asarray(triangle, dtype=float)

    if tri.shape != (3, 3) or not np.all(np.isfinite(tri)):
        raise ValueError(
            f"{name} must have shape (3, 3) and finite values"
        )

    twice_area = np.linalg.norm(
        np.cross(tri[1] - tri[0], tri[2] - tri[0])
    )

    if twice_area <= 1e-30:
        raise ValueError(f"{name} is degenerate")

    return tri


def _shared_vertex(receiver, source, tolerance):
    matches = []

    for i, p in enumerate(receiver):
        for j, q in enumerate(source):
            if np.linalg.norm(p - q) <= tolerance:
                matches.append((i, j, 0.5 * (p + q)))

    if len(matches) != 1:
        raise ValueError(
            "Triangles must share exactly one vertex; "
            f"found {len(matches)} matching coordinates"
        )

    i, j, common = matches[0]

    receiver_other = np.delete(receiver, i, axis=0)
    source_other = np.delete(source, j, axis=0)

    return common, receiver_other, source_other


def _point_and_jacobian(
    common,
    edge_a,
    edge_b,
    radial,
    angular,
):
    direction = (
        (1.0 - angular) * (edge_a - common)
        + angular * (edge_b - common)
    )

    point = common + radial * direction

    jacobian = radial * np.linalg.norm(
        np.cross(edge_a - common, edge_b - common)
    )

    return point, float(jacobian)


def integrate_shared_vertex_rwg_pair(
    basis_m,
    basis_n,
    receiver_triangle_index,
    source_triangle_index,
    receiver_triangle_vertices_m,
    source_triangle_vertices_m,
    global_vertices_m,
    frequency_hz,
    *,
    order=6,
    vertex_tolerance_m=1e-10,
):
    """Return direct and PEC-image RWG integrals for vertex adjacency."""

    tm = _validate_triangle(
        receiver_triangle_vertices_m,
        "receiver triangle",
    )

    tn = _validate_triangle(
        source_triangle_vertices_m,
        "source triangle",
    )

    vertices = np.asarray(global_vertices_m, dtype=float)

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(
            "global_vertices_m must have shape (N, 3)"
        )

    if not np.all(np.isfinite(vertices)):
        raise ValueError("global_vertices_m contains non-finite values")

    if not np.isfinite(frequency_hz) or frequency_hz <= 0:
        raise ValueError("frequency_hz must be finite and positive")

    if not np.isfinite(vertex_tolerance_m) or vertex_tolerance_m <= 0:
        raise ValueError("vertex_tolerance_m must be positive")

    if receiver_triangle_index not in (
        basis_m.plus_triangle,
        basis_m.minus_triangle,
    ):
        raise ValueError("basis_m does not support receiver triangle")

    if source_triangle_index not in (
        basis_n.plus_triangle,
        basis_n.minus_triangle,
    ):
        raise ValueError("basis_n does not support source triangle")

    if np.min(tm[:, 2]) <= 0 or np.min(tn[:, 2]) <= 0:
        raise ValueError(
            "PEC image integration requires triangles above z=0"
        )

    common, receiver_other, source_other = _shared_vertex(
        tm, tn, vertex_tolerance_m
    )

    m1, m2 = receiver_other
    n1, n2 = source_other

    nodes, weights = _gauss_unit(order)
    k = wavenumber(float(frequency_hz))

    div_m = evaluate_rwg_divergence(
        basis_m, receiver_triangle_index
    )

    div_n = evaluate_rwg_divergence(
        basis_n, source_triangle_index
    )

    direct_vector = 0j
    direct_scalar = 0j
    image_vector = 0j
    image_scalar = 0j

    reflection = np.diag([-1.0, -1.0, 1.0])

    # Split the radial-coordinate square into two sectors.
    for sector in (0, 1):
        for iu, u in enumerate(nodes):
            for iv, v in enumerate(nodes):

                if sector == 0:
                    a, b = u, u * v
                else:
                    a, b = u * v, u

                # Jacobian of the radial-sector transformation.
                radial_jacobian = u

                for is_, s in enumerate(nodes):
                    rm, jm = _point_and_jacobian(
                        common, m1, m2, a, s
                    )

                    fm = evaluate_rwg_on_triangle(
                        basis_m,
                        receiver_triangle_index,
                        rm[None, :],
                        vertices,
                    )[0]

                    for it, t in enumerate(nodes):
                        rn, jn = _point_and_jacobian(
                            common, n1, n2, b, t
                        )

                        fn = evaluate_rwg_on_triangle(
                            basis_n,
                            source_triangle_index,
                            rn[None, :],
                            vertices,
                        )[0]

                        weight = (
                            weights[iu]
                            * weights[iv]
                            * weights[is_]
                            * weights[it]
                            * radial_jacobian
                            * jm
                            * jn
                        )

                        distance = np.linalg.norm(rm - rn)

                        if distance <= 1e-30:
                            raise FloatingPointError(
                                "Transformed quadrature hit R=0"
                            )

                        green_direct = (
                            np.exp(-1j * k * distance)
                            / (4.0 * np.pi * distance)
                        )

                        direct_vector += (
                            weight
                            * green_direct
                            * np.dot(fm, fn)
                        )

                        direct_scalar += (
                            weight
                            * div_m
                            * div_n
                            * green_direct
                        )

                        reflected_source = image_point(rn)

                        green_image = scalar_green_function(
                            rm,
                            reflected_source,
                            frequency_hz,
                        )

                        image_vector += (
                            weight
                            * green_image
                            * np.dot(fm, reflection @ fn)
                        )

                        image_scalar -= (
                            weight
                            * div_m
                            * div_n
                            * green_image
                        )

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
        raise FloatingPointError(
            "Non-finite shared-vertex integral"
        )

    return SharedVertexIntegralResult(
        complex(direct_vector),
        complex(direct_scalar),
        complex(image_vector),
        complex(image_scalar),
    )
