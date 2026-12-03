
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from physics.strip_em_kernel import (
    MU0,
    EPS0,
    pec_green_functions,
    vector_potential_green_tensor,
)

from physics.strip_triangle_integration import triangle_quadrature

from physics.strip_rwg_singular_integrals import (
    integrate_rwg_self_triangle_pair,
)

from physics.strip_edge_singular_transform import (
    integrate_shared_edge_rwg_pair,
)

from physics.strip_vertex_singular_transform import (
    integrate_shared_vertex_rwg_pair,
)


class UnsupportedInteractionError(RuntimeError):
    """Raised when an interaction needs an unavailable integration method."""


@dataclass(frozen=True)
class EFIEAssemblyResult:
    """Result and diagnostics from EFIE matrix assembly."""

    matrix_ohm: np.ndarray
    frequency_hz: float
    number_of_unknowns: int
    regular_triangle_pair_integrals: int
    diagnostics: dict[str, Any]


def _mesh_arrays(mesh: Any) -> tuple[np.ndarray, np.ndarray]:
    """Validate and return mesh vertex coordinates and triangle indices."""

    if not hasattr(mesh, "vertices_m") or not hasattr(mesh, "triangles"):
        raise AttributeError(
            "mesh must provide vertices_m and triangles"
        )

    vertices = np.asarray(mesh.vertices_m, dtype=float)
    triangles = np.asarray(mesh.triangles, dtype=int)

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices_m must have shape (N, 3)")

    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("triangles must have shape (T, 3)")

    if len(vertices) == 0 or len(triangles) == 0:
        raise ValueError("mesh must contain vertices and triangles")

    if not np.all(np.isfinite(vertices)):
        raise ValueError("vertices_m contains NaN or infinity")

    if np.any(triangles < 0) or np.any(triangles >= len(vertices)):
        raise ValueError("triangles contains invalid vertex indices")

    return vertices, triangles


def _triangle_diameter(vertices: np.ndarray) -> float:
    """Return the maximum edge length of a triangle."""

    return max(
        float(np.linalg.norm(vertices[i] - vertices[j]))
        for i in range(3)
        for j in range(i + 1, 3)
    )


def _pair_kind(
    receiver_ids: tuple[int, int, int],
    source_ids: tuple[int, int, int],
    receiver: np.ndarray,
    source: np.ndarray,
    near_distance_factor: float,
) -> str:
    """Classify a triangle pair by topology and geometric distance."""

    shared = len(set(receiver_ids).intersection(source_ids))

    if shared == 3:
        return "self"

    if shared == 2:
        return "edge-adjacent"

    if shared == 1:
        return "vertex-adjacent"

    receiver_center = np.mean(receiver, axis=0)
    source_center = np.mean(source, axis=0)

    center_distance = float(
        np.linalg.norm(receiver_center - source_center)
    )

    scale = max(
        _triangle_diameter(receiver),
        _triangle_diameter(source),
    )

    if center_distance <= near_distance_factor * scale:
        return "near"

    return "regular"


def _rwg_value(
    basis_function: Any,
    triangle_index: int,
    point: np.ndarray,
    vertices: np.ndarray,
) -> np.ndarray:
    """Evaluate one RWG basis function on a supporting triangle."""

    if triangle_index == basis_function.plus_triangle:
        free_vertex = basis_function.plus_free_vertex
        area = basis_function.plus_area_m2
        sign = 1.0

    elif triangle_index == basis_function.minus_triangle:
        free_vertex = basis_function.minus_free_vertex
        area = basis_function.minus_area_m2
        sign = -1.0

    else:
        return np.zeros(3, dtype=float)

    return (
        sign
        * basis_function.edge_length_m
        / (2.0 * area)
        * (point - vertices[free_vertex])
    )


def _rwg_divergence(
    basis_function: Any,
    triangle_index: int,
) -> float:
    """Return the constant surface divergence on a supporting triangle."""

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


def _triangle_pair_integrals(
    vertices: np.ndarray,
    triangles: np.ndarray,
    receiver_bf: Any,
    source_bf: Any,
    receiver_triangle_index: int,
    source_triangle_index: int,
    frequency_hz: float,
    near_distance_factor: float,
    self_interaction_order: int,
) -> tuple[complex, complex, str]:
    """
    Compute vector and scalar Green-function integrals
    for one receiver/source triangle pair.

    Implemented:
        - Self interactions
        - Shared-edge interactions
        - Shared-vertex interactions
        - Regular interactions

    Geometrically near interactions remain unsupported.
    """

    receiver_ids = tuple(
        map(int, triangles[receiver_triangle_index])
    )

    source_ids = tuple(
        map(int, triangles[source_triangle_index])
    )

    receiver = vertices[list(receiver_ids)]
    source = vertices[list(source_ids)]

    kind = _pair_kind(
        receiver_ids,
        source_ids,
        receiver,
        source,
        near_distance_factor,
    )

    # ---------------------------------------------------------
    # 1. Self interaction
    # ---------------------------------------------------------

    if kind == "self":
        vector_integral, scalar_integral = (
            integrate_rwg_self_triangle_pair(
                receiver_bf,
                source_bf,
                receiver_triangle_index,
                receiver,
                vertices,
                frequency_hz,
                order=self_interaction_order,
            )
        )

        return (
            vector_integral,
            scalar_integral,
            kind,
        )

    # ---------------------------------------------------------
    # 2. Shared-edge interaction
    # ---------------------------------------------------------

    if kind == "edge-adjacent":
        result = integrate_shared_edge_rwg_pair(
            receiver_bf,
            source_bf,
            receiver_triangle_index,
            source_triangle_index,
            receiver,
            source,
            vertices,
            frequency_hz,
            order=self_interaction_order,
        )

        return (
            result.vector_total,
            result.scalar_total,
            kind,
        )

    # ---------------------------------------------------------
    # 3. Shared-vertex interaction
    # ---------------------------------------------------------

    if kind == "vertex-adjacent":
        result = integrate_shared_vertex_rwg_pair(
            receiver_bf,
            source_bf,
            receiver_triangle_index,
            source_triangle_index,
            receiver,
            source,
            vertices,
            frequency_hz,
            order=self_interaction_order,
        )

        return (
            result.vector_total,
            result.scalar_total,
            kind,
        )

    # ---------------------------------------------------------
    # 4. Reject unsupported near interactions
    # ---------------------------------------------------------

    if kind == "near":
        raise UnsupportedInteractionError(
            f"Near triangle pair "
            f"(receiver={receiver_triangle_index}, "
            f"source={source_triangle_index}) "
            "requires dedicated near-singular integration. "
            "Assembly stopped; no complete matrix was returned."
        )

    # ---------------------------------------------------------
    # 5. Regular well-separated interaction
    # ---------------------------------------------------------

    receiver_quadrature = triangle_quadrature(receiver)
    source_quadrature = triangle_quadrature(source)

    vector_integral = 0.0 + 0.0j
    scalar_integral = 0.0 + 0.0j

    div_m = _rwg_divergence(
        receiver_bf,
        receiver_triangle_index,
    )

    div_n = _rwg_divergence(
        source_bf,
        source_triangle_index,
    )

    for i, observation_point in enumerate(
        receiver_quadrature.points_m
    ):

        fm = _rwg_value(
            receiver_bf,
            receiver_triangle_index,
            observation_point,
            vertices,
        )

        for j, source_point in enumerate(
            source_quadrature.points_m
        ):

            fn = _rwg_value(
                source_bf,
                source_triangle_index,
                source_point,
                vertices,
            )

            weight = (
                receiver_quadrature.weights_m2[i]
                * source_quadrature.weights_m2[j]
            )

            tensor = vector_potential_green_tensor(
                observation_point,
                source_point,
                frequency_hz,
            )

            vector_integral += (
                weight * np.dot(fm, tensor @ fn)
            )

            charge_kernels = pec_green_functions(
                observation_point,
                source_point,
                frequency_hz,
            )

            scalar_integral += (
                weight
                * div_m
                * div_n
                * charge_kernels.electric_charge_combined
            )

    return (
        complex(vector_integral),
        complex(scalar_integral),
        kind,
    )


def matrix_diagnostics(
    matrix: np.ndarray,
) -> dict[str, Any]:
    """Compute numerical diagnostics for a square complex matrix."""

    impedance = np.asarray(
        matrix,
        dtype=np.complex128,
    )

    if (
        impedance.ndim != 2
        or impedance.shape[0] != impedance.shape[1]
    ):
        raise ValueError(
            "impedance matrix must be square"
        )

    if impedance.size == 0:
        raise ValueError(
            "impedance matrix must not be empty"
        )

    if not np.all(np.isfinite(impedance)):
        raise ValueError(
            "impedance matrix contains NaN or infinity"
        )

    singular_values = np.linalg.svd(
        impedance,
        compute_uv=False,
    )

    return {
        "shape": tuple(impedance.shape),
        "finite": True,
        "min_abs_ohm": float(
            np.min(np.abs(impedance))
        ),
        "max_abs_ohm": float(
            np.max(np.abs(impedance))
        ),
        "frobenius_norm_ohm": float(
            np.linalg.norm(impedance, ord="fro")
        ),
        "condition_number": float(
            np.linalg.cond(impedance)
        ),
        "sigma_max": float(singular_values[0]),
        "sigma_min": float(singular_values[-1]),
    }


def assemble_strip_efie_matrix(
    mesh: Any,
    basis: Any,
    frequency_hz: float,
    *,
    near_distance_factor: float = 2.0,
    self_interaction_order: int = 10,
) -> EFIEAssemblyResult:
    """
    Assemble the EFIE impedance matrix.

    This version includes shared-vertex integration, but near-singular
    interactions remain unsupported. Do not use this version to
    generate final training labels until the full solver is validated.
    """

    frequency_hz = float(frequency_hz)

    if not np.isfinite(frequency_hz) or frequency_hz <= 0.0:
        raise ValueError(
            "frequency_hz must be finite and positive"
        )

    if (
        not np.isfinite(near_distance_factor)
        or near_distance_factor < 0.0
    ):
        raise ValueError(
            "near_distance_factor must be finite and nonnegative"
        )

    if (
        not isinstance(
            self_interaction_order,
            (int, np.integer),
        )
        or self_interaction_order < 2
    ):
        raise ValueError(
            "self_interaction_order must be an integer >= 2"
        )

    vertices, triangles = _mesh_arrays(mesh)

    functions = tuple(basis.functions)

    if not functions:
        raise ValueError(
            "RWG basis has no interior functions"
        )

    omega = 2.0 * np.pi * frequency_hz

    matrix = np.zeros(
        (len(functions), len(functions)),
        dtype=np.complex128,
    )

    regular_count = 0
    self_count = 0
    edge_adjacent_count = 0
    vertex_adjacent_count = 0

    for m, basis_m in enumerate(functions):

        for n, basis_n in enumerate(functions):

            vector_total = 0.0 + 0.0j
            scalar_total = 0.0 + 0.0j

            for triangle_m in (
                basis_m.plus_triangle,
                basis_m.minus_triangle,
            ):

                for triangle_n in (
                    basis_n.plus_triangle,
                    basis_n.minus_triangle,
                ):

                    (
                        vector_value,
                        scalar_value,
                        kind,
                    ) = _triangle_pair_integrals(
                        vertices,
                        triangles,
                        basis_m,
                        basis_n,
                        triangle_m,
                        triangle_n,
                        frequency_hz,
                        near_distance_factor,
                        self_interaction_order,
                    )

                    vector_total += vector_value
                    scalar_total += scalar_value

                    if kind == "self":
                        self_count += 1

                    elif kind == "edge-adjacent":
                        edge_adjacent_count += 1

                    elif kind == "vertex-adjacent":
                        vertex_adjacent_count += 1

                    elif kind == "regular":
                        regular_count += 1

            # EFIE impedance matrix convention:
            #
            # Z_mn = -j*w*mu0 * vector_integral
            #        + j/(w*eps0) * scalar_integral

            matrix[m, n] = (
                -1j * omega * MU0 * vector_total
                + 1j / (omega * EPS0) * scalar_total
            )

    diagnostics = matrix_diagnostics(matrix)

    diagnostics["self_triangle_pair_integrals"] = self_count

    diagnostics["edge_adjacent_triangle_pair_integrals"] = (
        edge_adjacent_count
    )

    diagnostics["vertex_adjacent_triangle_pair_integrals"] = (
        vertex_adjacent_count
    )

    diagnostics["regular_triangle_pair_integrals"] = (
        regular_count
    )

    return EFIEAssemblyResult(
        matrix_ohm=matrix,
        frequency_hz=frequency_hz,
        number_of_unknowns=len(functions),
        regular_triangle_pair_integrals=regular_count,
        diagnostics=diagnostics,
    )


if __name__ == "__main__":
    raise SystemExit(
        "EFIE assembly is not yet fully validated: "
        "near-singular triangle interactions remain unsupported."
    )
