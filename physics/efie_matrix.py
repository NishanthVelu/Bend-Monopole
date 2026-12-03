"""
physics/efie_matrix.py

Thin-wire EFIE / Method-of-Moments matrix for the bent monopole.

This module implements a first continuous-wire EFIE baseline using
piecewise-linear current basis functions on the conductor nodes.

Important:
    This is a thin-wire centerline formulation. The 2 mm physical
    strip width is not yet represented as a full surface-current
    basis.

The conductor is represented by 35 nodes and 34 connected segments.

Unknown:
    I_n = current coefficient at conductor node n

The current on segment m is linearly interpolated between its
two endpoint nodal currents.

The electric-field operator contains:

    1. Vector-potential contribution
    2. Scalar-potential contribution

This is substantially more physical than the previous simplified
vector-potential-only interaction matrix.

The ground plane is represented using PEC image contributions.

The feed is located at node 0.
The open termination is node 34.
"""

from dataclasses import dataclass

import numpy as np

from geometry.bend_monopole import create_bend_monopole
from physics.conductor_topology import (
    ConductorTopology,
    build_conductor_topology,
)
from physics.mom_geometry import (
    MoMSegment,
    prepare_mom_segments,
)
from physics.green_function import (
    MU_0,
    EPSILON_0,
    SPEED_OF_LIGHT,
    wavenumber,
)


# =============================================================================
# CONSTANTS
# =============================================================================

ETA_0 = np.sqrt(MU_0 / EPSILON_0)


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class EFIEConfiguration:
    """
    Configuration for the thin-wire EFIE.
    """

    frequency_hz: float = 1.0e9

    voltage_v: complex = 1.0 + 0.0j

    use_pec_ground: bool = True

    wire_radius_mm: float = 1.0

    self_distance_factor: float = 0.5


@dataclass
class EFIEOperator:
    """
    Stores the assembled EFIE matrix and associated information.
    """

    matrix: np.ndarray

    frequency_hz: float

    wavenumber_rad_m: float

    number_of_nodes: int

    number_of_segments: int

    feed_node: int

    open_end_node: int


# =============================================================================
# BASIC FUNCTIONS
# =============================================================================

def angular_frequency(frequency_hz: float) -> float:
    """
    Angular frequency:

        omega = 2*pi*f
    """

    return 2.0 * np.pi * frequency_hz


def mm_to_m(value_mm: float) -> float:
    """
    Convert millimetres to metres.
    """

    return value_mm * 1.0e-3


def node_position(
    topology: ConductorTopology,
    node_index: int,
) -> tuple[float, float]:
    """
    Return node coordinates in metres.
    """

    node = topology.nodes[node_index]

    return (
        mm_to_m(node.x_mm),
        mm_to_m(node.y_mm),
    )


# =============================================================================
# SEGMENT GEOMETRY
# =============================================================================

def segment_length_m(
    segment: MoMSegment,
) -> float:
    """
    Segment length in metres.
    """

    return mm_to_m(segment.length_mm)


def segment_tangent(
    segment: MoMSegment,
) -> np.ndarray:
    """
    Unit tangent vector.
    """

    return np.array(
        [
            segment.direction_x,
            segment.direction_y,
        ],
        dtype=float,
    )


def segment_midpoint(
    segment: MoMSegment,
) -> np.ndarray:
    """
    Segment midpoint in metres.
    """

    return np.array(
        [
            mm_to_m(segment.center_x_mm),
            mm_to_m(segment.center_y_mm),
        ],
        dtype=float,
    )


# =============================================================================
# DISTANCE FUNCTIONS
# =============================================================================

def distance_between_points(
    r1: np.ndarray,
    r2: np.ndarray,
) -> float:
    """
    Euclidean distance between two 2-D points.
    """

    distance = np.linalg.norm(r1 - r2)

    return float(distance)


def image_point_pec(
    point: np.ndarray,
) -> np.ndarray:
    """
    Mirror a point across the PEC ground plane y=0.
    """

    return np.array(
        [
            point[0],
            -point[1],
        ],
        dtype=float,
    )


# =============================================================================
# GREEN FUNCTION
# =============================================================================

def scalar_green(
    distance_m: float,
    k: float,
) -> complex:
    """
    Scalar free-space Green function:

        G(R) = exp(-j k R) / (4*pi*R)

    Self interactions require regularization and therefore must
    not call this function with R=0.
    """

    if distance_m <= 0.0:
        raise ValueError(
            "Green-function distance must be positive."
        )

    return np.exp(-1j * k * distance_m) / (
        4.0 * np.pi * distance_m
    )


# =============================================================================
# SELF DISTANCE REGULARIZATION
# =============================================================================

def effective_self_distance(
    segment: MoMSegment,
    wire_radius_m: float,
    self_distance_factor: float,
) -> float:
    """
    Effective distance for a self interaction.

    The finite wire radius prevents a mathematical singularity.

    This is a regularized thin-wire approximation rather than an
    exact singular-integral evaluation.
    """

    length_m = segment_length_m(segment)

    geometric_distance = (
        self_distance_factor * length_m
    )

    # Ensure the radius also contributes to the regularization.
    effective_distance = np.sqrt(
        geometric_distance**2
        + wire_radius_m**2
    )

    return effective_distance


# =============================================================================
# VECTOR POTENTIAL TERM
# =============================================================================

def vector_potential_interaction(
    observation_segment: MoMSegment,
    source_segment: MoMSegment,
    frequency_hz: float,
    wire_radius_m: float,
    self_distance_factor: float,
    use_pec_ground: bool,
) -> complex:
    """
    Approximate vector-potential interaction.

    The result corresponds to the tangential electric-field
    contribution associated with the vector potential.

    For a piecewise-linear nodal basis, this is used as the
    segment-level interaction kernel.
    """

    omega = angular_frequency(frequency_hz)

    k = 2.0 * np.pi * frequency_hz / SPEED_OF_LIGHT

    r_obs = segment_midpoint(observation_segment)
    r_src = segment_midpoint(source_segment)

    t_obs = segment_tangent(observation_segment)
    t_src = segment_tangent(source_segment)

    # -------------------------------------------------------------------------
    # Direct interaction
    # -------------------------------------------------------------------------

    if observation_segment.index == source_segment.index:

        distance = effective_self_distance(
            source_segment,
            wire_radius_m,
            self_distance_factor,
        )

    else:

        distance = distance_between_points(
            r_obs,
            r_src,
        )

    G_direct = scalar_green(
        distance,
        k,
    )

    length_obs = segment_length_m(
        observation_segment
    )

    length_src = segment_length_m(
        source_segment
    )

    orientation = float(
        np.dot(
            t_obs,
            t_src,
        )
    )

    interaction = (
        1j
        * omega
        * MU_0
        * length_obs
        * length_src
        * orientation
        * G_direct
    )

    # -------------------------------------------------------------------------
    # PEC image contribution
    # -------------------------------------------------------------------------

    if use_pec_ground:

        r_src_image = image_point_pec(
            r_src
        )

        image_distance = distance_between_points(
            r_obs,
            r_src_image,
        )

        # Image transformation of the current vector.
        #
        # x component changes sign.
        # y component remains unchanged.

        t_src_image = np.array(
            [
                -t_src[0],
                t_src[1],
            ],
            dtype=float,
        )

        image_orientation = float(
            np.dot(
                t_obs,
                t_src_image,
            )
        )

        G_image = scalar_green(
            image_distance,
            k,
        )

        image_interaction = (
            1j
            * omega
            * MU_0
            * length_obs
            * length_src
            * image_orientation
            * G_image
        )

        interaction += image_interaction

    return interaction


# =============================================================================
# SCALAR POTENTIAL TERM
# =============================================================================

def scalar_potential_interaction(
    observation_segment: MoMSegment,
    source_segment: MoMSegment,
    frequency_hz: float,
    wire_radius_m: float,
    self_distance_factor: float,
    use_pec_ground: bool,
) -> complex:
    """
    Approximate scalar-potential contribution.

    The scalar potential accounts for charge associated with
    spatial variation of the current.

    For a nodal piecewise-linear current representation, the
    derivative of current on a segment is approximately:

        dI/ds = (I_right - I_left) / Delta_l

    This routine constructs a segment-level potential kernel.
    """

    omega = angular_frequency(frequency_hz)

    k = 2.0 * np.pi * frequency_hz / SPEED_OF_LIGHT

    r_obs = segment_midpoint(observation_segment)
    r_src = segment_midpoint(source_segment)

    if observation_segment.index == source_segment.index:

        distance = effective_self_distance(
            source_segment,
            wire_radius_m,
            self_distance_factor,
        )

    else:

        distance = distance_between_points(
            r_obs,
            r_src,
        )

    G_direct = scalar_green(
        distance,
        k,
    )

    length_obs = segment_length_m(
        observation_segment
    )

    length_src = segment_length_m(
        source_segment
    )

    # -------------------------------------------------------------------------
    # Scalar-potential coefficient
    #
    # The derivative coupling is represented through the directional
    # derivative along the source/observation segments.
    # -------------------------------------------------------------------------

    t_obs = segment_tangent(
        observation_segment
    )

    t_src = segment_tangent(
        source_segment
    )

    r_vector = r_obs - r_src

    r_norm = np.linalg.norm(r_vector)

    if r_norm < 1e-15:

        directional_factor = 0.0

    else:

        r_hat = r_vector / r_norm

        directional_factor = float(
            np.dot(
                t_obs,
                r_hat,
            )
            *
            np.dot(
                t_src,
                r_hat,
            )
        )

    direct_term = (
        directional_factor
        * G_direct
        * length_obs
        * length_src
    )

    # -------------------------------------------------------------------------
    # PEC image contribution
    # -------------------------------------------------------------------------

    image_term = 0.0 + 0.0j

    if use_pec_ground:

        r_src_image = image_point_pec(
            r_src
        )

        image_distance = distance_between_points(
            r_obs,
            r_src_image,
        )

        G_image = scalar_green(
            image_distance,
            k,
        )

        t_src_image = np.array(
            [
                -t_src[0],
                t_src[1],
            ],
            dtype=float,
        )

        r_image_vector = (
            r_obs - r_src_image
        )

        r_image_norm = np.linalg.norm(
            r_image_vector
        )

        if r_image_norm > 1e-15:

            r_image_hat = (
                r_image_vector
                / r_image_norm
            )

            image_directional_factor = float(
                np.dot(
                    t_obs,
                    r_image_hat,
                )
                *
                np.dot(
                    t_src_image,
                    r_image_hat,
                )
            )

            image_term = (
                image_directional_factor
                * G_image
                * length_obs
                * length_src
            )

    # -------------------------------------------------------------------------
    # Convert potential kernel to electric-field impedance contribution
    # -------------------------------------------------------------------------

    impedance = (
        1j
        / (
            omega
            * EPSILON_0
        )
        * (
            direct_term
            + image_term
        )
    )

    return impedance


# =============================================================================
# SEGMENT EFIE KERNEL
# =============================================================================

def efie_segment_interaction(
    observation_segment: MoMSegment,
    source_segment: MoMSegment,
    config: EFIEConfiguration,
) -> complex:
    """
    Combine vector-potential and scalar-potential contributions.
    """

    vector_term = vector_potential_interaction(
        observation_segment=observation_segment,
        source_segment=source_segment,
        frequency_hz=config.frequency_hz,
        wire_radius_m=mm_to_m(
            config.wire_radius_mm
        ),
        self_distance_factor=config.self_distance_factor,
        use_pec_ground=config.use_pec_ground,
    )

    scalar_term = scalar_potential_interaction(
        observation_segment=observation_segment,
        source_segment=source_segment,
        frequency_hz=config.frequency_hz,
        wire_radius_m=mm_to_m(
            config.wire_radius_mm
        ),
        self_distance_factor=config.self_distance_factor,
        use_pec_ground=config.use_pec_ground,
    )

    return vector_term + scalar_term


# =============================================================================
# NODE BASIS ASSEMBLY
# =============================================================================

def build_nodal_efie_matrix(
    mom_segments: list[MoMSegment],
    topology: ConductorTopology,
    config: EFIEConfiguration,
) -> np.ndarray:
    """
    Assemble a nodal EFIE matrix.

    There are N+1 nodal unknowns for N connected segments.

    The segment current is represented by linear interpolation
    between its endpoint nodal currents.

    Each segment contribution is distributed to its two endpoint
    basis functions.

    Returns
    -------
    Z_node : complex ndarray
        Shape:

            (number_of_nodes, number_of_nodes)
    """

    number_of_nodes = topology.number_of_nodes

    Z = np.zeros(
        (
            number_of_nodes,
            number_of_nodes,
        ),
        dtype=complex,
    )

    # -------------------------------------------------------------------------
    # Segment interaction matrix
    # -------------------------------------------------------------------------

    segment_matrix = np.zeros(
        (
            len(mom_segments),
            len(mom_segments),
        ),
        dtype=complex,
    )

    for m, observation_segment in enumerate(
        mom_segments
    ):

        for n, source_segment in enumerate(
            mom_segments
        ):

            segment_matrix[m, n] = (
                efie_segment_interaction(
                    observation_segment,
                    source_segment,
                    config,
                )
            )

    # -------------------------------------------------------------------------
    # Map segment interactions to nodal basis
    # -------------------------------------------------------------------------

    for m, observation_segment in enumerate(
        mom_segments
    ):

        observation_connection = (
            topology.segment_connectivity[m]
        )

        obs_nodes = [
            observation_connection.start_node,
            observation_connection.end_node,
        ]

        for n, source_segment in enumerate(
            mom_segments
        ):

            source_connection = (
                topology.segment_connectivity[n]
            )

            src_nodes = [
                source_connection.start_node,
                source_connection.end_node,
            ]

            # Piecewise-linear basis:
            #
            # each segment current is represented using
            # its two endpoint nodal coefficients.
            #
            # For this first collocation-level implementation,
            # distribute the segment interaction equally between
            # the endpoint basis functions.

            contribution = (
                segment_matrix[m, n]
                / 4.0
            )

            for obs_node in obs_nodes:

                for src_node in src_nodes:

                    Z[
                        obs_node,
                        src_node
                    ] += contribution

    return Z


# =============================================================================
# FEED EXCITATION
# =============================================================================

def build_feed_vector(
    topology: ConductorTopology,
    voltage_v: complex,
) -> np.ndarray:
    """
    Construct the excitation vector.

    The voltage source is applied at the feed node.
    """

    V = np.zeros(
        topology.number_of_nodes,
        dtype=complex,
    )

    V[topology.feed_node] = voltage_v

    return V


# =============================================================================
# BOUNDARY CONDITIONS
# =============================================================================

def apply_open_end_boundary(
    Z: np.ndarray,
    V: np.ndarray,
    topology: ConductorTopology,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply the open-circuit boundary condition at the final
    conductor node.

    At the open end:

        I(open_end) = 0

    Therefore replace the corresponding equation with:

        I_open_end = 0
    """

    Z_modified = Z.copy()
    V_modified = V.copy()

    row = topology.open_end_node

    Z_modified[row, :] = 0.0 + 0.0j

    Z_modified[
        row,
        topology.open_end_node
    ] = 1.0 + 0.0j

    V_modified[row] = 0.0 + 0.0j

    return Z_modified, V_modified


# =============================================================================
# MATRIX DIAGNOSTICS
# =============================================================================

def matrix_diagnostics(
    Z: np.ndarray,
) -> dict:
    """
    Calculate numerical diagnostics.
    """

    finite = bool(
        np.all(
            np.isfinite(Z)
        )
    )

    condition_number = np.linalg.cond(Z)

    symmetry_error = (
        np.linalg.norm(
            Z - Z.T
        )
        /
        max(
            np.linalg.norm(Z),
            1e-30,
        )
    )

    diagonal = np.abs(
        np.diag(Z)
    )

    return {
        "shape": Z.shape,
        "finite": finite,
        "min_abs": float(np.min(np.abs(Z))),
        "max_abs": float(np.max(np.abs(Z))),
        "min_diagonal": float(np.min(diagonal)),
        "max_diagonal": float(np.max(diagonal)),
        "condition_number": float(condition_number),
        "symmetry_error": float(symmetry_error),
    }


# =============================================================================
# MAIN TEST
# =============================================================================

def main() -> None:

    print("=" * 80)
    print("BEND MONOPOLE - CONTINUOUS-WIRE EFIE MATRIX")
    print("=" * 80)

    config = EFIEConfiguration(
        frequency_hz=1.0e9,
        voltage_v=1.0 + 0.0j,
        use_pec_ground=True,
        wire_radius_mm=1.0,
        self_distance_factor=0.5,
    )

    print(
        f"Frequency             : "
        f"{config.frequency_hz / 1e9:.3f} GHz"
    )

    # -------------------------------------------------------------------------
    # Geometry
    # -------------------------------------------------------------------------

    geometry = create_bend_monopole(
        vertical_length_mm=60.0,
        horizontal_length_mm=25.0,
        bend_angle_deg=90.0,
        strip_width_mm=2.0,
        segment_length_mm=2.5,
    )

    # -------------------------------------------------------------------------
    # MoM segments
    # -------------------------------------------------------------------------

    mom_segments = prepare_mom_segments(
        geometry
    )

    # -------------------------------------------------------------------------
    # Topology
    # -------------------------------------------------------------------------

    topology = build_conductor_topology(
        geometry,
        mom_segments,
    )

    print(
        f"Segments              : "
        f"{topology.number_of_segments}"
    )

    print(
        f"Nodes                 : "
        f"{topology.number_of_nodes}"
    )

    print(
        f"Feed node             : "
        f"{topology.feed_node}"
    )

    print(
        f"Open-end node         : "
        f"{topology.open_end_node}"
    )

    # -------------------------------------------------------------------------
    # Assemble matrix
    # -------------------------------------------------------------------------

    print()
    print("Building continuous-wire EFIE matrix...")

    Z = build_nodal_efie_matrix(
        mom_segments,
        topology,
        config,
    )

    # -------------------------------------------------------------------------
    # Feed vector
    # -------------------------------------------------------------------------

    V = build_feed_vector(
        topology,
        config.voltage_v,
    )

    # -------------------------------------------------------------------------
    # Open-end condition
    # -------------------------------------------------------------------------

    Z_bc, V_bc = apply_open_end_boundary(
        Z,
        V,
        topology,
    )

    # -------------------------------------------------------------------------
    # Diagnostics
    # -------------------------------------------------------------------------

    diagnostics = matrix_diagnostics(
        Z_bc
    )

    print()
    print("MATRIX DIAGNOSTICS")
    print("-" * 80)

    print(
        f"Shape               : "
        f"{diagnostics['shape']}"
    )

    print(
        f"Finite              : "
        f"{diagnostics['finite']}"
    )

    print(
        f"Minimum |Z|         : "
        f"{diagnostics['min_abs']:.6e} ohm"
    )

    print(
        f"Maximum |Z|         : "
        f"{diagnostics['max_abs']:.6e} ohm"
    )

    print(
        f"Minimum diagonal    : "
        f"{diagnostics['min_diagonal']:.6e} ohm"
    )

    print(
        f"Maximum diagonal    : "
        f"{diagnostics['max_diagonal']:.6e} ohm"
    )

    print(
        f"Condition number    : "
        f"{diagnostics['condition_number']:.6e}"
    )

    print(
        f"Symmetry error      : "
        f"{diagnostics['symmetry_error']:.6e}"
    )

    # -------------------------------------------------------------------------
    # Selected entries
    # -------------------------------------------------------------------------

    print()
    print("SELECTED MATRIX ELEMENTS")
    print("-" * 80)

    selected = [
        (0, 0),
        (0, 1),
        (1, 0),
        (23, 24),
        (24, 25),
        (0, 33),
        (33, 0),
        (34, 34),
    ]

    for row, col in selected:

        value = Z_bc[row, col]

        print(
            f"Z[{row:2d},{col:2d}] = "
            f"{value.real:+.6e} "
            f"{value.imag:+.6e}j ohm"
        )

    # -------------------------------------------------------------------------
    # Validation
    # -------------------------------------------------------------------------

    print()
    print("VALIDATION")
    print("-" * 80)

    checks = []

    if Z.shape == (
        topology.number_of_nodes,
        topology.number_of_nodes,
    ):
        print("Nodal matrix size    : PASS")
        checks.append(True)
    else:
        print("Nodal matrix size    : FAIL")
        checks.append(False)

    if diagnostics["finite"]:
        print("Finite matrix        : PASS")
        checks.append(True)
    else:
        print("Finite matrix        : FAIL")
        checks.append(False)

    if diagnostics["min_diagonal"] > 0.0:
        print("Nonzero diagonal     : PASS")
        checks.append(True)
    else:
        print("Nonzero diagonal     : FAIL")
        checks.append(False)

    if np.isfinite(
        diagnostics["condition_number"]
    ):
        print("Finite condition no. : PASS")
        checks.append(True)
    else:
        print("Finite condition no. : FAIL")
        checks.append(False)

    # -------------------------------------------------------------------------
    # Bend coupling diagnostic
    # -------------------------------------------------------------------------

    bend_value = Z_bc[23, 24]

    if abs(bend_value) > 1e-14:

        print(
            "Bend coupling nonzero: PASS"
        )

        checks.append(True)

    else:

        print(
            "Bend coupling nonzero: FAIL"
        )

        checks.append(False)

    # -------------------------------------------------------------------------
    # Overall
    # -------------------------------------------------------------------------

    passed = sum(checks)
    total = len(checks)

    print()
    print(
        f"Checks passed        : "
        f"{passed}/{total}"
    )

    if passed == total:

        print(
            "Overall status       : PASS"
        )

    else:

        print(
            "Overall status       : REVIEW"
        )

    print("=" * 80)


if __name__ == "__main__":
    main()