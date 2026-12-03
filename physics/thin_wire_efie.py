"""
physics/thin_wire_efie.py

Continuous thin-wire EFIE / Method of Moments formulation
for the 90-degree bent monopole.

Model
-----
- 34 connected wire segments
- 35 conductor nodes
- Piecewise-linear nodal current basis
- Thin-wire approximation
- PEC ground plane using image currents
- Vector-potential contribution
- Scalar-potential contribution
- Point-matched tangential EFIE

Important
---------
This is a thin-wire centerline model.

The physical 2 mm strip width is NOT represented as a full
surface-current distribution. Instead, the strip is represented
by an equivalent thin-wire radius.

For the current geometry:

    strip width = 2 mm
    equivalent radius = 1 mm

The implementation is intended as a physically motivated
baseline for the subsequent current solver and CNO dataset.

It should not be described as a full finite-width planar EFIE.
"""


from dataclasses import dataclass

import numpy as np

from geometry.bend_monopole import (
    BendMonopoleGeometry,
    create_bend_monopole,
)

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
)


# =============================================================================
# CONSTANTS
# =============================================================================

PI = np.pi


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class ThinWireEFIEConfig:
    """
    Configuration for the thin-wire EFIE.
    """

    frequency_hz: float = 1.0e9

    wire_radius_mm: float = 1.0

    use_pec_ground: bool = True

    voltage_v: complex = 1.0 + 0.0j

    # Self-term regularization.
    #
    # The exact singular integral requires analytical/numerical
    # treatment. This parameter provides a controlled finite-radius
    # approximation.
    self_radius_factor: float = 0.5

    # Small numerical floor used to avoid division by zero.
    numerical_epsilon: float = 1.0e-15


# =============================================================================
# RESULT CONTAINER
# =============================================================================

@dataclass
class ThinWireEFIE:
    """
    Complete assembled thin-wire EFIE system.
    """

    Z: np.ndarray

    V: np.ndarray

    frequency_hz: float

    wavelength_m: float

    wavenumber_rad_m: float

    number_of_nodes: int

    number_of_segments: int

    feed_node: int

    open_end_node: int


# =============================================================================
# BASIC ELECTROMAGNETIC FUNCTIONS
# =============================================================================

def angular_frequency(
    frequency_hz: float,
) -> float:
    """
    omega = 2*pi*f
    """

    return 2.0 * PI * frequency_hz


def wavelength(
    frequency_hz: float,
) -> float:
    """
    Free-space wavelength.
    """

    return SPEED_OF_LIGHT / frequency_hz


def wavenumber(
    frequency_hz: float,
) -> float:
    """
    Free-space wavenumber.

        k = omega/c
    """

    return (
        2.0
        * PI
        * frequency_hz
        / SPEED_OF_LIGHT
    )


def mm_to_m(
    value_mm: float,
) -> float:
    """
    millimetres -> metres.
    """

    return value_mm * 1.0e-3


# =============================================================================
# GEOMETRIC HELPERS
# =============================================================================

def node_position_m(
    topology: ConductorTopology,
    node_index: int,
) -> np.ndarray:
    """
    Return node position in metres.
    """

    node = topology.nodes[node_index]

    return np.array(
        [
            mm_to_m(node.x_mm),
            mm_to_m(node.y_mm),
        ],
        dtype=float,
    )


def segment_midpoint_m(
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


def segment_length_m(
    segment: MoMSegment,
) -> float:
    """
    Segment length in metres.
    """

    return mm_to_m(
        segment.length_mm
    )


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


# =============================================================================
# PEC IMAGE
# =============================================================================

def image_point(
    point: np.ndarray,
) -> np.ndarray:
    """
    Image of a point with respect to the PEC ground plane y=0.
    """

    return np.array(
        [
            point[0],
            -point[1],
        ],
        dtype=float,
    )


def image_tangent(
    tangent: np.ndarray,
) -> np.ndarray:
    """
    PEC image transformation for the current-vector direction.

    For a PEC plane at y=0:

        x component -> changes sign
        y component -> remains unchanged
    """

    return np.array(
        [
            -tangent[0],
            tangent[1],
        ],
        dtype=float,
    )


# =============================================================================
# GREEN FUNCTION
# =============================================================================

def green_function(
    distance_m: float,
    k: float,
) -> complex:
    """
    Scalar Helmholtz Green function:

        G(R) = exp(-j*k*R)/(4*pi*R)

    Singular R=0 is not permitted.
    """

    if distance_m <= 0.0:
        raise ValueError(
            "Green-function distance must be positive."
        )

    return (
        np.exp(
            -1j * k * distance_m
        )
        /
        (
            4.0
            * PI
            * distance_m
        )
    )


# =============================================================================
# SELF DISTANCE
# =============================================================================

def regularized_self_distance(
    segment: MoMSegment,
    config: ThinWireEFIEConfig,
) -> float:
    """
    Finite-distance approximation for the singular self interaction.

    We combine:

        wire radius

    with

        half segment length

    to avoid the mathematical singularity.
    """

    delta_l = segment_length_m(
        segment
    )

    radius = mm_to_m(
        config.wire_radius_mm
    )

    axial_distance = (
        config.self_radius_factor
        * delta_l
    )

    return np.sqrt(
        radius**2
        +
        axial_distance**2
    )


# =============================================================================
# DIRECT / IMAGE DISTANCES
# =============================================================================

def interaction_distance(
    observation_point: np.ndarray,
    source_point: np.ndarray,
) -> float:
    """
    Euclidean interaction distance.
    """

    return float(
        np.linalg.norm(
            observation_point
            - source_point
        )
    )


# =============================================================================
# VECTOR-POTENTIAL KERNEL
# =============================================================================

def vector_potential_kernel(
    observation_segment: MoMSegment,
    source_segment: MoMSegment,
    config: ThinWireEFIEConfig,
) -> complex:
    """
    Vector-potential EFIE interaction.

    A(r) = mu0 integral I(r') G(R) dl'

    The tangential electric field contribution is proportional to:

        -j omega A_t

    For the piecewise-linear basis we evaluate the interaction
    at segment midpoints.
    """

    k = wavenumber(
        config.frequency_hz
    )

    omega = angular_frequency(
        config.frequency_hz
    )

    r_obs = segment_midpoint_m(
        observation_segment
    )

    r_src = segment_midpoint_m(
        source_segment
    )

    t_obs = segment_tangent(
        observation_segment
    )

    t_src = segment_tangent(
        source_segment
    )

    dl_obs = segment_length_m(
        observation_segment
    )

    dl_src = segment_length_m(
        source_segment
    )

    # -------------------------------------------------------------------------
    # Direct field
    # -------------------------------------------------------------------------

    if (
        observation_segment.index
        ==
        source_segment.index
    ):

        R = regularized_self_distance(
            source_segment,
            config,
        )

    else:

        R = interaction_distance(
            r_obs,
            r_src,
        )

    G = green_function(
        R,
        k,
    )

    orientation = np.dot(
        t_obs,
        t_src,
    )

    direct = (
        -1j
        * omega
        * MU_0
        * orientation
        * G
        * dl_src
    )

    # -------------------------------------------------------------------------
    # PEC image field
    # -------------------------------------------------------------------------

    image = 0.0 + 0.0j

    if config.use_pec_ground:

        r_image = image_point(
            r_src
        )

        t_image = image_tangent(
            t_src
        )

        R_image = interaction_distance(
            r_obs,
            r_image,
        )

        # At the ground plane the image can approach the source.
        # Our feed node is handled separately, so protect the
        # kernel numerically.
        if R_image > config.numerical_epsilon:

            G_image = green_function(
                R_image,
                k,
            )

            image_orientation = np.dot(
                t_obs,
                t_image,
            )

            image = (
                -1j
                * omega
                * MU_0
                * image_orientation
                * G_image
                * dl_src
            )

    return (
        direct
        +
        image
    )


# =============================================================================
# SCALAR-POTENTIAL KERNEL
# =============================================================================

def scalar_potential_kernel(
    observation_segment: MoMSegment,
    source_segment: MoMSegment,
    config: ThinWireEFIEConfig,
) -> complex:
    """
    Scalar-potential contribution.

    Starting from the continuity equation:

        dI/ds = -j omega lambda

    gives:

        Phi ~ integral (dI/ds') G(R) dl'

    and therefore the tangential electric field contains
    the derivative of the Green function.

    This implementation evaluates a thin-wire approximation
    of the longitudinal derivative coupling.
    """

    k = wavenumber(
        config.frequency_hz
    )

    omega = angular_frequency(
        config.frequency_hz
    )

    r_obs = segment_midpoint_m(
        observation_segment
    )

    r_src = segment_midpoint_m(
        source_segment
    )

    t_obs = segment_tangent(
        observation_segment
    )

    t_src = segment_tangent(
        source_segment
    )

    dl_src = segment_length_m(
        source_segment
    )

    r_vec = (
        r_obs
        -
        r_src
    )

    R = np.linalg.norm(
        r_vec
    )

    # -------------------------------------------------------------------------
    # Direct derivative kernel
    # -------------------------------------------------------------------------

    if (
        observation_segment.index
        ==
        source_segment.index
    ):

        # The exact singular derivative integral requires special
        # treatment. We use a finite-radius regularization here.
        R = regularized_self_distance(
            source_segment,
            config,
        )

        derivative_factor = 1.0 / (
            R**2
        )

    else:

        if R <= config.numerical_epsilon:

            return 0.0 + 0.0j

        R_hat = (
            r_vec
            /
            R
        )

        projection_obs = np.dot(
            t_obs,
            R_hat,
        )

        projection_src = np.dot(
            t_src,
            R_hat,
        )

        derivative_factor = (
            projection_obs
            * projection_src
            * (
                1.0 / R
                +
                1j * k
            )
            /
            R
        )

    G = green_function(
        R,
        k,
    )

    # Scalar potential contribution.
    #
    # The factor below follows the frequency-domain continuity
    # relation and tangential derivative operator.
    direct = (
        -1j
        /
        (
            omega
            * EPSILON_0
        )
        *
        derivative_factor
        *
        G
        *
        dl_src
    )

    # -------------------------------------------------------------------------
    # PEC image contribution
    # -------------------------------------------------------------------------

    image = 0.0 + 0.0j

    if config.use_pec_ground:

        r_image = image_point(
            r_src
        )

        t_image = image_tangent(
            t_src
        )

        image_vec = (
            r_obs
            -
            r_image
        )

        R_image = np.linalg.norm(
            image_vec
        )

        if (
            R_image
            >
            config.numerical_epsilon
        ):

            R_image_hat = (
                image_vec
                /
                R_image
            )

            projection_obs = np.dot(
                t_obs,
                R_image_hat,
            )

            projection_src = np.dot(
                t_image,
                R_image_hat,
            )

            image_derivative_factor = (
                projection_obs
                * projection_src
                * (
                    1.0 / R_image
                    +
                    1j * k
                )
                /
                R_image
            )

            G_image = green_function(
                R_image,
                k,
            )

            image = (
                -1j
                /
                (
                    omega
                    * EPSILON_0
                )
                *
                image_derivative_factor
                *
                G_image
                *
                dl_src
            )

    return (
        direct
        +
        image
    )


# =============================================================================
# TOTAL EFIE KERNEL
# =============================================================================

def efie_kernel(
    observation_segment: MoMSegment,
    source_segment: MoMSegment,
    config: ThinWireEFIEConfig,
) -> complex:
    """
    Complete segment-level EFIE kernel.
    """

    vector_term = vector_potential_kernel(
        observation_segment,
        source_segment,
        config,
    )

    scalar_term = scalar_potential_kernel(
        observation_segment,
        source_segment,
        config,
    )

    return (
        vector_term
        +
        scalar_term
    )


# =============================================================================
# ROOFTOP / NODAL BASIS
# =============================================================================

def basis_weight(
    local_side: int,
) -> float:
    """
    Value of the linear basis at the segment midpoint.

    For a linear basis:

        left endpoint  -> 0.5
        right endpoint -> 0.5

    at the segment midpoint.

    The same nodal coefficient therefore controls both sides
    of every internal junction.
    """

    if local_side not in (0, 1):
        raise ValueError(
            "local_side must be 0 or 1."
        )

    return 0.5


# =============================================================================
# EFIE MATRIX ASSEMBLY
# =============================================================================

def build_efie_matrix(
    mom_segments: list[MoMSegment],
    topology: ConductorTopology,
    config: ThinWireEFIEConfig,
) -> np.ndarray:
    """
    Build the continuous nodal EFIE matrix.

    Number of unknowns:

        number_of_nodes = number_of_segments + 1

    Each segment current is represented using the two nodal
    current coefficients at its endpoints.

    This means current continuity at an internal junction is
    built into the representation itself.

    Returns
    -------
    Z : ndarray
        Complex EFIE matrix.
    """

    N_nodes = topology.number_of_nodes
    N_segments = topology.number_of_segments

    Z = np.zeros(
        (
            N_nodes,
            N_nodes,
        ),
        dtype=complex,
    )

    # -------------------------------------------------------------------------
    # Build segment interaction matrix
    # -------------------------------------------------------------------------

    segment_kernel = np.zeros(
        (
            N_segments,
            N_segments,
        ),
        dtype=complex,
    )

    for m in range(
        N_segments
    ):

        for n in range(
            N_segments
        ):

            segment_kernel[m, n] = (
                efie_kernel(
                    mom_segments[m],
                    mom_segments[n],
                    config,
                )
            )

    # -------------------------------------------------------------------------
    # Map segment basis to nodal basis
    # -------------------------------------------------------------------------

    for m in range(
        N_segments
    ):

        observation = (
            topology.segment_connectivity[m]
        )

        obs_nodes = [
            observation.start_node,
            observation.end_node,
        ]

        for n in range(
            N_segments
        ):

            source = (
                topology.segment_connectivity[n]
            )

            src_nodes = [
                source.start_node,
                source.end_node,
            ]

            # Linear basis value at segment midpoint.
            #
            # Each endpoint contributes 0.5.
            #
            # The contribution is distributed using the product
            # of the observation and source basis values.

            w_obs = basis_weight(0)

            w_src = basis_weight(0)

            contribution = (
                segment_kernel[m, n]
                *
                w_obs
                *
                w_src
            )

            for obs_node in obs_nodes:

                for src_node in src_nodes:

                    Z[
                        obs_node,
                        src_node
                    ] += contribution

    return Z


# =============================================================================
# FEED VECTOR
# =============================================================================

def build_feed_vector(
    topology: ConductorTopology,
    voltage_v: complex,
) -> np.ndarray:
    """
    Build the excitation vector.

    The impressed voltage is applied at the feed node.
    """

    V = np.zeros(
        topology.number_of_nodes,
        dtype=complex,
    )

    V[
        topology.feed_node
    ] = voltage_v

    return V


# =============================================================================
# OPEN-END CONDITION
# =============================================================================

def apply_open_end_condition(
    Z: np.ndarray,
    V: np.ndarray,
    topology: ConductorTopology,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Enforce:

        I(open end) = 0

    by replacing the final equation with the boundary condition.

    This is an algebraic boundary-condition row, not an
    electromagnetic impedance value.
    """

    Z_bc = Z.copy()

    V_bc = V.copy()

    row = topology.open_end_node

    Z_bc[row, :] = 0.0 + 0.0j

    Z_bc[
        row,
        topology.open_end_node
    ] = 1.0 + 0.0j

    V_bc[row] = 0.0 + 0.0j

    return Z_bc, V_bc


# =============================================================================
# MATRIX DIAGNOSTICS
# =============================================================================

def matrix_diagnostics(
    Z: np.ndarray,
) -> dict:
    """
    Numerical diagnostics.
    """

    diagonal = np.abs(
        np.diag(Z)
    )

    matrix_norm = np.linalg.norm(
        Z
    )

    symmetry_error = (
        np.linalg.norm(
            Z
            -
            Z.T
        )
        /
        max(
            matrix_norm,
            1.0e-30,
        )
    )

    condition_number = np.linalg.cond(
        Z
    )

    return {
        "shape": Z.shape,
        "finite": bool(
            np.all(
                np.isfinite(Z)
            )
        ),
        "min_abs": float(
            np.min(
                np.abs(Z)
            )
        ),
        "max_abs": float(
            np.max(
                np.abs(Z)
            )
        ),
        "min_diagonal": float(
            np.min(diagonal)
        ),
        "max_diagonal": float(
            np.max(diagonal)
        ),
        "condition_number": float(
            condition_number
        ),
        "symmetry_error": float(
            symmetry_error
        ),
    }


# =============================================================================
# CONTINUITY CHECK
# =============================================================================

def verify_nodal_continuity_representation(
    topology: ConductorTopology,
) -> bool:
    """
    Verify that every internal node is shared by exactly two
    conductor segments.

    This confirms that the nodal current representation can
    enforce continuity naturally.
    """

    for node_index in (
        topology.internal_junctions
    ):

        node = topology.nodes[
            node_index
        ]

        if len(
            node.connected_segments
        ) != 2:

            return False

    return True


# =============================================================================
# MAIN TEST
# =============================================================================

def main() -> None:

    print("=" * 80)
    print("BEND MONOPOLE - THIN-WIRE EFIE")
    print("=" * 80)

    config = ThinWireEFIEConfig(
        frequency_hz=1.0e9,
        wire_radius_mm=1.0,
        use_pec_ground=True,
        voltage_v=1.0 + 0.0j,
    )

    print(
        f"Frequency             : "
        f"{config.frequency_hz / 1.0e9:.3f} GHz"
    )

    print(
        f"Equivalent wire radius: "
        f"{config.wire_radius_mm:.3f} mm"
    )

    print(
        f"PEC ground            : "
        f"{config.use_pec_ground}"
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
    # MoM segmentation
    # -------------------------------------------------------------------------

    mom_segments = prepare_mom_segments(
        geometry
    )

    # -------------------------------------------------------------------------
    # Conductor topology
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
        f"Internal junctions    : "
        f"{len(topology.internal_junctions)}"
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
    # Continuity
    # -------------------------------------------------------------------------

    continuity_ok = (
        verify_nodal_continuity_representation(
            topology
        )
    )

    print()
    print(
        "Continuous nodal basis : "
        f"{'PASS' if continuity_ok else 'FAIL'}"
    )

    # -------------------------------------------------------------------------
    # Matrix assembly
    # -------------------------------------------------------------------------

    print()
    print(
        "Building thin-wire EFIE matrix..."
    )

    Z = build_efie_matrix(
        mom_segments,
        topology,
        config,
    )

    # -------------------------------------------------------------------------
    # Excitation
    # -------------------------------------------------------------------------

    V = build_feed_vector(
        topology,
        config.voltage_v,
    )

    # -------------------------------------------------------------------------
    # Boundary condition
    # -------------------------------------------------------------------------

    Z_bc, V_bc = (
        apply_open_end_condition(
            Z,
            V,
            topology,
        )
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
        f"{diagnostics['min_abs']:.6e}"
    )

    print(
        f"Maximum |Z|         : "
        f"{diagnostics['max_abs']:.6e}"
    )

    print(
        f"Minimum diagonal    : "
        f"{diagnostics['min_diagonal']:.6e}"
    )

    print(
        f"Maximum diagonal    : "
        f"{diagnostics['max_diagonal']:.6e}"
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
    # Selected matrix elements
    # -------------------------------------------------------------------------

    print()
    print(
        "SELECTED MATRIX ELEMENTS"
    )
    print("-" * 80)

    selected = [
        (0, 0),
        (0, 1),
        (1, 0),
        (23, 23),
        (23, 24),
        (24, 23),
        (24, 24),
        (24, 25),
        (0, 33),
        (33, 0),
        (34, 34),
    ]

    for row, col in selected:

        value = Z_bc[
            row,
            col
        ]

        print(
            f"Z[{row:2d},{col:2d}] = "
            f"{value.real:+.6e} "
            f"{value.imag:+.6e}j"
        )

    # -------------------------------------------------------------------------
    # Validation
    # -------------------------------------------------------------------------

    print()
    print("VALIDATION")
    print("-" * 80)

    checks = []

    # Matrix dimensions
    expected_shape = (
        topology.number_of_nodes,
        topology.number_of_nodes,
    )

    if Z.shape == expected_shape:

        print(
            "35 x 35 matrix       : PASS"
        )

        checks.append(True)

    else:

        print(
            "35 x 35 matrix       : FAIL"
        )

        checks.append(False)

    # Finite
    if diagnostics["finite"]:

        print(
            "Finite matrix        : PASS"
        )

        checks.append(True)

    else:

        print(
            "Finite matrix        : FAIL"
        )

        checks.append(False)

    # Continuity
    if continuity_ok:

        print(
            "Nodal continuity     : PASS"
        )

        checks.append(True)

    else:

        print(
            "Nodal continuity     : FAIL"
        )

        checks.append(False)

    # Nonzero electromagnetic diagonal
    #
    # Ignore the artificial open-end boundary row when evaluating
    # the physical matrix diagonal.
    physical_diagonal = np.abs(
        np.diag(
            Z[
                :-1,
                :-1
            ]
        )
    )

    if np.all(
        physical_diagonal
        >
        0.0
    ):

        print(
            "Physical diagonal    : PASS"
        )

        checks.append(True)

    else:

        print(
            "Physical diagonal    : FAIL"
        )

        checks.append(False)

    # Finite condition number
    if np.isfinite(
        diagnostics[
            "condition_number"
        ]
    ):

        print(
            "Finite condition no. : PASS"
        )

        checks.append(True)

    else:

        print(
            "Finite condition no. : FAIL"
        )

        checks.append(False)

    # Bend coupling
    bend_coupling = abs(
        Z[
            23,
            24
        ]
    )

    if bend_coupling > 1.0e-14:

        print(
            "Bend coupling        : PASS"
        )

        checks.append(True)

    else:

        print(
            "Bend coupling        : FAIL"
        )

        checks.append(False)

    # -------------------------------------------------------------------------
    # Overall
    # -------------------------------------------------------------------------

    passed = sum(
        checks
    )

    total = len(
        checks
    )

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