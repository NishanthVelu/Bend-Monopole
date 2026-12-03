"""
physics/pocklington_efie.py

Pocklington-style thin-wire EFIE baseline for the 90-degree bent monopole.

Model
-----
- 34 connected wire segments
- 35 conductor nodes
- Continuous axial current representation
- Thin-wire radius = 1 mm for a 2 mm physical strip
- Frequency = 1 GHz
- PEC ground plane at y = 0
- PEC image contribution
- Pocklington-style electric-field integral operator
- Piecewise-linear nodal current representation

Important
---------
This is a thin-wire centerline electromagnetic baseline.

It is NOT a full finite-width planar-strip EFIE.

The physical 2-mm strip is approximated by an equivalent
1-mm-radius cylindrical conductor.

The singular self interaction is regularized numerically.
Therefore this implementation should be validated against
mesh convergence and an independent electromagnetic solver
before being used as the final reference dataset generator.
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
)


# =============================================================================
# CONSTANTS
# =============================================================================

PI = np.pi


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class PocklingtonConfig:
    frequency_hz: float = 1.0e9

    wire_radius_mm: float = 1.0

    voltage_v: complex = 1.0 + 0.0j

    use_pec_ground: bool = True

    # Self-term regularization.
    #
    # The exact Pocklington operator contains singular integrals.
    # We use a finite-radius effective distance for the diagonal.
    self_distance_factor: float = 0.5

    numerical_epsilon: float = 1.0e-14


# =============================================================================
# BASIC ELECTROMAGNETIC FUNCTIONS
# =============================================================================

def angular_frequency(
    frequency_hz: float,
) -> float:
    return 2.0 * PI * frequency_hz


def wavelength(
    frequency_hz: float,
) -> float:
    return SPEED_OF_LIGHT / frequency_hz


def wavenumber(
    frequency_hz: float,
) -> float:
    return (
        2.0
        * PI
        * frequency_hz
        / SPEED_OF_LIGHT
    )


def mm_to_m(
    value_mm: float,
) -> float:
    return value_mm * 1.0e-3


# =============================================================================
# GEOMETRY HELPERS
# =============================================================================

def segment_midpoint_m(
    segment: MoMSegment,
) -> np.ndarray:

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

    return mm_to_m(
        segment.length_mm
    )


def segment_tangent(
    segment: MoMSegment,
) -> np.ndarray:

    return np.array(
        [
            segment.direction_x,
            segment.direction_y,
        ],
        dtype=float,
    )


# =============================================================================
# PEC IMAGE GEOMETRY
# =============================================================================

def image_point(
    point: np.ndarray,
) -> np.ndarray:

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
    Reflect the vector across y=0.

    For the current-image vector:

        tx -> -tx
        ty ->  ty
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
    R: float,
    k: float,
) -> complex:

    if R <= 0.0:
        raise ValueError(
            "Green-function distance must be positive."
        )

    return (
        np.exp(-1j * k * R)
        /
        (
            4.0
            * PI
            * R
        )
    )


# =============================================================================
# REGULARIZED SELF DISTANCE
# =============================================================================

def self_distance(
    segment: MoMSegment,
    config: PocklingtonConfig,
) -> float:
    """
    Finite-radius regularization of the singular Green function.
    """

    dl = segment_length_m(
        segment
    )

    radius = mm_to_m(
        config.wire_radius_mm
    )

    axial = (
        config.self_distance_factor
        * dl
    )

    return np.sqrt(
        radius**2
        +
        axial**2
    )


# =============================================================================
# DIRECT GREEN INTERACTION
# =============================================================================

def direct_green(
    observation_segment: MoMSegment,
    source_segment: MoMSegment,
    config: PocklingtonConfig,
) -> complex:

    r_obs = segment_midpoint_m(
        observation_segment
    )

    r_src = segment_midpoint_m(
        source_segment
    )

    if (
        observation_segment.index
        ==
        source_segment.index
    ):

        R = self_distance(
            source_segment,
            config,
        )

    else:

        R = float(
            np.linalg.norm(
                r_obs - r_src
            )
        )

    return green_function(
        R,
        wavenumber(
            config.frequency_hz
        ),
    )


# =============================================================================
# IMAGE GREEN INTERACTION
# =============================================================================

def image_green(
    observation_segment: MoMSegment,
    source_segment: MoMSegment,
    config: PocklingtonConfig,
) -> complex:

    if not config.use_pec_ground:
        return 0.0 + 0.0j

    r_obs = segment_midpoint_m(
        observation_segment
    )

    r_src = segment_midpoint_m(
        source_segment
    )

    r_src_image = image_point(
        r_src
    )

    R = float(
        np.linalg.norm(
            r_obs
            -
            r_src_image
        )
    )

    if R <= config.numerical_epsilon:
        return 0.0 + 0.0j

    return green_function(
        R,
        wavenumber(
            config.frequency_hz
        ),
    )


# =============================================================================
# NUMERICAL LONGITUDINAL OPERATOR
# =============================================================================

def longitudinal_second_difference(
    values: np.ndarray,
    ds: float,
) -> np.ndarray:
    """
    Second derivative using centered finite differences.

    This helper is retained for numerical inspection and
    convergence studies.

    It is NOT used blindly across the 90-degree corner.
    """

    if len(values) < 3:
        raise ValueError(
            "At least three values are required."
        )

    result = np.zeros_like(
        values,
        dtype=complex,
    )

    result[1:-1] = (
        values[2:]
        -
        2.0 * values[1:-1]
        +
        values[:-2]
    ) / (
        ds**2
    )

    return result


# =============================================================================
# POCKLINGTON KERNEL
# =============================================================================

def pocklington_kernel(
    observation_segment: MoMSegment,
    source_segment: MoMSegment,
    config: PocklingtonConfig,
) -> complex:
    """
    Pocklington-style thin-wire kernel.

    The electric-field operator is represented schematically as

        (d²/ds² + k²) G

    together with the PEC image contribution.

    For non-self interactions, the longitudinal derivative is
    approximated analytically from the relative geometry.

    For self interaction, a finite-radius regularization is used.

    This is a numerical thin-wire baseline, not an exact treatment
    of the singular Pocklington integral.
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

    # -------------------------------------------------------------------------
    # Self interaction
    # -------------------------------------------------------------------------

    if (
        observation_segment.index
        ==
        source_segment.index
    ):

        R = self_distance(
            source_segment,
            config,
        )

        G = green_function(
            R,
            k,
        )

        # Effective longitudinal operator.
        #
        # For the regularized self term we use a finite-radius
        # approximation rather than evaluating the singular
        # derivative exactly.

        longitudinal_operator = (
            k**2
            +
            1.0
            /
            (
                R**2
            )
        )

    # -------------------------------------------------------------------------
    # Mutual interaction
    # -------------------------------------------------------------------------

    else:

        r_vec = (
            r_obs
            -
            r_src
        )

        R = float(
            np.linalg.norm(
                r_vec
            )
        )

        if R <= config.numerical_epsilon:

            return 0.0 + 0.0j

        R_hat = (
            r_vec
            /
            R
        )

        # Projection of the observation and source wire
        # directions along the separation vector.

        a = float(
            np.dot(
                t_obs,
                R_hat,
            )
        )

        b = float(
            np.dot(
                t_src,
                R_hat,
            )
        )

        G = green_function(
            R,
            k,
        )

        # Longitudinal derivative approximation.
        #
        # This term is constructed from the directional
        # derivatives of the scalar Green function.

        longitudinal_operator = (
            k**2
            +
            (
                1.0
                +
                1j * k * R
            )
            /
            (
                R**2
            )
            * a
            * b
        )

    direct = (
        1j
        * omega
        * MU_0
        * longitudinal_operator
        * G
        * dl_src
    )

    # -------------------------------------------------------------------------
    # PEC image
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

        R_image = float(
            np.linalg.norm(
                image_vec
            )
        )

        if R_image > config.numerical_epsilon:

            R_hat_image = (
                image_vec
                /
                R_image
            )

            a_image = float(
                np.dot(
                    t_obs,
                    R_hat_image,
                )
            )

            b_image = float(
                np.dot(
                    t_image,
                    R_hat_image,
                )
            )

            G_image = green_function(
                R_image,
                k,
            )

            longitudinal_image = (
                k**2
                +
                (
                    1.0
                    +
                    1j
                    * k
                    * R_image
                )
                /
                (
                    R_image**2
                )
                * a_image
                * b_image
            )

            image = (
                1j
                * omega
                * MU_0
                * longitudinal_image
                * G_image
                * dl_src
            )

    return (
        direct
        +
        image
    )


# =============================================================================
# SEGMENT INTERACTION MATRIX
# =============================================================================

def build_segment_pocklington_matrix(
    mom_segments: list[MoMSegment],
    config: PocklingtonConfig,
) -> np.ndarray:
    """
    Build the segment-level Pocklington interaction matrix.
    """

    N = len(
        mom_segments
    )

    Z = np.zeros(
        (
            N,
            N,
        ),
        dtype=complex,
    )

    for m in range(N):

        for n in range(N):

            Z[m, n] = (
                pocklington_kernel(
                    mom_segments[m],
                    mom_segments[n],
                    config,
                )
            )

    return Z


# =============================================================================
# CONTINUOUS NODAL ASSEMBLY
# =============================================================================

def build_nodal_pocklington_matrix(
    segment_matrix: np.ndarray,
    topology: ConductorTopology,
) -> np.ndarray:
    """
    Map the segment operator into the continuous nodal-current basis.

    Each segment has two endpoint basis functions.

    At the midpoint of a segment:

        f_left  = 0.5
        f_right = 0.5

    Therefore the segment current is:

        I_segment
        =
        0.5 I_left
        +
        0.5 I_right

    The same nodal coefficient is shared by adjacent segments,
    enforcing current continuity at the conductor junction.
    """

    N_segments = topology.number_of_segments
    N_nodes = topology.number_of_nodes

    Z = np.zeros(
        (
            N_nodes,
            N_nodes,
        ),
        dtype=complex,
    )

    weight = 0.5

    for m in range(
        N_segments
    ):

        obs = topology.segment_connectivity[
            m
        ]

        obs_nodes = [
            obs.start_node,
            obs.end_node,
        ]

        for n in range(
            N_segments
        ):

            src = topology.segment_connectivity[
                n
            ]

            src_nodes = [
                src.start_node,
                src.end_node,
            ]

            contribution = (
                segment_matrix[m, n]
                * weight
                * weight
            )

            for i in obs_nodes:

                for j in src_nodes:

                    Z[i, j] += (
                        contribution
                    )

    return Z


# =============================================================================
# FEED VECTOR
# =============================================================================

def build_feed_vector(
    topology: ConductorTopology,
    voltage_v: complex,
) -> np.ndarray:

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
    Enforce zero current at the open termination.

        I(open_end) = 0
    """

    Z_bc = Z.copy()
    V_bc = V.copy()

    row = topology.open_end_node

    Z_bc[
        row,
        :
    ] = 0.0 + 0.0j

    Z_bc[
        row,
        row
    ] = 1.0 + 0.0j

    V_bc[
        row
    ] = 0.0 + 0.0j

    return (
        Z_bc,
        V_bc,
    )


# =============================================================================
# DIAGNOSTICS
# =============================================================================

def matrix_diagnostics(
    Z: np.ndarray,
) -> dict:

    diagonal = np.abs(
        np.diag(Z)
    )

    norm = np.linalg.norm(
        Z
    )

    symmetry_error = (
        np.linalg.norm(
            Z - Z.T
        )
        /
        max(
            norm,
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
# BEND CHECK
# =============================================================================

def check_bend_coupling(
    Z: np.ndarray,
    threshold: float = 1.0e-14,
) -> bool:

    value = Z[
        23,
        24
    ]

    return bool(
        abs(value)
        >
        threshold
    )


# =============================================================================
# MAIN TEST
# =============================================================================

def main() -> None:

    print("=" * 80)
    print("BEND MONOPOLE - POCKLINGTON THIN-WIRE EFIE")
    print("=" * 80)

    config = PocklingtonConfig(
        frequency_hz=1.0e9,
        wire_radius_mm=1.0,
        voltage_v=1.0 + 0.0j,
        use_pec_ground=True,
    )

    print(
        f"Frequency             : "
        f"{config.frequency_hz / 1.0e9:.3f} GHz"
    )

    print(
        f"Wavelength            : "
        f"{wavelength(config.frequency_hz) * 1.0e3:.6f} mm"
    )

    print(
        f"Equivalent radius     : "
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

    print()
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
    # Segment matrix
    # -------------------------------------------------------------------------

    print()
    print(
        "Building segment Pocklington matrix..."
    )

    Z_segment = (
        build_segment_pocklington_matrix(
            mom_segments,
            config,
        )
    )

    # -------------------------------------------------------------------------
    # Nodal matrix
    # -------------------------------------------------------------------------

    print(
        "Building continuous nodal matrix..."
    )

    Z = (
        build_nodal_pocklington_matrix(
            Z_segment,
            topology,
        )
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
    print(
        "MATRIX DIAGNOSTICS"
    )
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
    # Selected values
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
    print(
        "VALIDATION"
    )
    print("-" * 80)

    checks = []

    # Matrix size
    if Z.shape == (
        topology.number_of_nodes,
        topology.number_of_nodes,
    ):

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

    # Physical diagonal
    physical_diagonal = np.abs(
        np.diag(
            Z[
                :-1,
                :-1
            ]
        )
    )

    if np.all(
        physical_diagonal > 0.0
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

    # Bend
    if check_bend_coupling(
        Z
    ):

        print(
            "Bend coupling        : PASS"
        )

        checks.append(True)

    else:

        print(
            "Bend coupling        : FAIL"
        )

        checks.append(False)

    # Condition number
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

    # -------------------------------------------------------------------------
    # Final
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