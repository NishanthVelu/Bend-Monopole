"""
Thin-Wire MoM Impedance Matrix
==============================

Bend_Monopole_PDE

This module constructs a first electromagnetic baseline for
the 90-degree bend monopole.

Model
-----
    - Thin-wire centerline representation
    - Pulse/point-matching style segment interaction
    - Free-space Green's function
    - PEC ground-plane image contribution
    - Segment orientation coupling
    - Segment-length weighting
    - Regularized self interaction

Important
---------
This is a vector-potential MoM baseline.

It is NOT yet a complete thin-wire EFIE/Pocklington/Hallen
implementation because the scalar-potential/charge term is
not included in this first baseline.

The purpose of this stage is to establish and validate a
stable electromagnetic forward solver architecture.

Units
-----
Geometry:
    mm

Internal calculations:
    m

Frequency:
    Hz

Matrix:
    Ohms

Equation:
    Z I = V
"""

import numpy as np

from physics.mom_geometry import (
    MoMSegment,
    prepare_mom_segments,
)

from physics.green_function import (
    SPEED_OF_LIGHT,
    MU_0,
    wavenumber,
    free_space_green_function,
    image_distance_pec,
    pec_image_current_sign,
)

from geometry.bend_monopole import (
    create_bend_monopole,
)


# ============================================================
# CONSTANTS
# ============================================================

EPSILON = 1e-15


# ============================================================
# FREQUENCY / ANGULAR FREQUENCY
# ============================================================

def angular_frequency(
    frequency_hz: float,
):
    """
    Calculate angular frequency.

        omega = 2*pi*f
    """

    if frequency_hz <= 0:
        raise ValueError(
            "Frequency must be positive."
        )

    return (
        2.0
        * np.pi
        * frequency_hz
    )


# ============================================================
# SEGMENT CENTER
# ============================================================

def segment_center(
    segment: MoMSegment,
):
    """
    Return the segment center in metres.
    """

    return (
        segment.center_x_mm * 1e-3,
        segment.center_y_mm * 1e-3,
    )


# ============================================================
# DIRECT DISTANCE
# ============================================================

def direct_distance_m(
    observation: MoMSegment,
    source: MoMSegment,
):
    """
    Distance between segment centers in metres.
    """

    dx = (
        observation.center_x_mm
        - source.center_x_mm
    ) * 1e-3

    dy = (
        observation.center_y_mm
        - source.center_y_mm
    ) * 1e-3

    return np.sqrt(
        dx**2 + dy**2
    )


# ============================================================
# SELF DISTANCE REGULARIZATION
# ============================================================

def self_effective_distance_m(
    segment: MoMSegment,
):
    """
    Effective distance used to regularize the singular
    self interaction.

    For this first pulse/center-point baseline we use:

        R_eff = Delta_l / 2

    This is a numerical approximation and is explicitly
    separated from the Green's-function singularity.
    """

    length_m = (
        segment.length_mm * 1e-3
    )

    if length_m <= 0:
        raise ValueError(
            "Segment length must be positive."
        )

    return 0.5 * length_m


# ============================================================
# ORIENTATION COUPLING
# ============================================================

def orientation_coupling(
    observation: MoMSegment,
    source: MoMSegment,
):
    """
    Calculate the dot product of the observation and source
    unit direction vectors.

        t_m . t_n
    """

    return (
        observation.direction_x
        * source.direction_x
        +
        observation.direction_y
        * source.direction_y
    )


# ============================================================
# FREE-SPACE MUTUAL IMPEDANCE
# ============================================================

def free_space_mutual_impedance(
    observation: MoMSegment,
    source: MoMSegment,
    frequency_hz: float,
):
    """
    Calculate the vector-potential mutual impedance
    contribution between two different segments.

    Approximation:

        Z_mn =
            j * omega * mu0
            * Delta_l_m
            * Delta_l_n
            * (t_m . t_n)
            * G(R)

    where:

        G(R) = exp(-j*kR)/(4*pi*R)

    This expression represents the vector-potential
    interaction baseline used in this project.
    """

    omega = angular_frequency(
        frequency_hz
    )

    distance_m = direct_distance_m(
        observation,
        source,
    )

    if distance_m <= EPSILON:
        raise ValueError(
            "Self interaction must be handled separately."
        )

    green = free_space_green_function(
        distance_m,
        frequency_hz,
    )

    length_observation_m = (
        observation.length_mm * 1e-3
    )

    length_source_m = (
        source.length_mm * 1e-3
    )

    coupling = orientation_coupling(
        observation,
        source,
    )

    return (
        1j
        * omega
        * MU_0
        * length_observation_m
        * length_source_m
        * coupling
        * green
    )


# ============================================================
# PEC IMAGE MUTUAL IMPEDANCE
# ============================================================

def pec_image_mutual_impedance(
    observation: MoMSegment,
    source: MoMSegment,
    frequency_hz: float,
):
    """
    Calculate the PEC image contribution.

    The source segment is mirrored across:

        y = 0

    The image current receives the appropriate simplified
    orientation sign for the present x/y geometry.
    """

    omega = angular_frequency(
        frequency_hz
    )

    distance_m = image_distance_pec(
        observation.center_x_mm,
        observation.center_y_mm,
        source.center_x_mm,
        source.center_y_mm,
    )

    if distance_m <= EPSILON:
        raise ValueError(
            "Invalid PEC image distance."
        )

    green_image = free_space_green_function(
        distance_m,
        frequency_hz,
    )

    length_observation_m = (
        observation.length_mm * 1e-3
    )

    length_source_m = (
        source.length_mm * 1e-3
    )

    coupling = orientation_coupling(
        observation,
        source,
    )

    image_sign = pec_image_current_sign(
        source.direction_x,
        source.direction_y,
    )

    return (
        1j
        * omega
        * MU_0
        * length_observation_m
        * length_source_m
        * coupling
        * image_sign
        * green_image
    )


# ============================================================
# SELF IMPEDANCE
# ============================================================

def self_impedance(
    segment: MoMSegment,
    frequency_hz: float,
):
    """
    Calculate the regularized self interaction.

    The singular Green's function is replaced by the
    effective self distance:

        R_eff = Delta_l / 2

    The direct self interaction and PEC image interaction
    are then evaluated separately.
    """

    omega = angular_frequency(
        frequency_hz
    )

    effective_distance = (
        self_effective_distance_m(
            segment
        )
    )

    green_self = free_space_green_function(
        effective_distance,
        frequency_hz,
    )

    length_m = (
        segment.length_mm * 1e-3
    )

    # For a segment interacting with itself:
    # t . t = 1
    coupling = 1.0

    direct_self = (
        1j
        * omega
        * MU_0
        * length_m
        * length_m
        * coupling
        * green_self
    )

    # PEC image contribution
    image_distance = image_distance_pec(
        segment.center_x_mm,
        segment.center_y_mm,
        segment.center_x_mm,
        segment.center_y_mm,
    )

    image_green = free_space_green_function(
        image_distance,
        frequency_hz,
    )

    image_sign = pec_image_current_sign(
        segment.direction_x,
        segment.direction_y,
    )

    image_self = (
        1j
        * omega
        * MU_0
        * length_m
        * length_m
        * image_sign
        * image_green
    )

    return (
        direct_self
        + image_self
    )


# ============================================================
# SINGLE MATRIX ELEMENT
# ============================================================

def impedance_matrix_element(
    observation: MoMSegment,
    source: MoMSegment,
    frequency_hz: float,
):
    """
    Calculate one element Z[m,n].
    """

    if (
        observation.index
        == source.index
    ):
        return self_impedance(
            observation,
            frequency_hz,
        )

    direct = free_space_mutual_impedance(
        observation,
        source,
        frequency_hz,
    )

    image = pec_image_mutual_impedance(
        observation,
        source,
        frequency_hz,
    )

    return direct + image


# ============================================================
# FULL IMPEDANCE MATRIX
# ============================================================

def build_impedance_matrix(
    mom_segments,
    frequency_hz: float,
):
    """
    Build the complete MoM impedance matrix.

    Returns
    -------
    Z : ndarray
        Complex N x N impedance matrix.
    """

    if len(mom_segments) == 0:
        raise ValueError(
            "No MoM segments supplied."
        )

    number_of_segments = len(
        mom_segments
    )

    Z = np.zeros(
        (
            number_of_segments,
            number_of_segments,
        ),
        dtype=np.complex128,
    )

    for m, observation in enumerate(
        mom_segments
    ):

        for n, source in enumerate(
            mom_segments
        ):

            Z[m, n] = (
                impedance_matrix_element(
                    observation,
                    source,
                    frequency_hz,
                )
            )

    return Z


# ============================================================
# MATRIX DIAGNOSTICS
# ============================================================

def matrix_diagnostics(
    Z,
):
    """
    Calculate numerical diagnostics for the impedance matrix.
    """

    if Z.ndim != 2:
        raise ValueError(
            "Impedance matrix must be 2-dimensional."
        )

    rows, columns = Z.shape

    if rows != columns:
        raise ValueError(
            "Impedance matrix must be square."
        )

    finite = np.all(
        np.isfinite(Z)
    )

    if not finite:
        raise ValueError(
            "Impedance matrix contains "
            "NaN or Inf values."
        )

    diagonal = np.diag(Z)

    condition_number = np.linalg.cond(
        Z
    )

    return {
        "shape": Z.shape,

        "finite": bool(
            finite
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

        "min_diagonal_abs": float(
            np.min(
                np.abs(diagonal)
            )
        ),

        "max_diagonal_abs": float(
            np.max(
                np.abs(diagonal)
            )
        ),

        "condition_number": float(
            condition_number
        ),
    }


# ============================================================
# EXAMPLE / VALIDATION
# ============================================================

if __name__ == "__main__":

    frequency_hz = 1.0e9

    print("=" * 80)
    print("BEND MONOPOLE - MoM IMPEDANCE MATRIX")
    print("=" * 80)

    print(
        f"Frequency : "
        f"{frequency_hz / 1e9:.3f} GHz"
    )

    # --------------------------------------------------------
    # Create verified geometry
    # --------------------------------------------------------

    geometry = create_bend_monopole(
        vertical_length_mm=60.0,
        horizontal_length_mm=25.0,
        strip_width_mm=2.0,
        segment_length_mm=2.5,
        bend_angle_deg=90.0,
    )

    # --------------------------------------------------------
    # Prepare MoM segments
    # --------------------------------------------------------

    mom_segments = prepare_mom_segments(
        geometry
    )

    print(
        f"Segments  : "
        f"{len(mom_segments)}"
    )

    # --------------------------------------------------------
    # Build matrix
    # --------------------------------------------------------

    print(
        "\nBuilding impedance matrix..."
    )

    Z = build_impedance_matrix(
        mom_segments,
        frequency_hz,
    )

    # --------------------------------------------------------
    # Diagnostics
    # --------------------------------------------------------

    diagnostics = matrix_diagnostics(
        Z
    )

    print(
        "\nMATRIX DIAGNOSTICS"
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
        f"{diagnostics['min_abs']:.6e} ohm"
    )

    print(
        f"Maximum |Z|         : "
        f"{diagnostics['max_abs']:.6e} ohm"
    )

    print(
        f"Minimum diagonal    : "
        f"{diagnostics['min_diagonal_abs']:.6e} ohm"
    )

    print(
        f"Maximum diagonal    : "
        f"{diagnostics['max_diagonal_abs']:.6e} ohm"
    )

    print(
        f"Condition number    : "
        f"{diagnostics['condition_number']:.6e}"
    )

    # --------------------------------------------------------
    # Show selected matrix elements
    # --------------------------------------------------------

    print(
        "\nSELECTED MATRIX ELEMENTS"
    )

    print("-" * 80)

    selected_pairs = [
        (0, 0),
        (0, 1),
        (1, 0),
        (23, 24),
        (24, 25),
        (0, 33),
        (33, 0),
    ]

    for m, n in selected_pairs:

        value = Z[m, n]

        print(
            f"Z[{m:2d},{n:2d}] = "
            f"{value.real:+.6e} "
            f"{value.imag:+.6e}j ohm"
        )

    # --------------------------------------------------------
    # Matrix symmetry diagnostic
    # --------------------------------------------------------

    symmetry_error = np.linalg.norm(
        Z - Z.T
    ) / max(
        np.linalg.norm(Z),
        EPSILON,
    )

    print(
        "\nMATRIX SYMMETRY"
    )

    print("-" * 80)

    print(
        f"Relative Z-Z^T error : "
        f"{symmetry_error:.6e}"
    )

    # --------------------------------------------------------
    # Basic validation
    # --------------------------------------------------------

    print(
        "\nVALIDATION"
    )

    print("-" * 80)

    checks_passed = 0
    total_checks = 0

    # Check matrix size
    total_checks += 1

    if Z.shape == (34, 34):

        checks_passed += 1

        print(
            "34 x 34 matrix      : PASS"
        )

    else:

        print(
            "34 x 34 matrix      : FAIL"
        )

    # Check finite values
    total_checks += 1

    if diagnostics["finite"]:

        checks_passed += 1

        print(
            "Finite matrix       : PASS"
        )

    else:

        print(
            "Finite matrix       : FAIL"
        )

    # Check diagonal
    total_checks += 1

    if np.all(
        np.abs(
            np.diag(Z)
        ) > 0
    ):

        checks_passed += 1

        print(
            "Nonzero diagonal    : PASS"
        )

    else:

        print(
            "Nonzero diagonal    : FAIL"
        )

    # Check condition number
    total_checks += 1

    if np.isfinite(
        diagnostics[
            "condition_number"
        ]
    ):

        checks_passed += 1

        print(
            "Condition number    : PASS"
        )

    else:

        print(
            "Condition number    : FAIL"
        )

    print(
        f"\nChecks passed        : "
        f"{checks_passed}/{total_checks}"
    )

    if checks_passed == total_checks:

        print(
            "Overall status       : PASS"
        )

    else:

        print(
            "Overall status       : FAIL"
        )

    print("=" * 80)