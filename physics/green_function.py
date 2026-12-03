"""
Green's Function Module
=======================

Electromagnetic Green's-function utilities for the
Bend_Monopole_PDE project.

Current model
-------------
    - Free-space scalar Green's function
    - Ideal PEC ground-plane image distance
    - Ground-image sign based on current orientation

Important
---------
This module does NOT yet construct the MoM impedance matrix.

The impedance matrix will be implemented separately after
this module has been verified.

Units
-----
Input coordinates are in millimetres.

Internally:
    mm -> m

Frequency:
    Hz

Wavelength:
    metres

Green's function:
    1 / metre
"""

import numpy as np


# ============================================================
# PHYSICAL CONSTANTS
# ============================================================

SPEED_OF_LIGHT = 299_792_458.0
EPSILON_0 = 8.854_187_8128e-12
MU_0 = 4.0e-7 * np.pi


# ============================================================
# UNIT CONVERSION
# ============================================================

def mm_to_m(value_mm):
    """
    Convert millimetres to metres.
    """

    return np.asarray(value_mm, dtype=float) * 1e-3


def m_to_mm(value_m):
    """
    Convert metres to millimetres.
    """

    return np.asarray(value_m, dtype=float) * 1e3


# ============================================================
# WAVELENGTH
# ============================================================

def wavelength_from_frequency(
    frequency_hz: float,
):
    """
    Calculate free-space wavelength.

    lambda = c / f
    """

    if frequency_hz <= 0:
        raise ValueError(
            "Frequency must be positive."
        )

    return (
        SPEED_OF_LIGHT
        / frequency_hz
    )


# ============================================================
# WAVE NUMBER
# ============================================================

def wavenumber(
    frequency_hz: float,
):
    """
    Calculate free-space wave number.

    k = 2*pi / lambda
    """

    wavelength_m = (
        wavelength_from_frequency(
            frequency_hz
        )
    )

    return (
        2.0
        * np.pi
        / wavelength_m
    )


# ============================================================
# DISTANCE
# ============================================================

def distance_2d(
    x1_mm,
    y1_mm,
    x2_mm,
    y2_mm,
):
    """
    Calculate Euclidean distance between two
    points in the x-y plane.

    Inputs:
        coordinates in mm

    Output:
        distance in metres
    """

    dx_m = (
        float(x2_mm)
        - float(x1_mm)
    ) * 1e-3

    dy_m = (
        float(y2_mm)
        - float(y1_mm)
    ) * 1e-3

    return np.sqrt(
        dx_m**2 + dy_m**2
    )


# ============================================================
# FREE-SPACE GREEN'S FUNCTION
# ============================================================

def free_space_green_function(
    distance_m,
    frequency_hz: float,
):
    """
    Calculate the scalar free-space Green's function.

        G(R) = exp(-j*k*R) / (4*pi*R)

    Parameters
    ----------
    distance_m : float
        Separation distance in metres.

    frequency_hz : float
        Operating frequency in Hz.

    Returns
    -------
    complex
        Scalar Green's-function value.

    Notes
    -----
    R = 0 is singular.

    Therefore this function intentionally raises an
    exception for zero or negative distance. The MoM
    self-term requires a separate treatment and will
    NOT be hidden inside this function.
    """

    distance_m = float(distance_m)

    if distance_m <= 0:
        raise ValueError(
            "Green's function is singular at R = 0. "
            "Self-term treatment must be handled separately "
            "by the MoM impedance formulation."
        )

    k = wavenumber(
        frequency_hz
    )

    return np.exp(
        -1j * k * distance_m
    ) / (
        4.0
        * np.pi
        * distance_m
    )


# ============================================================
# GREEN'S FUNCTION FROM MM COORDINATES
# ============================================================

def green_function_between_points(
    x1_mm,
    y1_mm,
    x2_mm,
    y2_mm,
    frequency_hz: float,
):
    """
    Calculate the free-space Green's function directly
    from coordinates specified in millimetres.
    """

    distance_m = distance_2d(
        x1_mm,
        y1_mm,
        x2_mm,
        y2_mm,
    )

    return free_space_green_function(
        distance_m,
        frequency_hz,
    )


# ============================================================
# PEC IMAGE POINT
# ============================================================

def image_point_pec(
    x_mm,
    y_mm,
):
    """
    Return the mirror-image point with respect to the
    PEC ground plane y = 0.

    Original:
        (x, y)

    Image:
        (x, -y)
    """

    return (
        float(x_mm),
        -float(y_mm),
    )


# ============================================================
# IMAGE DISTANCE
# ============================================================

def image_distance_pec(
    observation_x_mm,
    observation_y_mm,
    source_x_mm,
    source_y_mm,
):
    """
    Calculate the distance between an observation point
    and the PEC image of a source point.

    Ground plane:
        y = 0
    """

    image_x_mm, image_y_mm = (
        image_point_pec(
            source_x_mm,
            source_y_mm,
        )
    )

    return distance_2d(
        observation_x_mm,
        observation_y_mm,
        image_x_mm,
        image_y_mm,
    )


# ============================================================
# IMAGE CURRENT SIGN
# ============================================================

def pec_image_current_sign(
    direction_x: float,
    direction_y: float,
):
    """
    Determine the image-current sign for an ideal PEC plane.

    For the present x-y geometry:

        x-directed current
            -> tangential to PEC
            -> image sign = -1

        y-directed current
            -> normal to PEC
            -> image sign = +1

    The function expects a normalized direction vector.

    This is used as part of the simplified image-theory
    treatment. The complete vector MoM interaction will be
    implemented in impedance_matrix.py.
    """

    norm = np.sqrt(
        direction_x**2
        + direction_y**2
    )

    if not np.isclose(
        norm,
        1.0,
        atol=1e-10,
    ):
        raise ValueError(
            "Current direction vector must be normalized."
        )

    # Pure vertical current
    if (
        np.isclose(
            direction_x,
            0.0,
            atol=1e-10,
        )
        and
        np.isclose(
            abs(direction_y),
            1.0,
            atol=1e-10,
        )
    ):
        return 1.0

    # Pure horizontal current
    if (
        np.isclose(
            abs(direction_x),
            1.0,
            atol=1e-10,
        )
        and
        np.isclose(
            direction_y,
            0.0,
            atol=1e-10,
        )
    ):
        return -1.0

    raise ValueError(
        "Only pure x- or y-directed segments are supported "
        "by the current image-sign helper."
    )


# ============================================================
# GROUND-PLANE GREEN'S FUNCTION
# ============================================================

def pec_ground_green_function(
    observation_x_mm,
    observation_y_mm,
    source_x_mm,
    source_y_mm,
    source_direction_x,
    source_direction_y,
    frequency_hz: float,
):
    """
    Calculate the scalar free-space Green's function plus
    a PEC image contribution.

    This is a preparatory scalar kernel.

    It is NOT yet the complete vector EFIE interaction.

    The complete vector interaction, including testing and
    basis-function orientation, will be implemented in the
    impedance-matrix module.
    """

    # Direct path
    direct_distance = distance_2d(
        observation_x_mm,
        observation_y_mm,
        source_x_mm,
        source_y_mm,
    )

    direct_g = free_space_green_function(
        direct_distance,
        frequency_hz,
    )

    # Image path
    image_distance = image_distance_pec(
        observation_x_mm,
        observation_y_mm,
        source_x_mm,
        source_y_mm,
    )

    image_g = free_space_green_function(
        image_distance,
        frequency_hz,
    )

    # Image sign
    image_sign = pec_image_current_sign(
        source_direction_x,
        source_direction_y,
    )

    return (
        direct_g
        + image_sign * image_g
    )


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    frequency_hz = 1.0e9

    print("=" * 75)
    print("GREEN'S FUNCTION TEST")
    print("=" * 75)

    # --------------------------------------------------------
    # Basic physical quantities
    # --------------------------------------------------------

    wavelength_m = (
        wavelength_from_frequency(
            frequency_hz
        )
    )

    wavelength_mm = (
        m_to_mm(
            wavelength_m
        )
    )

    k = wavenumber(
        frequency_hz
    )

    print(
        f"Frequency        : "
        f"{frequency_hz / 1e9:.3f} GHz"
    )

    print(
        f"Wavelength       : "
        f"{wavelength_mm:.6f} mm"
    )

    print(
        f"Wave number k    : "
        f"{k:.6f} rad/m"
    )

    # --------------------------------------------------------
    # Test two different points
    # --------------------------------------------------------

    x1 = 0.0
    y1 = 1.25

    x2 = 0.0
    y2 = 3.75

    distance_m = distance_2d(
        x1,
        y1,
        x2,
        y2,
    )

    print("\nDIRECT PATH")
    print("-" * 75)

    print(
        f"Point 1          : "
        f"({x1:.2f}, {y1:.2f}) mm"
    )

    print(
        f"Point 2          : "
        f"({x2:.2f}, {y2:.2f}) mm"
    )

    print(
        f"Distance         : "
        f"{distance_m:.6e} m"
    )

    g = free_space_green_function(
        distance_m,
        frequency_hz,
    )

    print(
        f"G(R)             : "
        f"{g.real:.6e} "
        f"{g.imag:+.6e}j"
    )

    print(
        f"|G(R)|           : "
        f"{abs(g):.6e}"
    )

    # --------------------------------------------------------
    # PEC image test
    # --------------------------------------------------------

    image_x, image_y = (
        image_point_pec(
            x2,
            y2,
        )
    )

    image_distance = image_distance_pec(
        x1,
        y1,
        x2,
        y2,
    )

    print("\nPEC IMAGE")
    print("-" * 75)

    print(
        f"Source point     : "
        f"({x2:.2f}, {y2:.2f}) mm"
    )

    print(
        f"Image point      : "
        f"({image_x:.2f}, {image_y:.2f}) mm"
    )

    print(
        f"Image distance   : "
        f"{image_distance:.6e} m"
    )

    # --------------------------------------------------------
    # Vertical current
    # --------------------------------------------------------

    vertical_sign = (
        pec_image_current_sign(
            0.0,
            1.0,
        )
    )

    print(
        f"Vertical image sign   : "
        f"{vertical_sign:+.0f}"
    )

    # --------------------------------------------------------
    # Horizontal current
    # --------------------------------------------------------

    horizontal_sign = (
        pec_image_current_sign(
            1.0,
            0.0,
        )
    )

    print(
        f"Horizontal image sign : "
        f"{horizontal_sign:+.0f}"
    )

    print("\nVALIDATION")
    print("-" * 75)

    checks_passed = 0
    total_checks = 0

    # Wavelength
    total_checks += 1

    if np.isclose(
        wavelength_mm,
        299.792458,
        rtol=1e-8,
    ):
        checks_passed += 1
        print(
            "Wavelength test       : PASS"
        )
    else:
        print(
            "Wavelength test       : FAIL"
        )

    # Distance
    total_checks += 1

    if np.isclose(
        distance_m,
        0.0025,
        rtol=1e-10,
    ):
        checks_passed += 1
        print(
            "Distance test         : PASS"
        )
    else:
        print(
            "Distance test         : FAIL"
        )

    # Vertical image
    total_checks += 1

    if vertical_sign == 1.0:
        checks_passed += 1
        print(
            "Vertical image test   : PASS"
        )
    else:
        print(
            "Vertical image test   : FAIL"
        )

    # Horizontal image
    total_checks += 1

    if horizontal_sign == -1.0:
        checks_passed += 1
        print(
            "Horizontal image test : PASS"
        )
    else:
        print(
            "Horizontal image test : FAIL"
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

    print("=" * 75)