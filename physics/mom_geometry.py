"""
MoM Geometry Preprocessing
==========================

Converts the bend-monopole centerline geometry into the
quantities required by the Method of Moments solver.

For every segment we calculate:

    - segment center
    - segment length
    - direction vector
    - segment type
    - start/end coordinates

This module does NOT calculate the electromagnetic impedance
matrix yet. It only prepares and validates the geometry.
"""

from dataclasses import dataclass
import numpy as np

from geometry.bend_monopole import (
    BendMonopoleGeometry,
    create_bend_monopole,
)


# ============================================================
# DATA STRUCTURE
# ============================================================

@dataclass
class MoMSegment:
    """
    Solver-ready representation of one MoM segment.
    """

    index: int

    x1_mm: float
    y1_mm: float

    x2_mm: float
    y2_mm: float

    center_x_mm: float
    center_y_mm: float

    length_mm: float

    direction_x: float
    direction_y: float

    segment_type: str


# ============================================================
# CONVERSION
# ============================================================

def prepare_mom_segments(
    geometry: BendMonopoleGeometry,
):
    """
    Convert BendMonopoleGeometry into MoM solver segments.
    """

    mom_segments = []

    for index, segment in enumerate(
        geometry.segments
    ):

        # ----------------------------------------------------
        # Center coordinates
        # ----------------------------------------------------

        center_x = (
            segment.x1 + segment.x2
        ) / 2.0

        center_y = (
            segment.y1 + segment.y2
        ) / 2.0

        # ----------------------------------------------------
        # Direction vector
        # ----------------------------------------------------

        dx = (
            segment.x2 - segment.x1
        )

        dy = (
            segment.y2 - segment.y1
        )

        length = np.sqrt(
            dx**2 + dy**2
        )

        if length <= 0:
            raise ValueError(
                f"Segment {index} has zero length."
            )

        direction_x = dx / length
        direction_y = dy / length

        # ----------------------------------------------------
        # Create solver segment
        # ----------------------------------------------------

        mom_segment = MoMSegment(
            index=index,

            x1_mm=segment.x1,
            y1_mm=segment.y1,

            x2_mm=segment.x2,
            y2_mm=segment.y2,

            center_x_mm=center_x,
            center_y_mm=center_y,

            length_mm=length,

            direction_x=direction_x,
            direction_y=direction_y,

            segment_type=segment.segment_type,
        )

        mom_segments.append(
            mom_segment
        )

    return mom_segments


# ============================================================
# VALIDATION
# ============================================================

def validate_mom_segments(
    mom_segments,
    expected_segment_count=None,
):
    """
    Validate the solver-ready MoM geometry.
    """

    if len(mom_segments) == 0:
        raise ValueError(
            "No MoM segments were generated."
        )

    # --------------------------------------------------------
    # Segment count
    # --------------------------------------------------------

    if (
        expected_segment_count is not None
        and len(mom_segments)
        != expected_segment_count
    ):
        raise ValueError(
            f"Expected "
            f"{expected_segment_count} segments, "
            f"but received "
            f"{len(mom_segments)}."
        )

    # --------------------------------------------------------
    # Check each segment
    # --------------------------------------------------------

    for i, segment in enumerate(
        mom_segments
    ):

        if segment.index != i:
            raise ValueError(
                f"Segment index mismatch at {i}."
            )

        if segment.length_mm <= 0:
            raise ValueError(
                f"Segment {i} has invalid length."
            )

        # Direction vector magnitude
        direction_norm = np.sqrt(
            segment.direction_x**2
            + segment.direction_y**2
        )

        if not np.isclose(
            direction_norm,
            1.0,
            atol=1e-10,
        ):
            raise ValueError(
                f"Segment {i} direction vector "
                f"is not normalized."
            )

    # --------------------------------------------------------
    # Total conductor length
    # --------------------------------------------------------

    total_length_mm = sum(
        segment.length_mm
        for segment in mom_segments
    )

    # --------------------------------------------------------
    # Return results
    # --------------------------------------------------------

    return {
        "valid": True,
        "segment_count": len(
            mom_segments
        ),
        "total_length_mm": total_length_mm,
    }


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_mom_geometry_summary(
    mom_segments,
):
    """
    Print a detailed MoM geometry summary.
    """

    validation = validate_mom_segments(
        mom_segments,
        expected_segment_count=34,
    )

    print("=" * 80)
    print("MoM GEOMETRY PREPROCESSING")
    print("=" * 80)

    print(
        f"Number of segments : "
        f"{validation['segment_count']}"
    )

    print(
        f"Total conductor    : "
        f"{validation['total_length_mm']:.2f} mm"
    )

    print(
        "\nSEGMENT INFORMATION"
    )

    print("-" * 80)

    print(
        "Index | Center (mm)       | "
        "Length | Direction      | Type"
    )

    print("-" * 80)

    for segment in mom_segments:

        print(
            f"{segment.index:5d} | "
            f"({segment.center_x_mm:6.2f}, "
            f"{segment.center_y_mm:6.2f}) | "
            f"{segment.length_mm:6.2f} | "
            f"({segment.direction_x:5.2f}, "
            f"{segment.direction_y:5.2f}) | "
            f"{segment.segment_type}"
        )

    print("-" * 80)

    print(
        "Validation status : PASS"
    )

    print("=" * 80)


# ============================================================
# MAIN TEST
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # Create our verified bend monopole
    # --------------------------------------------------------

    geometry = create_bend_monopole(
        vertical_length_mm=60.0,
        horizontal_length_mm=25.0,
        strip_width_mm=2.0,
        segment_length_mm=2.5,
        bend_angle_deg=90.0,
    )

    # --------------------------------------------------------
    # Convert to MoM representation
    # --------------------------------------------------------

    mom_segments = prepare_mom_segments(
        geometry
    )

    # --------------------------------------------------------
    # Print validation
    # --------------------------------------------------------

    print_mom_geometry_summary(
        mom_segments
    )