from dataclasses import dataclass
import numpy as np


# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class Segment:
    """
    Represents one MoM centerline segment.
    """

    x1: float
    y1: float

    x2: float
    y2: float

    segment_type: str
    direction: str

    length_mm: float


@dataclass
class BendMonopoleGeometry:
    """
    Complete centerline representation of the bend monopole.
    """

    vertical_length_mm: float
    horizontal_length_mm: float

    bend_angle_deg: float

    strip_width_mm: float
    segment_length_mm: float

    segments: list

    feed_segment_index: int


# ============================================================
# GEOMETRY GENERATOR
# ============================================================

def create_bend_monopole(
    vertical_length_mm: float,
    horizontal_length_mm: float,
    strip_width_mm: float = 2.0,
    segment_length_mm: float = 2.5,
    bend_angle_deg: float = 90.0,
):
    """
    Create a parameterized 90-degree bend monopole.

    Coordinate system
    -----------------

                     +y
                      ↑
                      │
                      │
                      │
                      │
                      │
                      │
                      └──────────────────→ +x
                     feed

    The conductor starts at the feed, travels vertically
    upward, bends by 90 degrees, and then travels
    horizontally in +x.

    Parameters
    ----------
    vertical_length_mm : float
        Distance from feed to the bend.

    horizontal_length_mm : float
        Length of the horizontal section after the bend.

    strip_width_mm : float
        Physical conductor width.

        This is stored here as a geometry parameter.
        The finite-width physical representation is handled
        separately by physical_geometry.py.

    segment_length_mm : float
        Desired MoM discretization length.

    bend_angle_deg : float
        Bend angle.

        Version 1 supports only 90 degrees.

    Returns
    -------
    BendMonopoleGeometry
        Parameterized bend-monopole geometry.
    """

    # ========================================================
    # INPUT VALIDATION
    # ========================================================

    if vertical_length_mm <= 0:
        raise ValueError(
            "vertical_length_mm must be positive."
        )

    if horizontal_length_mm <= 0:
        raise ValueError(
            "horizontal_length_mm must be positive."
        )

    if strip_width_mm <= 0:
        raise ValueError(
            "strip_width_mm must be positive."
        )

    if segment_length_mm <= 0:
        raise ValueError(
            "segment_length_mm must be positive."
        )

    if not np.isclose(
        bend_angle_deg,
        90.0
    ):
        raise ValueError(
            "Version 1 supports only a 90-degree bend."
        )

    # ========================================================
    # SEGMENT STORAGE
    # ========================================================

    segments = []

    # ========================================================
    # VERTICAL SECTION
    # ========================================================

    vertical_points = np.arange(
        0.0,
        vertical_length_mm,
        segment_length_mm,
    )

    for y1 in vertical_points:

        y2 = min(
            y1 + segment_length_mm,
            vertical_length_mm,
        )

        segment_length = y2 - y1

        if segment_length <= 0:
            continue

        segments.append(
            Segment(
                x1=0.0,
                y1=float(y1),

                x2=0.0,
                y2=float(y2),

                segment_type="monopole_vertical",

                direction="y",

                length_mm=float(segment_length),
            )
        )

    # ========================================================
    # HORIZONTAL SECTION
    # ========================================================

    horizontal_points = np.arange(
        0.0,
        horizontal_length_mm,
        segment_length_mm,
    )

    for x1 in horizontal_points:

        x2 = min(
            x1 + segment_length_mm,
            horizontal_length_mm,
        )

        segment_length = x2 - x1

        if segment_length <= 0:
            continue

        segments.append(
            Segment(
                x1=float(x1),
                y1=float(vertical_length_mm),

                x2=float(x2),
                y2=float(vertical_length_mm),

                segment_type="monopole_horizontal",

                direction="x",

                length_mm=float(segment_length),
            )
        )

    # ========================================================
    # FEED
    # ========================================================

    # The first vertical segment starts at the feed.
    feed_segment_index = 0

    # ========================================================
    # CREATE GEOMETRY OBJECT
    # ========================================================

    geometry = BendMonopoleGeometry(
        vertical_length_mm=float(
            vertical_length_mm
        ),

        horizontal_length_mm=float(
            horizontal_length_mm
        ),

        bend_angle_deg=float(
            bend_angle_deg
        ),

        strip_width_mm=float(
            strip_width_mm
        ),

        segment_length_mm=float(
            segment_length_mm
        ),

        segments=segments,

        feed_segment_index=feed_segment_index,
    )

    return geometry


# ============================================================
# GEOMETRY VALIDATION
# ============================================================

def validate_geometry(
    geometry: BendMonopoleGeometry,
):
    """
    Perform basic topology and discretization checks.

    Returns
    -------
    dict
        Validation results.
    """

    segments = geometry.segments

    if len(segments) == 0:
        raise ValueError(
            "Geometry contains no segments."
        )

    # --------------------------------------------------------
    # Check feed
    # --------------------------------------------------------

    feed_index = geometry.feed_segment_index

    if not (
        0 <= feed_index < len(segments)
    ):
        raise ValueError(
            "Feed segment index is invalid."
        )

    feed_segment = segments[feed_index]

    if not (
        np.isclose(feed_segment.x1, 0.0)
        and np.isclose(feed_segment.y1, 0.0)
    ):
        raise ValueError(
            "Feed segment does not start at (0, 0)."
        )

    # --------------------------------------------------------
    # Check vertical section
    # --------------------------------------------------------

    vertical_segments = [
        s
        for s in segments
        if s.segment_type
        == "monopole_vertical"
    ]

    horizontal_segments = [
        s
        for s in segments
        if s.segment_type
        == "monopole_horizontal"
    ]

    if len(vertical_segments) == 0:
        raise ValueError(
            "No vertical monopole segments found."
        )

    if len(horizontal_segments) == 0:
        raise ValueError(
            "No horizontal monopole segments found."
        )

    # --------------------------------------------------------
    # Check vertical endpoint
    # --------------------------------------------------------

    last_vertical = vertical_segments[-1]

    if not (
        np.isclose(
            last_vertical.y2,
            geometry.vertical_length_mm,
        )
    ):
        raise ValueError(
            "Vertical section does not end "
            "at the specified bend height."
        )

    # --------------------------------------------------------
    # Check horizontal endpoint
    # --------------------------------------------------------

    last_horizontal = horizontal_segments[-1]

    if not (
        np.isclose(
            last_horizontal.x2,
            geometry.horizontal_length_mm,
        )
    ):
        raise ValueError(
            "Horizontal section does not reach "
            "the specified horizontal length."
        )

    # --------------------------------------------------------
    # Check bend continuity
    # --------------------------------------------------------

    first_horizontal = horizontal_segments[0]

    if not (
        np.isclose(
            first_horizontal.x1,
            0.0,
        )
        and np.isclose(
            first_horizontal.y1,
            geometry.vertical_length_mm,
        )
    ):
        raise ValueError(
            "Horizontal section does not start "
            "at the bend."
        )

    # --------------------------------------------------------
    # Check segment lengths
    # --------------------------------------------------------

    invalid_lengths = [
        s.length_mm
        for s in segments
        if s.length_mm <= 0
    ]

    if invalid_lengths:
        raise ValueError(
            "One or more segments have "
            "invalid lengths."
        )

    # --------------------------------------------------------
    # Expected total conductor length
    # --------------------------------------------------------

    expected_length = (
        geometry.vertical_length_mm
        + geometry.horizontal_length_mm
    )

    actual_length = sum(
        s.length_mm
        for s in segments
    )

    length_error = abs(
        actual_length - expected_length
    )

    if length_error > 1e-9:
        raise ValueError(
            "Total discretized conductor length "
            "does not match expected length."
        )

    # --------------------------------------------------------
    # Return validation information
    # --------------------------------------------------------

    return {
        "valid": True,

        "total_segments": len(segments),

        "vertical_segments": len(
            vertical_segments
        ),

        "horizontal_segments": len(
            horizontal_segments
        ),

        "feed_segment_index": feed_index,

        "expected_conductor_length_mm":
            expected_length,

        "actual_conductor_length_mm":
            actual_length,

        "length_error_mm":
            length_error,
    }


# ============================================================
# SUMMARY
# ============================================================

def print_geometry_summary(
    geometry: BendMonopoleGeometry,
):
    """
    Print a detailed geometry summary.
    """

    validation = validate_geometry(
        geometry
    )

    print("=" * 75)
    print("BEND MONOPOLE GEOMETRY")
    print("=" * 75)

    print(
        f"Vertical length   : "
        f"{geometry.vertical_length_mm:.2f} mm"
    )

    print(
        f"Horizontal length : "
        f"{geometry.horizontal_length_mm:.2f} mm"
    )

    print(
        f"Bend angle        : "
        f"{geometry.bend_angle_deg:.2f} degrees"
    )

    print(
        f"Strip width       : "
        f"{geometry.strip_width_mm:.2f} mm"
    )

    print(
        f"Target segment    : "
        f"{geometry.segment_length_mm:.2f} mm"
    )

    print(
        f"Total segments    : "
        f"{validation['total_segments']}"
    )

    print(
        f"Vertical segments : "
        f"{validation['vertical_segments']}"
    )

    print(
        f"Horizontal segments: "
        f"{validation['horizontal_segments']}"
    )

    print(
        f"Feed segment      : "
        f"{geometry.feed_segment_index}"
    )

    print(
        f"Total conductor   : "
        f"{validation['actual_conductor_length_mm']:.2f} mm"
    )

    print(
        f"Expected conductor: "
        f"{validation['expected_conductor_length_mm']:.2f} mm"
    )

    print(
        f"Length error      : "
        f"{validation['length_error_mm']:.6e} mm"
    )

    print("\nFIRST 5 SEGMENTS")
    print("-" * 75)

    for i, segment in enumerate(
        geometry.segments[:5]
    ):

        print(
            f"{i:3d}: "
            f"({segment.x1:.2f}, "
            f"{segment.y1:.2f}) -> "
            f"({segment.x2:.2f}, "
            f"{segment.y2:.2f}) | "
            f"{segment.segment_type} | "
            f"direction={segment.direction} | "
            f"length={segment.length_mm:.2f} mm"
        )

    print("\nLAST 5 SEGMENTS")
    print("-" * 75)

    start = max(
        0,
        len(geometry.segments) - 5,
    )

    for i, segment in enumerate(
        geometry.segments[start:],
        start=start,
    ):

        print(
            f"{i:3d}: "
            f"({segment.x1:.2f}, "
            f"{segment.y1:.2f}) -> "
            f"({segment.x2:.2f}, "
            f"{segment.y2:.2f}) | "
            f"{segment.segment_type} | "
            f"direction={segment.direction} | "
            f"length={segment.length_mm:.2f} mm"
        )

    print("\nGEOMETRY VALIDATION")
    print("-" * 75)
    print("Status            : PASS")

    print("=" * 75)


# ============================================================
# MAIN TEST
# ============================================================

if __name__ == "__main__":

    geometry = create_bend_monopole(
        vertical_length_mm=60.0,
        horizontal_length_mm=25.0,
        strip_width_mm=2.0,
        segment_length_mm=2.5,
        bend_angle_deg=90.0,
    )

    print_geometry_summary(
        geometry
    )