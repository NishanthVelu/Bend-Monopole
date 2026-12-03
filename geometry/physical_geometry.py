from dataclasses import dataclass
from typing import List, Tuple

from geometry.bend_monopole import (
    BendMonopoleGeometry,
    Segment,
    create_bend_monopole,
)


@dataclass
class GroundPlane:
    x_min_mm: float
    x_max_mm: float
    y_mm: float


@dataclass
class PhysicalStrip:
    vertical_bounds: Tuple[float, float, float, float]
    horizontal_bounds: Tuple[float, float, float, float]


@dataclass
class PhysicalBendMonopole:
    geometry: BendMonopoleGeometry
    ground_plane: GroundPlane
    strip: PhysicalStrip
    feed_position_mm: Tuple[float, float]


def create_physical_bend_monopole(
    vertical_length_mm: float = 60.0,
    horizontal_length_mm: float = 25.0,
    strip_width_mm: float = 2.0,
    segment_length_mm: float = 2.5,
    ground_x_min_mm: float = -75.0,
    ground_x_max_mm: float = 75.0,
):
    """
    Create the physical representation of the bend monopole.

    Geometry:

                    horizontal strip
                 ┌──────────────────────┐
                 │                      │
                 └──────────────────────┘
                         │
                         │
                         │ vertical strip
                         │
                         │
    =====================●========================
                         FEED
                         GROUND

    The centerline remains the basis for the initial
    thin-wire MoM discretization.
    """

    if strip_width_mm <= 0:
        raise ValueError("Strip width must be positive.")

    if ground_x_min_mm >= ground_x_max_mm:
        raise ValueError(
            "Ground-plane x_min must be smaller than x_max."
        )

    # ---------------------------------------------------------
    # Create the previously verified centerline geometry
    # ---------------------------------------------------------

    geometry = create_bend_monopole(
        vertical_length_mm=vertical_length_mm,
        horizontal_length_mm=horizontal_length_mm,
        strip_width_mm=strip_width_mm,
        segment_length_mm=segment_length_mm,
        bend_angle_deg=90.0,
    )

    half_width = strip_width_mm / 2.0

    # ---------------------------------------------------------
    # Vertical strip
    #
    # x range:
    #   -W/2 -> +W/2
    #
    # y range:
    #   0 -> vertical length
    # ---------------------------------------------------------

    vertical_bounds = (
        -half_width,
        half_width,
        0.0,
        vertical_length_mm,
    )

    # ---------------------------------------------------------
    # Horizontal strip
    #
    # x range:
    #   0 -> horizontal length
    #
    # y range:
    #   vertical_length - W/2
    #   vertical_length + W/2
    # ---------------------------------------------------------

    horizontal_bounds = (
        0.0,
        horizontal_length_mm,
        vertical_length_mm - half_width,
        vertical_length_mm + half_width,
    )

    strip = PhysicalStrip(
        vertical_bounds=vertical_bounds,
        horizontal_bounds=horizontal_bounds,
    )

    # ---------------------------------------------------------
    # Ground plane
    # ---------------------------------------------------------

    ground = GroundPlane(
        x_min_mm=ground_x_min_mm,
        x_max_mm=ground_x_max_mm,
        y_mm=0.0,
    )

    # ---------------------------------------------------------
    # Feed position
    # ---------------------------------------------------------

    feed_position = (0.0, 0.0)

    return PhysicalBendMonopole(
        geometry=geometry,
        ground_plane=ground,
        strip=strip,
        feed_position_mm=feed_position,
    )


def print_physical_geometry(model: PhysicalBendMonopole):
    """
    Print a complete physical-geometry summary.
    """

    geometry = model.geometry
    ground = model.ground_plane
    strip = model.strip

    print("=" * 75)
    print("PHYSICAL BEND MONOPOLE")
    print("=" * 75)

    print("\nMONOPOLE")
    print("-" * 75)

    print(
        f"Vertical length     : "
        f"{geometry.vertical_length_mm:.2f} mm"
    )

    print(
        f"Horizontal length   : "
        f"{geometry.horizontal_length_mm:.2f} mm"
    )

    print(
        f"Bend angle          : "
        f"{geometry.bend_angle_deg:.2f} degrees"
    )

    print(
        f"Strip width         : "
        f"{geometry.strip_width_mm:.2f} mm"
    )

    print(
        f"MoM segment length  : "
        f"{geometry.segments[0].length if hasattr(geometry.segments[0], 'length') else '2.50'} mm"
    )

    print(
        f"Total MoM segments  : "
        f"{len(geometry.segments)}"
    )

    print(
        f"Feed segment        : "
        f"{geometry.feed_segment_index}"
    )

    print("\nSTRIP BOUNDS")
    print("-" * 75)

    print(
        "Vertical strip      : "
        f"x=[{strip.vertical_bounds[0]:.2f}, "
        f"{strip.vertical_bounds[1]:.2f}] mm, "
        f"y=[{strip.vertical_bounds[2]:.2f}, "
        f"{strip.vertical_bounds[3]:.2f}] mm"
    )

    print(
        "Horizontal strip    : "
        f"x=[{strip.horizontal_bounds[0]:.2f}, "
        f"{strip.horizontal_bounds[1]:.2f}] mm, "
        f"y=[{strip.horizontal_bounds[2]:.2f}, "
        f"{strip.horizontal_bounds[3]:.2f}] mm"
    )

    print("\nGROUND PLANE")
    print("-" * 75)

    print(
        f"X range             : "
        f"{ground.x_min_mm:.2f} to "
        f"{ground.x_max_mm:.2f} mm"
    )

    print(
        f"Y position          : "
        f"{ground.y_mm:.2f} mm"
    )

    print("\nFEED")
    print("-" * 75)

    print(
        f"Position            : "
        f"({model.feed_position_mm[0]:.2f}, "
        f"{model.feed_position_mm[1]:.2f}) mm"
    )

    print("=" * 75)


if __name__ == "__main__":

    model = create_physical_bend_monopole()

    print_physical_geometry(model)