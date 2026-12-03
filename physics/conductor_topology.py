"""
physics/conductor_topology.py

Conductor topology and connectivity for the bent monopole.

Purpose
-------
Represent the MoM segments as one continuous conductor.

The topology layer does NOT solve the electromagnetic problem.
It establishes:

    - nodes / junctions
    - segment-to-node connectivity
    - feed node
    - open termination
    - internal junctions
    - connected components
    - continuity relationships

This will later be used by the continuous-wire MoM / EFIE formulation.

Current geometry:
    34 segments
    24 vertical segments
    10 horizontal segments
    33 internal junctions
    1 feed node
    1 open-end node
"""

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from geometry.bend_monopole import (
    BendMonopoleGeometry,
    create_bend_monopole,
)
from physics.mom_geometry import (
    MoMSegment,
    prepare_mom_segments,
)


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class ConductorNode:
    """
    A physical node along the conductor centerline.

    A node can be:

        FEED
        INTERNAL
        OPEN_END
    """

    index: int
    x_mm: float
    y_mm: float
    node_type: str

    connected_segments: List[int]


@dataclass
class SegmentConnectivity:
    """
    Connectivity information for one MoM segment.

    start_node:
        Node at the beginning of the segment.

    end_node:
        Node at the end of the segment.
    """

    segment_index: int
    start_node: int
    end_node: int


@dataclass
class ConductorTopology:
    """
    Complete topology of a continuous conductor.
    """

    nodes: List[ConductorNode]
    segment_connectivity: List[SegmentConnectivity]

    feed_node: int
    open_end_node: int

    internal_junctions: List[int]

    number_of_segments: int
    number_of_nodes: int
    number_of_components: int


# =============================================================================
# NUMERICAL HELPERS
# =============================================================================

def points_are_equal(
    x1_mm: float,
    y1_mm: float,
    x2_mm: float,
    y2_mm: float,
    tolerance_mm: float = 1e-9,
) -> bool:
    """
    Check whether two points are coincident within tolerance.
    """

    distance = np.sqrt(
        (x1_mm - x2_mm) ** 2
        + (y1_mm - y2_mm) ** 2
    )

    return distance <= tolerance_mm


# =============================================================================
# TOPOLOGY CONSTRUCTION
# =============================================================================

def build_conductor_topology(
    geometry: BendMonopoleGeometry,
    mom_segments: List[MoMSegment],
    tolerance_mm: float = 1e-9,
) -> ConductorTopology:
    """
    Build the node/segment topology of the continuous conductor.

    Parameters
    ----------
    geometry:
        Original bend monopole geometry.

    mom_segments:
        MoM-preprocessed segments.

    tolerance_mm:
        Coordinate matching tolerance.

    Returns
    -------
    ConductorTopology
        Complete conductor connectivity.
    """

    if len(geometry.segments) != len(mom_segments):
        raise ValueError(
            "Geometry segment count and MoM segment count do not match."
        )

    if len(mom_segments) == 0:
        raise ValueError("No MoM segments were provided.")

    nodes: List[ConductorNode] = []
    segment_connectivity: List[SegmentConnectivity] = []

    # -------------------------------------------------------------------------
    # Helper to create/reuse a node
    # -------------------------------------------------------------------------

    def get_or_create_node(
        x_mm: float,
        y_mm: float,
    ) -> int:

        for node in nodes:
            if points_are_equal(
                node.x_mm,
                node.y_mm,
                x_mm,
                y_mm,
                tolerance_mm,
            ):
                return node.index

        node_index = len(nodes)

        nodes.append(
            ConductorNode(
                index=node_index,
                x_mm=x_mm,
                y_mm=y_mm,
                node_type="UNCLASSIFIED",
                connected_segments=[],
            )
        )

        return node_index

    # -------------------------------------------------------------------------
    # Create nodes and segment connectivity
    # -------------------------------------------------------------------------

    for segment in mom_segments:

        start_node = get_or_create_node(
            segment.x1_mm,
            segment.y1_mm,
        )

        end_node = get_or_create_node(
            segment.x2_mm,
            segment.y2_mm,
        )

        segment_connectivity.append(
            SegmentConnectivity(
                segment_index=segment.index,
                start_node=start_node,
                end_node=end_node,
            )
        )

        nodes[start_node].connected_segments.append(segment.index)
        nodes[end_node].connected_segments.append(segment.index)

    # -------------------------------------------------------------------------
    # Classify nodes
    # -------------------------------------------------------------------------

    for node in nodes:

        connection_count = len(node.connected_segments)

        if connection_count == 1:

            # One end of the complete conductor.
            #
            # For this project the feed is the first node.
            #
            # The other single-connected node is the open termination.

            if node.index == 0:
                node.node_type = "FEED"
            else:
                node.node_type = "OPEN_END"

        elif connection_count == 2:

            node.node_type = "INTERNAL"

        else:

            # A value other than 1 or 2 indicates a branching conductor.
            # Our present bent monopole should not contain branches.

            node.node_type = "JUNCTION"

    # -------------------------------------------------------------------------
    # Identify feed node
    # -------------------------------------------------------------------------

    feed_segment_index = geometry.feed_segment_index

    feed_segment = mom_segments[feed_segment_index]

    feed_node = None

    # The feed is located at the beginning of segment 0 in our geometry.
    # We identify it geometrically rather than relying only on node index.

    feed_x_mm = feed_segment.x1_mm
    feed_y_mm = feed_segment.y1_mm

    for node in nodes:

        if points_are_equal(
            node.x_mm,
            node.y_mm,
            feed_x_mm,
            feed_y_mm,
            tolerance_mm,
        ):
            feed_node = node.index
            break

    if feed_node is None:
        raise RuntimeError("Could not identify the feed node.")

    nodes[feed_node].node_type = "FEED"

    # -------------------------------------------------------------------------
    # Identify open termination
    # -------------------------------------------------------------------------

    end_segment = mom_segments[-1]

    open_x_mm = end_segment.x2_mm
    open_y_mm = end_segment.y2_mm

    open_end_node = None

    for node in nodes:

        if points_are_equal(
            node.x_mm,
            node.y_mm,
            open_x_mm,
            open_y_mm,
            tolerance_mm,
        ):
            open_end_node = node.index
            break

    if open_end_node is None:
        raise RuntimeError("Could not identify the open-end node.")

    nodes[open_end_node].node_type = "OPEN_END"

    # -------------------------------------------------------------------------
    # Identify internal junctions
    # -------------------------------------------------------------------------

    internal_junctions = [
        node.index
        for node in nodes
        if node.node_type == "INTERNAL"
    ]

    # -------------------------------------------------------------------------
    # Connected component check
    # -------------------------------------------------------------------------

    number_of_components = count_connected_components(
        nodes,
        segment_connectivity,
    )

    topology = ConductorTopology(
        nodes=nodes,
        segment_connectivity=segment_connectivity,
        feed_node=feed_node,
        open_end_node=open_end_node,
        internal_junctions=internal_junctions,
        number_of_segments=len(mom_segments),
        number_of_nodes=len(nodes),
        number_of_components=number_of_components,
    )

    return topology


# =============================================================================
# CONNECTED COMPONENT ANALYSIS
# =============================================================================

def count_connected_components(
    nodes: List[ConductorNode],
    segment_connectivity: List[SegmentConnectivity],
) -> int:
    """
    Count connected components using graph traversal.
    """

    if len(nodes) == 0:
        return 0

    adjacency = {
        node.index: set()
        for node in nodes
    }

    for connection in segment_connectivity:

        a = connection.start_node
        b = connection.end_node

        adjacency[a].add(b)
        adjacency[b].add(a)

    visited = set()
    components = 0

    for node in nodes:

        if node.index in visited:
            continue

        components += 1

        stack = [node.index]

        while stack:

            current = stack.pop()

            if current in visited:
                continue

            visited.add(current)

            for neighbour in adjacency[current]:

                if neighbour not in visited:
                    stack.append(neighbour)

    return components


# =============================================================================
# CONTINUITY RELATIONSHIPS
# =============================================================================

def build_continuity_pairs(
    topology: ConductorTopology,
) -> List[Tuple[int, int, int]]:
    """
    Build local continuity relationships.

    Each returned tuple is:

        (junction_node, segment_a, segment_b)

    meaning that segment_a and segment_b meet at the same
    physical conductor junction.

    These relationships are NOT used to force the entire
    antenna current to be constant.

    They describe where continuity must be enforced in the
    eventual continuous-wire formulation.
    """

    continuity_pairs = []

    for node_index in topology.internal_junctions:

        node = topology.nodes[node_index]

        if len(node.connected_segments) != 2:
            raise ValueError(
                f"Internal node {node_index} does not have exactly "
                f"two connected segments."
            )

        segment_a = node.connected_segments[0]
        segment_b = node.connected_segments[1]

        continuity_pairs.append(
            (
                node_index,
                segment_a,
                segment_b,
            )
        )

    return continuity_pairs


# =============================================================================
# TOPOLOGY VALIDATION
# =============================================================================

def validate_conductor_topology(
    topology: ConductorTopology,
    expected_segments: int = 34,
    expected_internal_junctions: int = 33,
) -> bool:
    """
    Validate the conductor topology.
    """

    # -------------------------------------------------------------------------
    # Segment count
    # -------------------------------------------------------------------------

    if topology.number_of_segments != expected_segments:
        raise AssertionError(
            f"Expected {expected_segments} segments, got "
            f"{topology.number_of_segments}."
        )

    # -------------------------------------------------------------------------
    # Node count
    #
    # A chain of N segments has N+1 nodes.
    # -------------------------------------------------------------------------

    expected_nodes = expected_segments + 1

    if topology.number_of_nodes != expected_nodes:
        raise AssertionError(
            f"Expected {expected_nodes} nodes, got "
            f"{topology.number_of_nodes}."
        )

    # -------------------------------------------------------------------------
    # Internal junction count
    # -------------------------------------------------------------------------

    if len(topology.internal_junctions) != expected_internal_junctions:
        raise AssertionError(
            f"Expected {expected_internal_junctions} internal junctions, "
            f"got {len(topology.internal_junctions)}."
        )

    # -------------------------------------------------------------------------
    # One connected conductor
    # -------------------------------------------------------------------------

    if topology.number_of_components != 1:
        raise AssertionError(
            "Conductor is not a single connected component."
        )

    # -------------------------------------------------------------------------
    # Feed node
    # -------------------------------------------------------------------------

    if topology.nodes[topology.feed_node].node_type != "FEED":
        raise AssertionError(
            "Feed node is not classified correctly."
        )

    # -------------------------------------------------------------------------
    # Open-end node
    # -------------------------------------------------------------------------

    if topology.nodes[topology.open_end_node].node_type != "OPEN_END":
        raise AssertionError(
            "Open-end node is not classified correctly."
        )

    # -------------------------------------------------------------------------
    # Exactly two endpoints
    # -------------------------------------------------------------------------

    endpoint_nodes = [
        node
        for node in topology.nodes
        if node.node_type in ("FEED", "OPEN_END")
    ]

    if len(endpoint_nodes) != 2:
        raise AssertionError(
            f"Expected exactly 2 endpoints, got {len(endpoint_nodes)}."
        )

    # -------------------------------------------------------------------------
    # Every internal node must connect exactly two segments
    # -------------------------------------------------------------------------

    for node_index in topology.internal_junctions:

        node = topology.nodes[node_index]

        if len(node.connected_segments) != 2:
            raise AssertionError(
                f"Internal node {node_index} has "
                f"{len(node.connected_segments)} connected segments."
            )

    # -------------------------------------------------------------------------
    # Every segment must have exactly two nodes
    # -------------------------------------------------------------------------

    if len(topology.segment_connectivity) != expected_segments:
        raise AssertionError(
            "Segment connectivity count does not match segment count."
        )

    return True


# =============================================================================
# PRINTING
# =============================================================================

def print_topology_summary(
    topology: ConductorTopology,
) -> None:
    """
    Print a human-readable topology summary.
    """

    print()
    print("=" * 80)
    print("BEND MONOPOLE - CONDUCTOR TOPOLOGY")
    print("=" * 80)

    print(f"Segments              : {topology.number_of_segments}")
    print(f"Nodes                 : {topology.number_of_nodes}")
    print(f"Internal junctions    : {len(topology.internal_junctions)}")
    print(f"Connected components  : {topology.number_of_components}")
    print(f"Feed node             : {topology.feed_node}")
    print(f"Open-end node         : {topology.open_end_node}")

    print()
    print("NODE SUMMARY")
    print("-" * 80)

    for node in topology.nodes:

        print(
            f"Node {node.index:2d} : "
            f"({node.x_mm:7.2f}, {node.y_mm:7.2f}) mm | "
            f"{node.node_type:12s} | "
            f"segments = {node.connected_segments}"
        )

    print()
    print("SEGMENT CONNECTIVITY")
    print("-" * 80)

    for connection in topology.segment_connectivity:

        print(
            f"Segment {connection.segment_index:2d} : "
            f"Node {connection.start_node:2d} -> "
            f"Node {connection.end_node:2d}"
        )

    print()
    print("CONTINUITY RELATIONSHIPS")
    print("-" * 80)

    continuity_pairs = build_continuity_pairs(topology)

    for node_index, segment_a, segment_b in continuity_pairs:

        print(
            f"Junction Node {node_index:2d} : "
            f"Segment {segment_a:2d} <-> Segment {segment_b:2d}"
        )


# =============================================================================
# MAIN TEST
# =============================================================================

def main() -> None:

    print("=" * 80)
    print("BEND MONOPOLE - CONDUCTOR TOPOLOGY TEST")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # Create geometry
    # -------------------------------------------------------------------------

    geometry = create_bend_monopole(
        vertical_length_mm=60.0,
        horizontal_length_mm=25.0,
        bend_angle_deg=90.0,
        strip_width_mm=2.0,
        segment_length_mm=2.5,
    )

    # -------------------------------------------------------------------------
    # Prepare MoM segments
    # -------------------------------------------------------------------------

    mom_segments = prepare_mom_segments(geometry)

    # -------------------------------------------------------------------------
    # Build topology
    # -------------------------------------------------------------------------

    print()
    print("Building conductor topology...")

    topology = build_conductor_topology(
        geometry,
        mom_segments,
    )

    # -------------------------------------------------------------------------
    # Print summary
    # -------------------------------------------------------------------------

    print_topology_summary(topology)

    # -------------------------------------------------------------------------
    # Validation
    # -------------------------------------------------------------------------

    print()
    print("VALIDATION")
    print("-" * 80)

    checks = []

    try:
        validate_conductor_topology(topology)
        checks.append(
            ("34 segments", True)
        )
    except AssertionError as exc:
        print(f"34 segments           : FAIL ({exc})")
        checks.append(
            ("34 segments", False)
        )
    else:
        print("34 segments           : PASS")

    if topology.number_of_nodes == 35:
        print("35 nodes              : PASS")
        checks.append(
            ("35 nodes", True)
        )
    else:
        print(
            f"35 nodes              : FAIL "
            f"(got {topology.number_of_nodes})"
        )
        checks.append(
            ("35 nodes", False)
        )

    if len(topology.internal_junctions) == 33:
        print("33 internal junctions : PASS")
        checks.append(
            ("33 internal junctions", True)
        )
    else:
        print(
            f"33 internal junctions : FAIL "
            f"(got {len(topology.internal_junctions)})"
        )
        checks.append(
            ("33 internal junctions", False)
        )

    if topology.number_of_components == 1:
        print("Single conductor       : PASS")
        checks.append(
            ("Single conductor", True)
        )
    else:
        print(
            f"Single conductor       : FAIL "
            f"(got {topology.number_of_components} components)"
        )
        checks.append(
            ("Single conductor", False)
        )

    # -------------------------------------------------------------------------
    # Explicit bend check
    # -------------------------------------------------------------------------

    bend_connection = topology.segment_connectivity[24]

    bend_node = bend_connection.start_node

    bend_node_data = topology.nodes[bend_node]

    print()

    if (
        bend_node_data.x_mm == 0.0
        and bend_node_data.y_mm == 60.0
        and set(bend_node_data.connected_segments) == {23, 24}
    ):
        print("90-degree bend connectivity : PASS")
        checks.append(
            ("90-degree bend connectivity", True)
        )
    else:
        print("90-degree bend connectivity : FAIL")
        checks.append(
            ("90-degree bend connectivity", False)
        )

    # -------------------------------------------------------------------------
    # Continuity relationship check
    # -------------------------------------------------------------------------

    continuity_pairs = build_continuity_pairs(topology)

    bend_continuity_found = False

    for node_index, segment_a, segment_b in continuity_pairs:

        if {segment_a, segment_b} == {23, 24}:

            bend_continuity_found = True

            break

    if bend_continuity_found:
        print("Bend current continuity    : PASS")
        checks.append(
            ("Bend current continuity", True)
        )
    else:
        print("Bend current continuity    : FAIL")
        checks.append(
            ("Bend current continuity", False)
        )

    # -------------------------------------------------------------------------
    # Overall status
    # -------------------------------------------------------------------------

    passed = sum(
        1
        for _, status in checks
        if status
    )

    total = len(checks)

    print()
    print(f"Checks passed        : {passed}/{total}")

    if passed == total:
        print("Overall status       : PASS")
    else:
        print("Overall status       : FAIL")

    print("=" * 80)


if __name__ == "__main__":
    main()