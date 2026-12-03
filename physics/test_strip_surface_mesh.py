
import numpy as np

from physics.strip_surface_mesh import build_strip_surface_mesh


WIDTH_MM = 2.0
MAX_EDGE_MM = 2.5

TEST_CASES = [
    (40.0, 0.1),
    (60.0, 25.0),
    (100.0, 50.0),
    (60.0, 0.0),
]


def expected_area_mm2(lv, lh, width):
    half = width / 2.0
    return width * lv + width * lh - min(lh, half) * half


def test_mesh(lv, lh):
    mesh = build_strip_surface_mesh(
        vertical_length_mm=lv,
        horizontal_length_mm=lh,
        width_mm=WIDTH_MM,
        max_cell_size_mm=MAX_EDGE_MM,
    )

    vertices = np.asarray(mesh.vertices_m)
    triangles = np.asarray(mesh.triangles)
    areas = np.asarray(mesh.triangle_areas_m2)
    feed_edges = np.asarray(mesh.feed_edges)

    actual_area_mm2 = mesh.total_area_m2 * 1e6
    expected_area = expected_area_mm2(lv, lh, WIDTH_MM)

    # Measure every triangle edge, including the diagonal.
    triangle_points = vertices[triangles]

    edge_lengths_m = np.concatenate([
        np.linalg.norm(
            triangle_points[:, 1] - triangle_points[:, 0], axis=1
        ),
        np.linalg.norm(
            triangle_points[:, 2] - triangle_points[:, 1], axis=1
        ),
        np.linalg.norm(
            triangle_points[:, 0] - triangle_points[:, 2], axis=1
        ),
    ])

    max_edge_mm = float(np.max(edge_lengths_m) * 1000.0)

    # Feed boundary validation.
    feed_points = vertices[feed_edges]
    feed_lengths_mm = (
        np.linalg.norm(
            feed_points[:, 1] - feed_points[:, 0], axis=1
        ) * 1000.0
    )

    print(f"\nLv={lv:.1f} mm, Lh={lh:.1f} mm")
    print(f"  Vertices: {len(vertices)}")
    print(f"  Triangles: {len(triangles)}")
    print(f"  Feed edges: {len(feed_edges)}")
    print(f"  Area: {actual_area_mm2:.6f} mm^2")
    print(f"  Expected area: {expected_area:.6f} mm^2")
    print(f"  Maximum triangle edge: {max_edge_mm:.6f} mm")
    print(f"  Total feed width: {feed_lengths_mm.sum():.6f} mm")

    assert vertices.ndim == 2 and vertices.shape[1] == 3
    assert triangles.ndim == 2 and triangles.shape[1] == 3
    assert len(vertices) > 0 and len(triangles) > 0
    assert np.all(np.isfinite(vertices))
    assert np.all(np.isfinite(areas))
    assert np.all(areas > 0.0)
    assert np.all(triangles >= 0)
    assert np.all(triangles < len(vertices))

    assert np.isclose(
        actual_area_mm2, expected_area, rtol=1e-9, atol=1e-9
    ), "Surface area mismatch"

    # This is the check missing from your current test.
    assert max_edge_mm <= MAX_EDGE_MM + 1e-9, (
        f"Triangle edge exceeds {MAX_EDGE_MM} mm: "
        f"{max_edge_mm:.6f} mm"
    )

    assert feed_edges.ndim == 2 and feed_edges.shape[1] == 2
    assert len(feed_edges) > 0
    assert np.all(feed_edges >= 0)
    assert np.all(feed_edges < len(vertices))

    assert np.allclose(
        feed_points[:, :, 1], 0.0, atol=1e-12
    ), "Feed edge is not on y=0"

    assert np.all(feed_lengths_mm > 0.0)
    assert np.isclose(
        feed_lengths_mm.sum(),
        WIDTH_MM,
        rtol=1e-9,
        atol=1e-9,
    ), "Feed edges do not span the full strip width"

    print("  RESULT: PASS")


def main():
    print("=" * 65)
    print("FLAT-STRIP SURFACE MESH VALIDATION")
    print("=" * 65)

    for lv, lh in TEST_CASES:
        test_mesh(lv, lh)

    print("\nAll surface-mesh tests passed.")


if __name__ == "__main__":
    main()
