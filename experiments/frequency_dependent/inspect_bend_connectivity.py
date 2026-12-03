from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from physics.thin_wire_mpiemom import build_mesh

cases = [(60.0, 15.0), (61.0, 15.0)]
segment_sizes = [2.5, 1.25, 0.625]

for v, h in cases:
    print("\n" + "=" * 100)
    print(f"GEOMETRY V={v} mm, H={h} mm")

    for seg in segment_sizes:
        mesh = build_mesh(
            vertical_length_mm=v,
            horizontal_length_mm=h,
            bend_angle_deg=90.0,
            segment_length_mm=seg,
            wire_radius_mm=1.0
        )

        coords = np.array([
            [n.x_m * 1000, n.y_m * 1000]
            for n in mesh.nodes
        ])

        vectors = []
        for e in mesh.elements:
            p0 = coords[e.start_node]
            p1 = coords[e.end_node]
            vectors.append(p1 - p0)

        vectors = np.asarray(vectors)
        lengths = np.linalg.norm(vectors, axis=1)

        # Find locations where consecutive element directions change.
        turns = []
        for i in range(len(vectors) - 1):
            a = vectors[i] / np.linalg.norm(vectors[i])
            b = vectors[i + 1] / np.linalg.norm(vectors[i + 1])
            if abs(np.dot(a, b)) < 0.99:
                turns.append(i)

        print(f"\nMESH={seg} mm")
        print(f"Nodes={mesh.n_nodes}, Elements={mesh.n_elements}")
        print(f"Feed node={mesh.feed_node}")
        print(f"Feed coordinate={coords[mesh.feed_node]}")
        print(f"Detected direction changes={turns}")

        # Print elements surrounding every detected bend.
        for turn in turns:
            print(f"\nElements around direction change at {turn}:")
            for j in range(max(0, turn - 2), min(len(mesh.elements), turn + 4)):
                e = mesh.elements[j]
                p0 = coords[e.start_node]
                p1 = coords[e.end_node]
                print(
                    f"Element {j:3d}: "
                    f"nodes=({e.start_node},{e.end_node}) "
                    f"start=({p0[0]:.6f},{p0[1]:.6f}) "
                    f"end=({p1[0]:.6f},{p1[1]:.6f}) "
                    f"length={lengths[j]:.6f} mm"
                )

        print("\nFirst three elements near feed:")
        for j in range(min(3, len(mesh.elements))):
            e = mesh.elements[j]
            print(
                f"Element {j}: "
                f"nodes=({e.start_node},{e.end_node}), "
                f"length={lengths[j]:.6f} mm"
            )

print("\nBEND CONNECTIVITY AUDIT COMPLETE")
