from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from physics.thin_wire_mpiemom import build_mesh


CASES = [
    (60.0, 15.0),
    (61.0, 15.0),
    (60.0, 30.0),
]

SEGMENT_SIZES = [2.5, 1.25, 0.625]


def segment_distance(p1, q1, p2, q2):
    """Exact minimum distance between two finite 3D line segments."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2

    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))

    eps = 1e-30

    if a <= eps and e <= eps:
        return float(np.linalg.norm(p1 - p2))

    if a <= eps:
        s = 0.0
        t = np.clip(f / e, 0.0, 1.0)
    else:
        c = float(np.dot(d1, r))

        if e <= eps:
            t = 0.0
            s = np.clip(-c / a, 0.0, 1.0)
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b

            if denom > eps:
                s = np.clip(
                    (b * f - c * e) / denom,
                    0.0, 1.0
                )
            else:
                s = 0.0

            t = (b * s + f) / e

            if t < 0.0:
                t = 0.0
                s = np.clip(-c / a, 0.0, 1.0)
            elif t > 1.0:
                t = 1.0
                s = np.clip((b - c) / a, 0.0, 1.0)

    closest1 = p1 + s * d1
    closest2 = p2 + t * d2

    return float(np.linalg.norm(closest1 - closest2))


def element_arm(element):
    if abs(element.ty) >= abs(element.tx):
        return "VERTICAL"
    return "HORIZONTAL"


def audit_case(v, h, segment_size):
    mesh = build_mesh(
        vertical_length_mm=v,
        horizontal_length_mm=h,
        bend_angle_deg=90.0,
        segment_length_mm=segment_size,
        wire_radius_mm=1.0
    )

    points = np.array([
        [node.x_m, node.y_m, node.z_m]
        for node in mesh.nodes
    ]) * 1000.0

    records = []

    for i, first in enumerate(mesh.elements):
        p1 = points[first.start_node]
        q1 = points[first.end_node]

        for j in range(i + 1, len(mesh.elements)):
            second = mesh.elements[j]

            # Exclude elements sharing a node.
            shared = {
                first.start_node, first.end_node
            }.intersection({
                second.start_node, second.end_node
            })

            if shared:
                continue

            p2 = points[second.start_node]
            q2 = points[second.end_node]

            distance = segment_distance(p1, q1, p2, q2)

            arm1 = element_arm(first)
            arm2 = element_arm(second)

            if arm1 == arm2 == "VERTICAL":
                category = "V-V"
            elif arm1 == arm2 == "HORIZONTAL":
                category = "H-H"
            else:
                category = "V-H"

            records.append({
                "i": i,
                "j": j,
                "distance": distance,
                "category": category,
            })

    distances = np.array(
        [r["distance"] for r in records],
        dtype=float
    )

    thresholds = {
        "WIRE RADIUS (1 mm)": 1.0,
        "WIRE DIAMETER (2 mm)": 2.0,
        "MESH SIZE": segment_size,
    }

    print("\n" + "=" * 105)
    print(
        f"GEOMETRY: V={v} mm | H={h} mm | "
        f"MESH={segment_size} mm"
    )
    print(
        f"Nodes={mesh.n_nodes} | Elements={mesh.n_elements} | "
        f"Non-adjacent pairs={len(records)}"
    )

    if len(records) == 0:
        print("No non-adjacent pairs found.")
        return

    print(f"Minimum separation: {distances.min():.9f} mm")
    print(f"Maximum separation: {distances.max():.9f} mm")

    print("\nTHRESHOLD COUNTS")
    for name, threshold in thresholds.items():
        count = int(np.count_nonzero(distances < threshold))
        print(
            f"{name:24s}: {count:8d} pairs "
            f"({100*count/len(records):.4f}%)"
        )

    print("\nPAIR CATEGORY COUNTS")
    for category in ["V-V", "H-H", "V-H"]:
        subset = [
            r for r in records if r["category"] == category
        ]

        if subset:
            d = np.array([r["distance"] for r in subset])
            print(
                f"{category}: total={len(subset):7d} | "
                f"<1mm={np.sum(d < 1.0):7d} | "
                f"<2mm={np.sum(d < 2.0):7d} | "
                f"minimum={d.min():.9f} mm"
            )

    print("\nTEN CLOSEST NON-ADJACENT PAIRS")
    closest = sorted(records, key=lambda r: r["distance"])[:10]

    for r in closest:
        print(
            f"Elements ({r['i']:3d},{r['j']:3d}) | "
            f"Category={r['category']:3s} | "
            f"Distance={r['distance']:.9f} mm"
        )


def main():
    for v, h in CASES:
        for seg in SEGMENT_SIZES:
            audit_case(v, h, seg)

    print("\n" + "=" * 105)
    print("NON-ADJACENT INTERACTION-DISTANCE AUDIT COMPLETE")


if __name__ == "__main__":
    main()
