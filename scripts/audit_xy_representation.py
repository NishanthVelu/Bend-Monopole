from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
ROOT = Path.cwd()
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from physics.thin_wire_mpiemom import build_mesh
from continuous_surrogate.representation import (
    REPRESENTATION_VERSION, geometry_channels_and_targets, sample_map_at_nodes
)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v', type=float, default=109.38)
    ap.add_argument('--h', type=float, default=87.58)
    ap.add_argument('--segment-mm', type=float, default=2.5)
    ap.add_argument('--grid', type=int, default=96)
    a = ap.parse_args()
    mesh = build_mesh(vertical_length_mm=a.v, horizontal_length_mm=a.h,
                      bend_angle_deg=90.0, segment_length_mm=a.segment_mm,
                      wire_radius_mm=1.0)
    xyz = np.asarray([[n.x_m, n.y_m, n.z_m] for n in mesh.nodes]) * 1000.0
    x, y, mask, bounds, axes = geometry_channels_and_targets(
        a.v, a.h, xyz, np.ones(len(xyz), dtype=np.complex128), grid_size=a.grid
    )
    rr, cc = np.where(mask > 0.5)
    row_span = int(rr.max() - rr.min())
    col_span = int(cc.max() - cc.min())
    unique_rows, unique_cols = len(np.unique(rr)), len(np.unique(cc))
    sampled = sample_map_at_nodes(y, xyz, bounds, axes)
    print(f'representation_version={REPRESENTATION_VERSION}')
    print(f'axes(horizontal,vertical)={axes}; bounds={bounds}')
    print(f'mask_pixels={len(rr)} unique_rows={unique_rows} unique_cols={unique_cols}')
    print(f'row_span={row_span} col_span={col_span}')
    print(f'geometry_input_shape={x.shape}; target_shape={y.shape}; sampled_nodes={len(sampled)}')
    if row_span < 3 or col_span < 3 or unique_rows < 3 or unique_cols < 3:
        raise SystemExit('FAIL: conductor mask is effectively one-dimensional; expected an L-shaped XY mask.')
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(sampled.real).all() or not np.isfinite(sampled.imag).all():
        raise SystemExit('FAIL: non-finite representation values.')
    print('PASS: both XY arms are represented in 2D and node sampling is finite.')

if __name__ == '__main__':
    main()
