from __future__ import annotations

import numpy as np

# Increment whenever the spatial mapping or target rasterization changes.
REPRESENTATION_VERSION = "xy_vertical_y_horizontal_x_v4"


def _resolve_planar_axes(node_xyz_mm: np.ndarray, vertical_mm: float, horizontal_mm: float):
    """Resolve the solver's planar axes from the requested physical arm spans.

    The current thin-wire mesh is in the XY plane: its vertical arm is +Y and
    its horizontal arm is +X. Z is the out-of-plane coordinate and must not be
    used as the vertical coordinate. Axis selection is based on matching the
    measured coordinate spans to the requested V/H dimensions, so swapped XY
    conventions can also be handled safely.
    """
    spans = np.ptp(node_xyz_mm[:, :2], axis=0)
    candidates = []
    for horizontal_axis in (0, 1):
        vertical_axis = 1 - horizontal_axis
        err = abs(float(spans[horizontal_axis]) - float(horizontal_mm)) + abs(
            float(spans[vertical_axis]) - float(vertical_mm)
        )
        candidates.append((err, horizontal_axis, vertical_axis))
    _, horizontal_axis, vertical_axis = min(candidates)
    tolerance = max(1e-5, 1e-4 * max(abs(vertical_mm), abs(horizontal_mm), 1.0))
    if abs(float(spans[horizontal_axis]) - float(horizontal_mm)) > tolerance:
        raise ValueError(
            f"Mesh horizontal span {spans[horizontal_axis]:.6g} mm does not match requested H={horizontal_mm:.6g} mm."
        )
    if abs(float(spans[vertical_axis]) - float(vertical_mm)) > tolerance:
        raise ValueError(
            f"Mesh vertical span {spans[vertical_axis]:.6g} mm does not match requested V={vertical_mm:.6g} mm."
        )
    if np.ptp(node_xyz_mm[:, 2]) > tolerance:
        raise ValueError("This 2D CNO representation supports planar XY meshes only; Z variation was detected.")
    return horizontal_axis, vertical_axis


def geometry_channels_and_targets(vertical_mm, horizontal_mm, node_xyz_mm,
                                  nodal_current_a=None, grid_size=96,
                                  padding_fraction=0.06):
    """Rasterize the XY-plane bent monopole into a 4-channel CNO input.

    Input channels: conductor mask, feed mask, normalized horizontal X-like
    coordinate, normalized vertical Y-like coordinate. Targets: real and
    imaginary nodal current (A). The solver's vertical arm is +Y and horizontal
    arm is +X; Z is out of plane and intentionally excluded.
    """
    v, h = float(vertical_mm), float(horizontal_mm)
    if not np.isfinite([v, h]).all() or v <= 0 or h < 0:
        raise ValueError("V must be finite and positive; H must be finite and non-negative.")
    xyz = np.asarray(node_xyz_mm, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2 or not np.isfinite(xyz).all():
        raise ValueError('node_xyz_mm must be a finite (N,3) array.')
    if grid_size < 32:
        raise ValueError('grid_size must be at least 32.')

    horizontal_axis, vertical_axis = _resolve_planar_axes(xyz, v, h)
    xx = xyz[:, horizontal_axis]
    yy = xyz[:, vertical_axis]
    pad_x, pad_y = max(2.0, abs(h)*padding_fraction), max(2.0, abs(v)*padding_fraction)
    xmin, xmax = min(0.0, float(xx.min()))-pad_x, max(h, float(xx.max()))+pad_x
    ymin, ymax = min(0.0, float(yy.min()))-pad_y, max(v, float(yy.max()))+pad_y
    if xmax <= xmin or ymax <= ymin:
        raise ValueError('Invalid geometry bounds.')

    mask = np.zeros((grid_size, grid_size), np.float32)
    feed = np.zeros_like(mask)
    real = np.zeros_like(mask); imag = np.zeros_like(mask)
    accum_r = np.zeros_like(mask, np.float64); accum_i = np.zeros_like(mask, np.float64)
    counts = np.zeros_like(mask, np.float64)
    currents = None
    if nodal_current_a is not None:
        currents = np.asarray(nodal_current_a, np.complex128).reshape(-1)
        if len(currents) != len(xyz):
            raise ValueError(f'{len(currents)} nodal currents for {len(xyz)} mesh nodes.')
        if not np.isfinite(currents.real).all() or not np.isfinite(currents.imag).all():
            raise ValueError('Non-finite MoM current values.')

    def pix(x, y):
        c = int(np.clip(round((x-xmin)/(xmax-xmin)*(grid_size-1)), 0, grid_size-1))
        r = int(np.clip(round((ymax-y)/(ymax-ymin)*(grid_size-1)), 0, grid_size-1))
        return r, c

    # Mesh nodes are ordered along the vertical arm and then the horizontal arm.
    for k in range(len(xyz)-1):
        dx, dy = xx[k+1]-xx[k], yy[k+1]-yy[k]
        span = max(abs(dx)/(xmax-xmin), abs(dy)/(ymax-ymin))*(grid_size-1)
        steps = max(2, int(np.ceil(span*1.5)))
        for t in np.linspace(0, 1, steps+1):
            r, c = pix(xx[k]+t*dx, yy[k]+t*dy)
            mask[r,c] = 1.0
            if currents is not None:
                q = currents[k]*(1-t)+currents[k+1]*t
                accum_r[r,c] += q.real; accum_i[r,c] += q.imag; counts[r,c] += 1

    feed_idx = int(np.argmin(np.linalg.norm(xyz, axis=1)))
    fr, fc = pix(xx[feed_idx], yy[feed_idx]); feed[fr,fc] = 1.0
    valid = counts > 0
    real[valid] = (accum_r[valid]/counts[valid]).astype(np.float32)
    imag[valid] = (accum_i[valid]/counts[valid]).astype(np.float32)
    xc = np.broadcast_to(np.linspace(-1,1,grid_size,dtype=np.float32)[None,:], (grid_size,grid_size))
    yc = np.broadcast_to(np.linspace(-1,1,grid_size,dtype=np.float32)[:,None], (grid_size,grid_size))
    x = np.stack([mask, feed, xc, yc]).astype(np.float32)
    y = np.stack([real, imag]).astype(np.float32)
    bounds = (xmin, xmax, ymin, ymax)
    axes = (horizontal_axis, vertical_axis)
    return x, y, mask, bounds, axes


def sample_map_at_nodes(field_2ch, node_xyz_mm, bounds, axes, conductor_mask=None):
    """Sample scalar complex wire current using mask-normalized bilinear weights.

    The model predicts the scalar current coefficient along the wire (the same
    quantity represented by the MoM nodal coefficients), not a 2-D Cartesian
    current vector. Therefore no tangent-vector projection is applied here.

    ``conductor_mask`` prevents zero-valued background pixels from diluting
    interpolation near the one-pixel-wide rasterized conductor.
    """
    field = np.asarray(field_2ch, dtype=np.float64)
    xyz = np.asarray(node_xyz_mm, dtype=np.float64)

    if field.ndim != 3 or field.shape[0] != 2:
        raise ValueError(f"field_2ch must have shape (2,H,W); got {field.shape}.")
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("node_xyz_mm must be a finite array with shape (N,3).")
    if not np.isfinite(field).all():
        raise ValueError("Predicted current field contains non-finite values.")

    xmin, xmax, ymin, ymax = map(float, bounds)
    horizontal_axis, vertical_axis = map(int, axes)
    if xmax <= xmin or ymax <= ymin:
        raise ValueError("Invalid spatial bounds.")
    if horizontal_axis not in (0, 1) or vertical_axis not in (0, 1) or horizontal_axis == vertical_axis:
        raise ValueError(f"Invalid planar axes: {axes}.")

    if conductor_mask is None:
        mask = np.ones(field.shape[1:], dtype=np.float64)
    else:
        mask = np.asarray(conductor_mask, dtype=np.float64)
        if mask.shape != field.shape[1:]:
            raise ValueError(
                f"Conductor mask shape {mask.shape} does not match field grid {field.shape[1:]} ."
            )
        if not np.isfinite(mask).all():
            raise ValueError("Conductor mask contains non-finite values.")
        mask = np.clip(mask, 0.0, 1.0)

    xx = xyz[:, horizontal_axis]
    yy = xyz[:, vertical_axis]
    cols = np.clip((xx - xmin) / (xmax - xmin) * (field.shape[2] - 1), 0, field.shape[2] - 1)
    rows = np.clip((ymax - yy) / (ymax - ymin) * (field.shape[1] - 1), 0, field.shape[1] - 1)

    out = np.empty(len(xyz), dtype=np.complex128)
    for i, (r, c) in enumerate(zip(rows, cols)):
        r0, c0 = int(np.floor(r)), int(np.floor(c))
        r1 = min(r0 + 1, field.shape[1] - 1)
        c1 = min(c0 + 1, field.shape[2] - 1)
        ar, ac = r - r0, c - c0

        bilinear = np.array([
            (1.0 - ar) * (1.0 - ac),
            (1.0 - ar) * ac,
            ar * (1.0 - ac),
            ar * ac,
        ], dtype=np.float64)
        support = np.array([
            mask[r0, c0], mask[r0, c1], mask[r1, c0], mask[r1, c1]
        ], dtype=np.float64)
        weights = bilinear * support
        weight_sum = float(weights.sum())
        if weight_sum <= 1e-12:
            raise ValueError(
                f"No conductor-mask support around node {i} at ({xx[i]:.6g}, {yy[i]:.6g}) mm. "
                "Check mesh coordinates, raster bounds and conductor mask."
            )
        weights /= weight_sum

        values_real = np.array([
            field[0, r0, c0], field[0, r0, c1],
            field[0, r1, c0], field[0, r1, c1],
        ])
        values_imag = np.array([
            field[1, r0, c0], field[1, r0, c1],
            field[1, r1, c0], field[1, r1, c1],
        ])
        out[i] = np.dot(weights, values_real) + 1j * np.dot(weights, values_imag)

    return out
