from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from .path_current_model import (
        PATH_CURRENT_VERSION, PATH_POINTS, PathCurrentSurrogate, make_path_features,
    )
except ImportError:
    from path_current_model import (
        PATH_CURRENT_VERSION, PATH_POINTS, PathCurrentSurrogate, make_path_features,
    )


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_and_combine(paths: list[Path]) -> dict[str, np.ndarray]:
    keys = ("inputs", "targets", "masks", "parameters", "frequencies_hz", "impedances_ohm")
    parts = {k: [] for k in keys}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Dataset not found: {path}")
        with np.load(path, allow_pickle=False) as z:
            missing = [k for k in keys if k not in z.files]
            if missing:
                raise ValueError(f"{path.name} missing arrays: {missing}")
            current = {k: z[k].copy() for k in keys}
        n = len(current["parameters"])
        expected = {
            "inputs": (n, 4, 96, 96),
            "targets": (n, 2, 96, 96),
            "masks": (n, 96, 96),
            "parameters": (n, 2),
            "frequencies_hz": (n,),
            "impedances_ohm": (n, 2),
        }
        for k, shape in expected.items():
            if current[k].shape != shape:
                raise ValueError(f"{path.name}:{k} expected {shape}, got {current[k].shape}")
            if not np.isfinite(current[k]).all():
                raise ValueError(f"{path.name}:{k} contains NaN or infinity")
        if not np.allclose(current["inputs"][:, 0], current["masks"], atol=1e-6):
            raise ValueError(f"{path.name}: input channel 0 does not match conductor mask")
        if np.any(current["parameters"][:, 0] <= 0) or np.any(current["parameters"][:, 1] < 0):
            raise ValueError(f"{path.name}: invalid geometry values")
        if np.any(current["frequencies_hz"] <= 0):
            raise ValueError(f"{path.name}: non-positive frequencies")
        for k in keys:
            parts[k].append(current[k])
    combined = {k: np.concatenate(v, axis=0) for k, v in parts.items()}
    # Remove exact duplicate (V,H,f) rows deterministically; labels must agree if duplicated.
    params = combined["parameters"]
    freq = combined["frequencies_hz"]
    keys3 = np.column_stack((params, freq))
    _, unique_idx = np.unique(keys3, axis=0, return_index=True)
    unique_idx = np.sort(unique_idx)
    combined = {k: v[unique_idx] for k, v in combined.items()}
    return combined


def sample_path_targets(arrays: dict[str, np.ndarray], n_points: int) -> np.ndarray:
    """Convert XY-v4 raster targets to an ordered arclength sequence.

    Sampling is mask-normalized. The vertical arm is sampled from (0,0) to
    (0,V), then the horizontal arm from (0,V) to (H,V). The same arm-local
    coordinate is used on each side of the bend to reduce cross-arm mixing.
    """
    y = arrays["targets"]
    masks = arrays["masks"]
    params = arrays["parameters"]
    n, _, height, width = y.shape
    out = np.empty((n, 2, n_points), dtype=np.float32)
    u = np.linspace(0.0, 1.0, n_points, dtype=np.float64)

    for i in range(n):
        v, h = map(float, params[i])
        total = v + h
        s = u * total
        vertical = s <= v
        x = np.where(vertical, 0.0, s - v)
        yy = np.where(vertical, s, v)
        pad_x = max(2.0, abs(h) * 0.06)
        pad_y = max(2.0, abs(v) * 0.06)
        xmin, xmax = -pad_x, h + pad_x
        ymin, ymax = -pad_y, v + pad_y
        cols = np.clip((x - xmin) / (xmax - xmin) * (width - 1), 0, width - 1)
        rows = np.clip((ymax - yy) / (ymax - ymin) * (height - 1), 0, height - 1)
        r0 = np.floor(rows).astype(np.int64)
        c0 = np.floor(cols).astype(np.int64)
        r1 = np.minimum(r0 + 1, height - 1)
        c1 = np.minimum(c0 + 1, width - 1)
        ar, ac = rows - r0, cols - c0
        weights = np.stack([
            (1-ar)*(1-ac), (1-ar)*ac, ar*(1-ac), ar*ac
        ], axis=1)
        support = np.stack([
            masks[i, r0, c0], masks[i, r0, c1],
            masks[i, r1, c0], masks[i, r1, c1],
        ], axis=1).astype(np.float64)
        # Exclude pixels clearly belonging to the other arm near the corner.
        # The query's arm is retained; the exact shared bend remains supported.
        row_y = ymax - np.arange(height, dtype=np.float64) / (height - 1) * (ymax - ymin)
        col_x = xmin + np.arange(width, dtype=np.float64) / (width - 1) * (xmax - xmin)
        pix_x = np.stack([col_x[c0], col_x[c1], col_x[c0], col_x[c1]], axis=1)
        pix_y = np.stack([row_y[r0], row_y[r0], row_y[r1], row_y[r1]], axis=1)
        dx = (xmax - xmin) / (width - 1)
        dy = (ymax - ymin) / (height - 1)
        tol = 1.6 * max(dx, dy)
        vertical_support = (np.abs(pix_x) <= tol) & (pix_y >= -tol) & (pix_y <= v + tol)
        horizontal_support = (np.abs(pix_y - v) <= tol) & (pix_x >= -tol) & (pix_x <= h + tol)
        arm_support = np.where(vertical[:, None], vertical_support, horizontal_support)
        support *= arm_support
        effective = weights * support
        denom = effective.sum(axis=1)
        bad = denom <= 1e-10
        if np.any(bad):
            # Fallback to the original mask-normalized local interpolation only
            # for unsupported samples; never fabricate a zero target.
            fallback = weights[bad] * np.stack([
                masks[i, r0[bad], c0[bad]], masks[i, r0[bad], c1[bad]],
                masks[i, r1[bad], c0[bad]], masks[i, r1[bad], c1[bad]],
            ], axis=1)
            fden = fallback.sum(axis=1)
            if np.any(fden <= 1e-10):
                raise ValueError(f"No rasterized conductor support for sample {i} at path indices {np.flatnonzero(bad)[:8].tolist()}")
            effective[bad] = fallback
            denom[bad] = fden
        effective /= denom[:, None]
        for ch in range(2):
            vals = np.stack([
                y[i, ch, r0, c0], y[i, ch, r0, c1],
                y[i, ch, r1, c0], y[i, ch, r1, c1],
            ], axis=1)
            out[i, ch] = np.sum(vals * effective, axis=1)
    if not np.isfinite(out).all():
        raise ValueError("Path target extraction produced non-finite values")
    return out


def grouped_split(parameters: np.ndarray, seed: int, val_fraction: float):
    groups = np.unique(parameters[:, 0])
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n_val = max(1, int(round(len(groups) * val_fraction)))
    val_groups = set(float(x) for x in groups[:n_val])
    val = np.array([float(v) in val_groups for v in parameters[:, 0]])
    return np.flatnonzero(~val), np.flatnonzero(val), sorted(val_groups)


class PathDataset(Dataset):
    def __init__(self, features, targets, indices, scale):
        self.x = torch.from_numpy(features[indices].astype(np.float32))
        self.y = torch.from_numpy((targets[indices] / scale[None, :, None]).astype(np.float32))
    def __len__(self): return len(self.x)
    def __getitem__(self, i): return self.x[i], self.y[i]


def main():
    ap = argparse.ArgumentParser(description="Train path-ordered complex-current surrogate from XY-v4 MoM datasets.")
    ap.add_argument("--dataset", action="append", required=True, help="XY-v4 NPZ; repeat to combine datasets.")
    ap.add_argument("--output", default="continuous_surrogate/checkpoints/continuous_path_current_v1.pt")
    ap.add_argument("--epochs", type=int, default=220)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=35)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    paths = [Path(x).resolve() for x in a.dataset]
    arrays = load_and_combine(paths)
    n = len(arrays["parameters"])
    print(f"Loaded {n} unique samples from {len(paths)} datasets")
    print("V range:", arrays["parameters"][:, 0].min(), arrays["parameters"][:, 0].max())
    print("H range:", arrays["parameters"][:, 1].min(), arrays["parameters"][:, 1].max())
    print("f range GHz:", arrays["frequencies_hz"].min()/1e9, arrays["frequencies_hz"].max()/1e9)

    train_idx, val_idx, val_v = grouped_split(arrays["parameters"], a.seed, a.val_fraction)
    features = np.concatenate([
        make_features_row(arrays["parameters"][i], arrays["frequencies_hz"][i])
        for i in range(n)
    ], axis=0)
    targets = sample_path_targets(arrays, PATH_POINTS)
    train_targets = targets[train_idx].astype(np.float64)
    scale = np.sqrt(np.mean(train_targets ** 2, axis=(0, 2))).clip(1e-8).astype(np.float32)

    train_ds = PathDataset(features, targets, train_idx, scale)
    val_ds = PathDataset(features, targets, val_idx, scale)
    train_loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=a.batch_size, shuffle=False, num_workers=0)
    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    model = PathCurrentSurrogate(a.width, a.depth).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=8)
    best, best_epoch, stale = float("inf"), -1, 0
    history = []
    start = time.time()
    out = Path(a.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, a.epochs + 1):
        model.train(); total = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            value_loss = F.mse_loss(pred, yb)
            # Match the target's along-path first derivative; this discourages
            # numerical spikes without smoothing away real MoM variations.
            grad_loss = F.mse_loss(pred[:, :, 1:] - pred[:, :, :-1],
                                   yb[:, :, 1:] - yb[:, :, :-1])
            loss = value_loss + 0.10 * grad_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(xb)
        train_loss = total / len(train_ds)

        model.eval(); vtotal = 0.0; vvalue = 0.0; vgrad = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                vl = F.mse_loss(pred, yb)
                gl = F.mse_loss(pred[:, :, 1:] - pred[:, :, :-1],
                                yb[:, :, 1:] - yb[:, :, :-1])
                vvalue += float(vl) * len(xb)
                vgrad += float(gl) * len(xb)
                vtotal += float(vl + 0.10 * gl) * len(xb)
        val_value = vvalue / len(val_ds)
        val_grad = vgrad / len(val_ds)
        val_loss = vtotal / len(val_ds)
        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_objective": val_loss, "val_value_loss": val_value,
                        "val_gradient_loss": val_grad})
        print(f"epoch {epoch:03d} train={train_loss:.6g} val={val_loss:.6g} "
              f"value={val_value:.6g} grad={val_grad:.6g}", flush=True)

        if val_loss < best:
            best, best_epoch, stale = val_loss, epoch, 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_type": PATH_CURRENT_VERSION,
                "path_current_version": PATH_CURRENT_VERSION,
                "width": a.width, "depth": a.depth,
                "path_points": PATH_POINTS,
                "current_scale_A": scale,
                "train_indices": train_idx,
                "validation_indices": val_idx,
                "validation_vertical_lengths_mm": val_v,
                "training_vertical_range_mm": [float(arrays["parameters"][train_idx, 0].min()), float(arrays["parameters"][train_idx, 0].max())],
                "training_horizontal_range_mm": [float(arrays["parameters"][train_idx, 1].min()), float(arrays["parameters"][train_idx, 1].max())],
                "training_frequency_range_hz": [float(arrays["frequencies_hz"][train_idx].min()), float(arrays["frequencies_hz"][train_idx].max())],
                "dataset_paths": [str(p) for p in paths],
                "dataset_sha256": [sha256(p) for p in paths],
                "physical_validation": "NOT_ESTABLISHED",
                "target_source": "XY-v4 raster targets sampled along ordered L-shaped arclength; raster collision limitations remain",
                "history": history,
            }, out)
        else:
            stale += 1
            if stale >= a.patience:
                break

    # Reload the best checkpoint and report validation errors in physical mA.
    best_ckpt = torch.load(out, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.to(device).eval()
    val_pred_parts = []
    val_true_parts = []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device)
            val_pred_parts.append(model(xb).cpu().numpy())
            val_true_parts.append(yb.numpy())
    pred_norm = np.concatenate(val_pred_parts, axis=0)
    true_norm = np.concatenate(val_true_parts, axis=0)
    pred_phys = pred_norm * scale[None, :, None]
    true_phys = true_norm * scale[None, :, None]
    real_err_mae = float(np.mean(np.abs(pred_phys[:, 0] - true_phys[:, 0])) * 1000.0)
    imag_err_mae = float(np.mean(np.abs(pred_phys[:, 1] - true_phys[:, 1])) * 1000.0)
    pred_mag = np.sqrt(np.sum(pred_phys ** 2, axis=1))
    true_mag = np.sqrt(np.sum(true_phys ** 2, axis=1))
    mag_err_mae = float(np.mean(np.abs(pred_mag - true_mag)) * 1000.0)

    report = {
        "status": "EXPERIMENTAL_PATH_CURRENT_SURROGATE",
        "physical_validation": "NOT_ESTABLISHED",
        "model_type": PATH_CURRENT_VERSION,
        "samples": n, "train_samples": len(train_idx), "validation_samples": len(val_idx),
        "best_epoch": best_epoch, "best_validation_objective": best,
        "validation_value_loss_normalized": val_value,
        "validation_gradient_loss_normalized": val_grad,
        "validation_real_current_mae_mA": real_err_mae,
        "validation_imag_current_mae_mA": imag_err_mae,
        "validation_magnitude_mae_mA": mag_err_mae,
        "current_scale_A": scale.tolist(),
        "validation_vertical_lengths_mm": val_v,
        "training_vertical_range_mm": [float(arrays["parameters"][train_idx, 0].min()), float(arrays["parameters"][train_idx, 0].max())],
        "training_horizontal_range_mm": [float(arrays["parameters"][train_idx, 1].min()), float(arrays["parameters"][train_idx, 1].max())],
        "training_frequency_range_hz": [float(arrays["frequencies_hz"][train_idx].min()), float(arrays["frequencies_hz"][train_idx].max())],
        "dataset_paths": [str(p) for p in paths],
        "dataset_sha256": [sha256(p) for p in paths],
        "history": history,
        "elapsed_seconds": time.time() - start,
        "warning": "Validation measures agreement with experimental solver-generated raster labels, not independent physical accuracy. Raster collisions in the source representation are not fully reversible. The path model avoids a 2D output raster at inference, but its training labels were sampled from XY-v4 rasters.",
    }
    report_path = out.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Best checkpoint: {out}\nReport: {report_path}")


def make_features_row(parameters, frequency_hz):
    v, h = map(float, parameters)
    return make_path_features(v, h, float(frequency_hz), PATH_POINTS)


if __name__ == "__main__":
    main()
