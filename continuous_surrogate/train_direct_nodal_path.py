
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from continuous_surrogate.path_current_model import PathCurrentCNN


def main():
    parser = argparse.ArgumentParser(
        description="Train direct-nodal MoM path-current surrogate."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--output",
        default="continuous_surrogate/checkpoints/direct_nodal_path_v2.pt",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = parser.parse_args()

    # Reproducibility
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    device = torch.device(a.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    # Load dataset
    with np.load(a.dataset, allow_pickle=False) as d:
        required = (
            "features",
            "current_targets_a",
            "parameters_mm",
            "frequencies_hz",
        )
        missing = [key for key in required if key not in d]

        if missing:
            raise ValueError(f"Dataset missing arrays: {missing}")

        x = np.asarray(d["features"], dtype=np.float32)
        y = np.asarray(d["current_targets_a"], dtype=np.float32)
        params = np.asarray(d["parameters_mm"], dtype=np.float32)
        freq = np.asarray(d["frequencies_hz"], dtype=np.float64)

    # Validate dataset
    if x.ndim != 3 or x.shape[1] != 8:
        raise ValueError(
            f"features must have shape (N, 8, L), got {x.shape}"
        )

    if y.shape != (len(x), 2, x.shape[-1]):
        raise ValueError(
            f"current_targets_a must have shape (N, 2, L), got {y.shape}"
        )

    if params.shape != (len(x), 2):
        raise ValueError("parameters_mm must have shape (N, 2).")

    if freq.shape != (len(x),):
        raise ValueError("frequencies_hz must have shape (N,).")

    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Dataset contains non-finite values.")

    # Train/validation split
    rng = np.random.default_rng(a.seed)
    indices = rng.permutation(len(x))

    n_val = max(1, int(round(0.20 * len(x))))
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]

    x_train, x_val = x[train_idx], x[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    # Per-component RMS normalization
    scale = np.sqrt(
        np.mean(y_train ** 2, axis=(0, 2))
    ).clip(1e-8).astype(np.float32)

    y_train_n = y_train / scale[None, :, None]
    y_val_n = y_val / scale[None, :, None]

    train_ds = TensorDataset(
        torch.from_numpy(x_train),
        torch.from_numpy(y_train_n),
    )

    val_x = torch.from_numpy(x_val).to(device)
    val_y = torch.from_numpy(y_val_n).to(device)

    loader = DataLoader(
        train_ds,
        batch_size=a.batch_size,
        shuffle=True,
        drop_last=False,
    )

    # Model and optimizer
    model = PathCurrentCNN().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=a.lr,
        weight_decay=1e-5,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=10,
    )

    best = float("inf")
    best_epoch = 0
    stale = 0
    history = []

    overall_start = time.time()

    output_path = Path(a.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("\nStarting direct-nodal path-current training")
    print(f"Dataset: {Path(a.dataset).resolve()}")
    print(f"Samples: {len(x)}")
    print(f"Training samples: {len(train_idx)}")
    print(f"Validation samples: {len(val_idx)}")
    print(f"Device: {device}")
    print(f"Epochs: {a.epochs}")
    print("-" * 75)

    # Training loop
    for epoch in range(1, a.epochs + 1):
        epoch_start = time.time()

        model.train()
        losses = []

        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            pred = model(xb)

            value_loss = nn.functional.smooth_l1_loss(
                pred,
                yb,
                beta=0.15,
            )

            # Derivative supervision for current-profile shape
            dp = pred[..., 1:] - pred[..., :-1]
            dy = yb[..., 1:] - yb[..., :-1]

            grad_loss = nn.functional.smooth_l1_loss(
                dp,
                dy,
                beta=0.10,
            )

            loss = value_loss + 0.15 * grad_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        # Validation
        model.eval()

        with torch.no_grad():
            pv = model(val_x)

            val_value = nn.functional.smooth_l1_loss(
                pv,
                val_y,
                beta=0.15,
            )

            val_grad = nn.functional.smooth_l1_loss(
                pv[..., 1:] - pv[..., :-1],
                val_y[..., 1:] - val_y[..., :-1],
                beta=0.10,
            )

            val_obj = float(
                (val_value + 0.15 * val_grad).cpu()
            )

        scheduler.step(val_obj)

        epoch_elapsed = time.time() - epoch_start
        total_elapsed = time.time() - overall_start

        average_epoch_time = total_elapsed / epoch
        remaining_epochs = a.epochs - epoch
        eta_seconds = average_epoch_time * remaining_epochs

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_objective": val_obj,
            "val_value_loss": float(val_value.cpu()),
            "val_gradient_loss": float(val_grad.cpu()),
            "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_seconds": epoch_elapsed,
            "elapsed_seconds": total_elapsed,
            "eta_seconds": eta_seconds,
        }

        history.append(row)

        print(
            f"Epoch {epoch:03d}/{a.epochs} "
            f"train={row['train_loss']:.5f} "
            f"val={val_obj:.5f} "
            f"time={epoch_elapsed:.1f}s "
            f"elapsed={total_elapsed / 60:.1f}min "
            f"ETA={eta_seconds / 60:.1f}min",
            flush=True,
        )

        # Save best checkpoint
        if val_obj < best - 1e-6:
            best = val_obj
            best_epoch = epoch
            stale = 0

            checkpoint = {
                "model_state": model.state_dict(),
                "model_type": "direct_nodal_arclength_path_cnn_v1",
                "in_channels": 8,
                "width": 96,
                "depth": 6,
                "current_scale_A": scale.tolist(),
                "path_points": int(x.shape[-1]),
                "feature_version": "direct_nodal_path_features_v1",
                "physical_validation": "NOT_ESTABLISHED",
                "dataset_path": str(Path(a.dataset).resolve()),
                "train_indices": train_idx.tolist(),
                "validation_indices": val_idx.tolist(),
                "training_parameter_bounds": {
                    "V_mm": [
                        float(params[train_idx, 0].min()),
                        float(params[train_idx, 0].max()),
                    ],
                    "H_mm": [
                        float(params[train_idx, 1].min()),
                        float(params[train_idx, 1].max()),
                    ],
                    "frequency_hz": [
                        float(freq[train_idx].min()),
                        float(freq[train_idx].max()),
                    ],
                },
            }

            torch.save(checkpoint, output_path)

            print(
                f"  Best checkpoint saved (epoch {best_epoch}).",
                flush=True,
            )

        else:
            stale += 1

            if stale >= a.patience:
                print(
                    f"\nEarly stopping at epoch {epoch}. "
                    f"Best epoch: {best_epoch}.",
                    flush=True,
                )
                break

    # Evaluate best checkpoint
    if not output_path.exists():
        raise RuntimeError("Training did not produce a checkpoint.")

    checkpoint = torch.load(
        output_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    with torch.no_grad():
        pred_a = (
            model(val_x).cpu().numpy()
            * scale[None, :, None]
        )

    truth_a = y_val

    re_mae = float(
        np.mean(np.abs(pred_a[:, 0] - truth_a[:, 0])) * 1e3
    )

    im_mae = float(
        np.mean(np.abs(pred_a[:, 1] - truth_a[:, 1])) * 1e3
    )

    mag_pred = np.hypot(pred_a[:, 0], pred_a[:, 1])
    mag_true = np.hypot(truth_a[:, 0], truth_a[:, 1])

    mag_mae = float(
        np.mean(np.abs(mag_pred - mag_true)) * 1e3
    )

    total_runtime = time.time() - overall_start

    # Training report
    report = {
        "status": "EXPERIMENTAL_DIRECT_NODAL_PATH_SURROGATE",
        "physical_validation": "NOT_ESTABLISHED",
        "model_type": "direct_nodal_arclength_path_cnn_v1",
        "samples": len(x),
        "train_samples": len(train_idx),
        "validation_samples": len(val_idx),
        "best_epoch": best_epoch,
        "best_validation_objective": best,
        "validation_real_current_mae_mA": re_mae,
        "validation_imag_current_mae_mA": im_mae,
        "validation_magnitude_mae_mA": mag_mae,
        "current_scale_A": scale.tolist(),
        "training_bounds": checkpoint["training_parameter_bounds"],
        "history": history,
        "runtime_seconds": total_runtime,
        "dataset_path": str(Path(a.dataset).resolve()),
        "warning": (
            "Validation measures agreement with experimental thin-wire "
            "EFIE solver labels. It does not establish physical accuracy "
            "or mesh convergence."
        ),
    }

    report_path = output_path.with_suffix(".report.json")

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 75)
    print("TRAINING COMPLETED")
    print("=" * 75)
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation objective: {best:.6f}")
    print(f"Real current MAE: {re_mae:.4f} mA")
    print(f"Imaginary current MAE: {im_mae:.4f} mA")
    print(f"Magnitude MAE: {mag_mae:.4f} mA")
    print(f"Total runtime: {total_runtime / 60:.2f} minutes")
    print(f"Checkpoint: {output_path.resolve()}")
    print(f"Report: {report_path.resolve()}")
    print("Physical validation: NOT ESTABLISHED")


if __name__ == "__main__":
    main()
