
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from continuous_surrogate.path_current_model import PathCurrentCNN
from continuous_surrogate.generate_direct_nodal_dataset import build_features


class DirectNodalPathPredictor:
    """CPU inference for the dedicated direct-nodal current surrogate."""

    def __init__(self, checkpoint_path, device="cpu"):
        self.path = Path(checkpoint_path)

        if not self.path.is_file():
            raise FileNotFoundError(
                f"Direct-nodal checkpoint not found: {self.path}"
            )

        self.device = torch.device(device)

        if self.device.type != "cpu":
            raise ValueError("This manager application requires CPU inference.")

        ckpt = torch.load(
            self.path,
            map_location="cpu",
            weights_only=False
        )

        if ckpt.get("model_type") != "direct_nodal_arclength_path_cnn_v1":
            raise ValueError("Unexpected direct-nodal checkpoint model type.")

        if ckpt.get("feature_version") != "direct_nodal_path_features_v1":
            raise ValueError("Direct-nodal feature-version mismatch.")

        self.path_points = int(ckpt["path_points"])
        self.scale = np.asarray(
            ckpt["current_scale_A"],
            dtype=np.float32
        )

        self.model = PathCurrentCNN(
            in_channels=int(ckpt.get("in_channels", 8)),
            width=int(ckpt.get("width", 96)),
            depth=int(ckpt.get("depth", 6)),
        ).to(self.device)

        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

        self.physical_validation = ckpt.get(
            "physical_validation",
            "NOT_ESTABLISHED"
        )

        self.bounds = ckpt.get("training_parameter_bounds", {})

        self.training_samples = len(ckpt.get("train_indices", []))
        self.validation_samples = len(
            ckpt.get("validation_indices", [])
        )

    @torch.inference_mode()
    def predict(
        self,
        vertical_length_mm,
        horizontal_length_mm,
        frequency_hz,
        distance_mm,
    ):
        v = float(vertical_length_mm)
        h = float(horizontal_length_mm)
        f = float(frequency_hz)

        distance = np.asarray(distance_mm, dtype=np.float64)

        if not np.isfinite([v, h, f]).all():
            raise ValueError("Geometry and frequency must be finite.")

        if v <= 0 or h < 0 or f <= 0:
            raise ValueError("Invalid geometry or frequency.")

        if (
            distance.ndim != 1
            or len(distance) < 2
            or not np.isfinite(distance).all()
        ):
            raise ValueError(
                "distance_mm must be a finite 1-D array with at least two points."
            )

        if np.any(np.diff(distance) <= 0):
            raise ValueError(
                "MoM node distances must be strictly increasing."
            )

        total = v + h

        if not np.isclose(distance[0], 0.0, atol=1e-5):
            raise ValueError("Current path must start at the feed point.")

        if not np.isclose(distance[-1], total, atol=1e-3):
            raise ValueError(
                "MoM path length does not match V + H. "
                "Direct-nodal alignment is unsafe."
            )

        s_fixed = np.linspace(
            0.0,
            total,
            self.path_points,
            dtype=np.float64
        )

        features = build_features(
            v,
            h,
            f,
            s_fixed,
            self.path_points
        )

        x = torch.from_numpy(
            features[None]
        ).to(self.device)

        prediction = self.model(x).cpu().numpy()[0]

        prediction = prediction * self.scale[:, None]

        real = np.interp(
            distance,
            s_fixed,
            prediction[0]
        )

        imag = np.interp(
            distance,
            s_fixed,
            prediction[1]
        )

        current = real + 1j * imag

        v_bounds = self.bounds.get("V_mm", [-np.inf, np.inf])
        h_bounds = self.bounds.get("H_mm", [-np.inf, np.inf])
        f_bounds = self.bounds.get(
            "frequency_hz",
            [-np.inf, np.inf]
        )

        outside = not (
            v_bounds[0] <= v <= v_bounds[1]
            and h_bounds[0] <= h <= h_bounds[1]
            and f_bounds[0] <= f <= f_bounds[1]
        )

        return {
            "distance_mm": distance.copy(),
            "current_a": current,
            "real_current_a": real,
            "imag_current_a": imag,
            "physical_validation": self.physical_validation,
            "out_of_training_envelope": outside,
        }
