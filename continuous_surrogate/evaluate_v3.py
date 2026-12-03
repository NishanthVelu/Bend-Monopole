import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))

from continuous_surrogate.model import ContinuousGeometrySurrogate

dataset_path = Path("data/continuous_mom_dataset_xy_v3.npz")
checkpoint_path = Path("continuous_surrogate/checkpoints/continuous_surrogate_xy_v3.pt")

if not dataset_path.exists():
    raise FileNotFoundError(dataset_path)
if not checkpoint_path.exists():
    raise FileNotFoundError(checkpoint_path)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Evaluation device:", device)

ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

with np.load(dataset_path, allow_pickle=False) as d:
    arrays = {k: d[k].copy() for k in (
        "inputs", "targets", "masks", "parameters",
        "frequencies_hz", "impedances_ohm"
    )}

idx = np.asarray(ckpt["validation_indices"], dtype=int)
current_scale = np.asarray(ckpt["current_scale_A"], dtype=np.float32)
zin_mean = np.asarray(ckpt["impedance_mean_ohm"], dtype=np.float32)
zin_scale = np.asarray(ckpt["impedance_scale_ohm"], dtype=np.float32)

model = ContinuousGeometrySurrogate(
    int(ckpt["width"]), int(ckpt["depth"])
).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

current_errors = []
current_reference = []
zin_errors = []
zin_relative_errors = []
real_errors = []
imag_errors = []

batch_size = 8

with torch.no_grad():
    for start in range(0, len(idx), batch_size):
        ids = idx[start:start + batch_size]

        x = torch.from_numpy(arrays["inputs"][ids].astype(np.float32)).to(device)
        geom = torch.from_numpy(arrays["parameters"][ids].astype(np.float32)).to(device)
        freq = torch.from_numpy(arrays["frequencies_hz"][ids].astype(np.float32)).to(device)

        pred_y, pred_z = model(x, geom, freq)

        pred_y = pred_y.cpu().numpy() * current_scale[None, :, None, None]
        pred_z = pred_z.cpu().numpy() * zin_scale + zin_mean

        true_y = arrays["targets"][ids]
        mask = arrays["masks"][ids].astype(bool)

        for j in range(len(ids)):
            valid = mask[j]
            if valid.any():
                diff = np.abs(pred_y[j] - true_y[j])[:, valid]
                ref = np.abs(true_y[j])[:, valid]
                current_errors.append(float(diff.mean()))
                current_reference.append(float(ref.mean()))

            z_true = arrays["impedances_ohm"][ids[j]]
            z_pred = pred_z[j]

            err = float(np.linalg.norm(z_pred - z_true))
            ref_mag = float(np.linalg.norm(z_true))
            zin_errors.append(err)
            zin_relative_errors.append(100.0 * err / max(ref_mag, 1e-12))
            real_errors.append(float(abs(z_pred[0] - z_true[0])))
            imag_errors.append(float(abs(z_pred[1] - z_true[1])))

def report(name, values, unit):
    a = np.asarray(values)
    print(f"{name}: mean={a.mean():.6g} {unit}, "
          f"median={np.median(a):.6g} {unit}, "
          f"p95={np.percentile(a, 95):.6g} {unit}, "
          f"max={a.max():.6g} {unit}")

print("\n===== V3 HELD-OUT VALIDATION =====")
print("Validation samples:", len(idx))
print("Validation vertical groups:", len(ckpt["validation_vertical_lengths_mm"]))

report("Current-profile MAE", np.array(current_errors) * 1000, "mA")
report("Mean MoM current magnitude", np.array(current_reference) * 1000, "mA")
report("Impedance complex-vector error", zin_errors, "ohm")
report("Impedance relative error", zin_relative_errors, "%")
report("Resistance absolute error", real_errors, "ohm")
report("Reactance absolute error", imag_errors, "ohm")

print("\nEvaluation completed. Original checkpoint was not modified.")
