from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from .model import ContinuousGeometrySurrogate
    from .representation import REPRESENTATION_VERSION
except ImportError:
    from model import ContinuousGeometrySurrogate
    from representation import REPRESENTATION_VERSION


class AntennaDataset(Dataset):
    def __init__(self, arrays: dict, indices: np.ndarray, current_scale: np.ndarray,
                 zin_mean: np.ndarray, zin_scale: np.ndarray):
        self.x = arrays['inputs'][indices].astype(np.float32)
        self.y = arrays['targets'][indices].astype(np.float32)
        self.mask = arrays['masks'][indices].astype(np.float32)
        self.p = arrays['parameters'][indices].astype(np.float32)
        self.f = arrays['frequencies_hz'][indices].astype(np.float32)
        self.z = arrays['impedances_ohm'][indices].astype(np.float32)
        self.current_scale = current_scale.astype(np.float32)
        self.zin_mean = zin_mean.astype(np.float32)
        self.zin_scale = zin_scale.astype(np.float32)

    def __len__(self): return len(self.x)

    def __getitem__(self, i):
        x = self.x[i].copy()
        # Target maps are normalized by training-only channel RMS.
        y = self.y[i] / self.current_scale[:, None, None]
        z = (self.z[i] - self.zin_mean) / self.zin_scale
        return (torch.from_numpy(x), torch.from_numpy(self.p[i]),
                torch.tensor(self.f[i]), torch.from_numpy(y),
                torch.from_numpy(self.mask[i]), torch.from_numpy(z))


def grouped_split(parameters: np.ndarray, seed: int, val_fraction: float):
    # Hold out entire vertical lengths; no samples from a validation V appear in train.
    groups = np.unique(parameters[:, 0])
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n_val = max(1, int(round(len(groups) * val_fraction)))
    val_groups = set(float(x) for x in groups[:n_val])
    val = np.array([float(v) in val_groups for v in parameters[:, 0]])
    return np.flatnonzero(~val), np.flatnonzero(val), sorted(val_groups)


def main():
    p = argparse.ArgumentParser(description='Train continuous geometry-conditioned antenna surrogate.')
    p.add_argument('--dataset', required=True, help='MoM-labelled NPZ with inputs, targets, masks, parameters, frequencies_hz, impedances_ohm')
    p.add_argument('--output', default='continuous_surrogate/checkpoints/continuous_surrogate.pt')
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--patience', type=int, default=35)
    p.add_argument('--val-fraction', type=float, default=0.2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--width', type=int, default=64)
    p.add_argument('--depth', type=int, default=5)
    a = p.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if a.device.startswith('cuda') and not torch.cuda.is_available():
        p.error('CUDA requested but unavailable.')
    dataset_path = Path(a.dataset)
    metadata_path = dataset_path.with_suffix('.json')
    if not metadata_path.is_file():
        p.error(f'Missing dataset metadata sidecar: {metadata_path}')
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    if metadata.get('representation_version') != REPRESENTATION_VERSION:
        p.error(
            'Dataset representation mismatch: '
            f"expected {REPRESENTATION_VERSION!r}, got {metadata.get('representation_version')!r}. "
            'Regenerate the dataset with the corrected XY representation.'
        )

    with np.load(a.dataset, allow_pickle=False) as d:
        required = ('inputs','targets','masks','parameters','frequencies_hz','impedances_ohm')
        missing = [k for k in required if k not in d]
        if missing: p.error(f'Dataset missing arrays: {missing}')
        arrays = {k: d[k].copy() for k in required}
    n = len(arrays['parameters'])
    if arrays['inputs'].shape[0] != n or arrays['targets'].shape[0] != n or arrays['impedances_ohm'].shape != (n,2):
        p.error('Inconsistent dataset array dimensions.')
    if not all(np.isfinite(v).all() for v in arrays.values()): p.error('Dataset contains non-finite values.')
    if arrays['inputs'].shape[1] < 4 or arrays['targets'].shape[1] != 2: p.error('Expected >=4 input channels and 2 current target channels.')

    train_idx, val_idx, val_v = grouped_split(arrays['parameters'], a.seed, a.val_fraction)
    if len(train_idx) == 0 or len(val_idx) == 0: p.error('Grouped train/validation split is empty.')
    # Normalize current targets over conductor pixels only. The old code
    # included the mostly-zero background in the RMS scale, then evaluated
    # loss only on conductor pixels, inflating current loss and unbalancing
    # the joint current/impedance objective.
    train_mask = arrays['masks'][train_idx].astype(np.float64)
    train_targets = arrays['targets'][train_idx].astype(np.float64)
    conductor_count = max(float(train_mask.sum()), 1.0)
    current_scale = np.sqrt(
        (train_targets**2 * train_mask[:, None, :, :]).sum(axis=(0, 2, 3))
        / conductor_count
    ).clip(1e-8).astype(np.float32)
    zin_mean = arrays['impedances_ohm'][train_idx].mean(axis=0)
    zin_scale = arrays['impedances_ohm'][train_idx].std(axis=0).clip(1e-6)

    train_ds = AntennaDataset(arrays, train_idx, current_scale, zin_mean, zin_scale)
    val_ds = AntennaDataset(arrays, val_idx, current_scale, zin_mean, zin_scale)
    train_loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=a.batch_size, shuffle=False, num_workers=0)
    device = torch.device(a.device)
    model = ContinuousGeometrySurrogate(a.width, a.depth).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
    best, best_epoch, stale = float('inf'), -1, 0
    history = []
    start = time.time()

    for epoch in range(1, a.epochs + 1):
        model.train(); train_loss = 0.0
        for x, geom, freq, y, mask, z in train_loader:
            x, geom, freq, y, mask, z = [t.to(device) for t in (x,geom,freq,y,mask,z)]
            optimizer.zero_grad(set_to_none=True)
            pred_y, pred_z = model(x, geom, freq)
            # Current loss is restricted to conductor pixels; impedance is normalized.
            current_loss = (((pred_y-y)**2) * mask[:,None]).sum() / (mask.sum().clamp_min(1) * 2)
            zin_loss = F.mse_loss(pred_z, z)
            loss = current_loss + zin_loss
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); train_loss += float(loss.detach()) * len(x)
        train_loss /= len(train_ds)

        model.eval(); val_loss = 0.0; val_cur = 0.0; val_zin = 0.0
        with torch.no_grad():
            for x, geom, freq, y, mask, z in val_loader:
                x, geom, freq, y, mask, z = [t.to(device) for t in (x,geom,freq,y,mask,z)]
                py, pz = model(x, geom, freq)
                cl = (((py-y)**2) * mask[:,None]).sum() / (mask.sum().clamp_min(1) * 2)
                zl = F.mse_loss(pz,z)
                val_cur += float(cl) * len(x); val_zin += float(zl) * len(x)
                val_loss += float(cl+zl) * len(x)
        val_loss /= len(val_ds); val_cur /= len(val_ds); val_zin /= len(val_ds)
        scheduler.step(val_loss)
        history.append({'epoch':epoch,'train_loss':train_loss,'val_loss':val_loss,'val_current_loss':val_cur,'val_impedance_loss':val_zin})
        print(f"epoch {epoch:04d} train={train_loss:.6g} val={val_loss:.6g} current={val_cur:.6g} impedance={val_zin:.6g}", flush=True)
        if val_loss < best:
            best, best_epoch, stale = val_loss, epoch, 0
            out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({'model_state_dict':model.state_dict(),'width':a.width,'depth':a.depth,
                        'representation_version':REPRESENTATION_VERSION,
                        'current_scale_A':current_scale,'impedance_mean_ohm':zin_mean,
                        'impedance_scale_ohm':zin_scale,'train_indices':train_idx,
                        'validation_indices':val_idx,'validation_vertical_lengths_mm':val_v,
                        'training_vertical_range_mm':[float(arrays['parameters'][train_idx,0].min()),float(arrays['parameters'][train_idx,0].max())],
                        'training_horizontal_range_mm':[float(arrays['parameters'][train_idx,1].min()),float(arrays['parameters'][train_idx,1].max())],
                        'training_frequency_range_hz':[float(arrays['frequencies_hz'][train_idx].min()),float(arrays['frequencies_hz'][train_idx].max())],
                        'dataset_path':str(Path(a.dataset).resolve()),'physical_validation':'NOT_ESTABLISHED',
                        'model_type':'continuous_geometry_conditioned_surrogate_v1','grid_size':int(arrays['inputs'].shape[-1])},out)
        else:
            stale += 1
            if stale >= a.patience: break

    report = {'best_epoch':best_epoch,'best_validation_loss':best,'epochs_completed':epoch,
              'train_samples':len(train_idx),'validation_samples':len(val_idx),
              'validation_vertical_lengths_mm':val_v,'training_vertical_range_mm':[float(arrays['parameters'][train_idx,0].min()),float(arrays['parameters'][train_idx,0].max())],
              'training_horizontal_range_mm':[float(arrays['parameters'][train_idx,1].min()),float(arrays['parameters'][train_idx,1].max())],
              'training_frequency_range_hz':[float(arrays['frequencies_hz'][train_idx].min()),float(arrays['frequencies_hz'][train_idx].max())],
              'history':history,'runtime_seconds':time.time()-start,
              'representation_version':REPRESENTATION_VERSION,
              'dataset_metadata':metadata,
              'warning':'Held-out validation measures surrogate fit to solver-generated labels only. It does not establish physical accuracy or extrapolation reliability.'}
    report_path=Path(a.output).with_suffix('.report.json'); report_path.write_text(json.dumps(report,indent=2))
    print(f'Best checkpoint: {Path(a.output).resolve()}\nReport: {report_path.resolve()}')

if __name__ == '__main__': main()
