from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from .model import ContinuousGeometrySurrogate
from .representation import geometry_channels_and_targets, sample_map_at_nodes, REPRESENTATION_VERSION

class ContinuousCNOPredictor:
    def __init__(self, checkpoint_path, device=None):
        self.path=Path(checkpoint_path)
        if not self.path.is_file(): raise FileNotFoundError(f'Continuous CNO checkpoint not found: {self.path}')
        self.device = torch.device(device or 'cpu')
        if self.device.type != 'cpu':
            raise ValueError('This manager runtime is CPU-only. Use device="cpu".')
        ckpt=torch.load(self.path,map_location='cpu',weights_only=False)
        if ckpt.get('model_type')!='continuous_geometry_conditioned_surrogate_v1':
            raise ValueError('Checkpoint is not a continuous geometry-conditioned surrogate.')
        if ckpt.get('representation_version') != REPRESENTATION_VERSION:
            raise ValueError(
                f"Checkpoint representation mismatch: expected {REPRESENTATION_VERSION}, "
                f"got {ckpt.get('representation_version')!r}. Retrain with the matching dataset."
            )
        self.model=ContinuousGeometrySurrogate(int(ckpt['width']),int(ckpt['depth']))
        self.model.load_state_dict(ckpt['model_state_dict']); self.model.to(self.device).eval()
        self.current_scale=np.asarray(ckpt['current_scale_A'],np.float32)
        self.zin_mean=np.asarray(ckpt['impedance_mean_ohm'],np.float32)
        self.zin_scale=np.asarray(ckpt['impedance_scale_ohm'],np.float32)
        self.grid_size=int(ckpt.get('grid_size',96))
        self.train_v=tuple(ckpt['training_vertical_range_mm'])
        self.train_h=tuple(ckpt['training_horizontal_range_mm'])
        self.train_f=tuple(ckpt['training_frequency_range_hz'])
        self.dataset_id = ckpt.get('dataset_path', '')
        self.training_samples = len(ckpt.get('train_indices', []))
        self.validation_samples = len(ckpt.get('validation_indices', []))

    @torch.inference_mode()
    def predict(self, vertical_mm, horizontal_mm, frequency_hz, node_xyz_mm):
        # Geometry channels are built from the same MoM mesh coordinates used to
        # sample the reference solution, ensuring node-aligned profile comparison.
        x,_,mask,bounds,axes=geometry_channels_and_targets(
            vertical_mm,horizontal_mm,node_xyz_mm,None,grid_size=self.grid_size)
        params=torch.tensor([[float(vertical_mm),float(horizontal_mm)]],dtype=torch.float32,device=self.device)
        freq=torch.tensor([float(frequency_hz)],dtype=torch.float32,device=self.device)
        xt=torch.from_numpy(x[None]).to(self.device)
        pred_map,pred_z=self.model(xt,params,freq)
        field=pred_map[0].cpu().numpy()*self.current_scale[:,None,None]
        field*=mask[None]
        zin=pred_z[0].cpu().numpy()*self.zin_scale+self.zin_mean
        node_current = sample_map_at_nodes(
            field, node_xyz_mm, bounds, axes, conductor_mask=mask
        )
        v,h,f=float(vertical_mm),float(horizontal_mm),float(frequency_hz)
        outside=not(self.train_v[0]<=v<=self.train_v[1] and self.train_h[0]<=h<=self.train_h[1] and self.train_f[0]<=f<=self.train_f[1])
        return {'current_map_a':field,'current_a':node_current,'impedance_ohm':complex(float(zin[0]),float(zin[1])),
                'out_of_training_envelope':outside,'training_vertical_range_mm':self.train_v,
                'training_horizontal_range_mm': self.train_h,
                'training_frequency_range_hz': self.train_f,
                'training_samples': self.training_samples,
                'validation_samples': self.validation_samples,
                'device': str(self.device)}
