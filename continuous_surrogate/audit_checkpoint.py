from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from .model import ContinuousGeometrySurrogate


def main():
    ap=argparse.ArgumentParser(description='Audit a continuous CNO checkpoint on its stored held-out indices.')
    ap.add_argument('--dataset',default='data/continuous_mom_dataset_xy_v2_180.npz')
    ap.add_argument('--checkpoint',default='continuous_surrogate/checkpoints/continuous_surrogate_xy_v2.pt')
    ap.add_argument('--output',default='continuous_surrogate/checkpoints/continuous_surrogate_xy_v2.validation_audit.json')
    a=ap.parse_args()
    d=np.load(a.dataset,allow_pickle=False)
    c=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    idx=np.asarray(c['validation_indices'],dtype=int)
    if len(idx)==0: raise SystemExit('Checkpoint has no stored validation indices.')
    if idx.max()>=len(d['parameters']): raise SystemExit('Checkpoint validation indices exceed dataset length.')
    model=ContinuousGeometrySurrogate(int(c['width']),int(c['depth']))
    model.load_state_dict(c['model_state_dict']); model.eval()
    with torch.inference_mode():
        py,pz=model(torch.from_numpy(d['inputs'][idx].astype(np.float32)),
                    torch.from_numpy(d['parameters'][idx].astype(np.float32)),
                    torch.from_numpy(d['frequencies_hz'][idx].astype(np.float32)))
    py=py.numpy(); pz=pz.numpy()
    current_scale=np.asarray(c['current_scale_A'],np.float32)
    zin_mean=np.asarray(c['impedance_mean_ohm'],np.float32)
    zin_scale=np.asarray(c['impedance_scale_ohm'],np.float32)
    pred_current=py*current_scale[None,:,None,None]
    true_current=d['targets'][idx]
    masks=d['masks'][idx]
    valid=max(float(masks.sum()),1.0)
    complex_abs=np.sqrt((pred_current[:,0]-true_current[:,0])**2+(pred_current[:,1]-true_current[:,1])**2)
    current_pixel_mae_a=float((complex_abs*masks).sum()/valid)
    pred_z= pz*zin_scale[None,:]+zin_mean[None,:]
    true_z=d['impedances_ohm'][idx]
    z_pred=pred_z[:,0]+1j*pred_z[:,1]
    z_true=true_z[:,0]+1j*true_z[:,1]
    z_abs=np.abs(z_pred-z_true)
    z_rel=100*z_abs/np.maximum(np.abs(z_true),1e-9)
    report={
      'audit_type':'stored_checkpoint_heldout_validation',
      'checkpoint':str(Path(a.checkpoint)), 'dataset':str(Path(a.dataset)),
      'dataset_samples':int(len(d['parameters'])),
      'training_samples_from_checkpoint':int(len(c.get('train_indices',[]))),
      'validation_samples_from_checkpoint':int(len(idx)),
      'representation_version':c.get('representation_version'),
      'training_vertical_range_mm':list(map(float,c['training_vertical_range_mm'])),
      'training_horizontal_range_mm':list(map(float,c['training_horizontal_range_mm'])),
      'training_frequency_range_hz':list(map(float,c['training_frequency_range_hz'])),
      'validation_current_complex_pixel_mae_mA':current_pixel_mae_a*1000,
      'validation_impedance_mae_ohm':float(z_abs.mean()),
      'validation_impedance_median_relative_error_percent':float(np.median(z_rel)),
      'validation_impedance_mean_relative_error_percent':float(np.mean(z_rel)),
      'validation_impedance_max_relative_error_percent':float(np.max(z_rel)),
      'validation_target_impedance_std_ohm':[float(x) for x in true_z.std(axis=0)],
      'validation_predicted_impedance_std_ohm':[float(x) for x in pred_z.std(axis=0)],
      'negative_resistance_samples_total':int(np.sum(d['impedances_ohm'][:,0]<0)),
      'warning':'Large held-out errors mean this checkpoint is not a reliable predictor yet. Numerical MoM labels are experimental and do not establish physical accuracy.'
    }
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    print(f'Wrote {out.resolve()}')
if __name__=='__main__': main()
