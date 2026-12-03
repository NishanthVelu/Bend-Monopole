from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
ROOT=Path(__file__).resolve().parents[1]; PROJECT_ROOT=ROOT; sys.path.insert(0,str(ROOT))
from models.cno import CNO2d

def main():
 p=argparse.ArgumentParser(); p.add_argument('--dataset',default='data/processed/bend_monopole_dataset.npz'); p.add_argument('--checkpoint',default='checkpoints/cno/bend_monopole_cno.pt'); p.add_argument('--index',type=int,default=0); p.add_argument('--out',default='results/predictions/prediction.npz'); a=p.parse_args()
 d=np.load(PROJECT_ROOT/a.dataset); ck=torch.load(PROJECT_ROOT/a.checkpoint,map_location='cpu',weights_only=False)
 model=CNO2d(ck['in_channels'],ck['out_channels'],ck['width'],ck['modes'],ck['depth']); model.load_state_dict(ck['model_state_dict']); model.eval()
 if not 0<=a.index<len(d['inputs']): p.error('index is outside dataset range')
 with torch.no_grad(): pred=model(torch.from_numpy(d['inputs'][a.index:a.index+1])).numpy()[0]
 out=(PROJECT_ROOT/a.out).resolve(); out.parent.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(out,prediction=pred,target=d['targets'][a.index],mask=d['masks'][a.index],parameters=d['parameters'][a.index])
 print(f'Saved {out}; sample index={a.index}; geometry params (vertical,horizontal) mm={d["parameters"][a.index].tolist()}')
 print('Reminder: prediction quality is limited by dataset size and the solver-label validation status.')
if __name__=='__main__': main()
