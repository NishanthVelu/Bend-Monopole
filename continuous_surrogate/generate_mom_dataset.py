from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from physics.thin_wire_mpiemom import build_mesh, solve_mom, reconstruct_nodal_currents
from .representation import geometry_channels_and_targets, REPRESENTATION_VERSION


def lhs(n, low, high, rng, log=False):
    u=(np.arange(n)+rng.random(n))/n
    rng.shuffle(u)
    if log:
        return np.exp(np.log(low)+u*(np.log(high)-np.log(low)))
    return low+u*(high-low)

def main():
    ap=argparse.ArgumentParser(description='Generate continuous geometry/frequency MoM-labelled CNO dataset.')
    ap.add_argument('--samples',type=int,default=600)
    ap.add_argument('--v-min',type=float,default=30.0); ap.add_argument('--v-max',type=float,default=180.0)
    ap.add_argument('--h-min',type=float,default=0.0); ap.add_argument('--h-max',type=float,default=100.0)
    ap.add_argument('--f-min-ghz',type=float,default=0.5); ap.add_argument('--f-max-ghz',type=float,default=3.0)
    ap.add_argument('--grid',type=int,default=96); ap.add_argument('--seed',type=int,default=2026)
    ap.add_argument('--quadrature-order',type=int,default=8, choices=[8], help='Must match the Streamlit on-demand solver.')
    ap.add_argument('--max-elements',type=int,default=1200); ap.add_argument('--output',default='data/continuous_mom_dataset.npz')
    ap.add_argument('--log-frequency',action='store_true')
    a=ap.parse_args()
    if a.samples<20: ap.error('--samples must be at least 20 for a useful train/validation split.')
    if not (0<a.v_min<a.v_max and 0<=a.h_min<a.h_max and 0<a.f_min_ghz<a.f_max_ghz): ap.error('Invalid parameter ranges.')
    rng=np.random.default_rng(a.seed)
    vs=lhs(a.samples,a.v_min,a.v_max,rng); hs=lhs(a.samples,a.h_min,a.h_max,rng)
    fs=lhs(a.samples,a.f_min_ghz,a.f_max_ghz,rng,log=a.log_frequency)*1e9
    xs=[]; ys=[]; masks=[]; params=[]; freqs=[]; zs=[]; skipped=[]
    start=time.time()
    for i,(v,h,f) in enumerate(zip(vs,hs,fs),1):
        try:
            wavelength_mm=299792458.0/f*1000.0
            seg=min(2.5,wavelength_mm/20.0)
            estimate=math.ceil(v/seg)+(math.ceil(h/seg) if h>0 else 0)
            if estimate>a.max_elements: raise ValueError(f'estimated elements {estimate} exceeds {a.max_elements}')
            mesh=build_mesh(vertical_length_mm=float(v),horizontal_length_mm=float(h),bend_angle_deg=90.0,
                            segment_length_mm=seg,wire_radius_mm=1.0)
            if mesh.n_elements>a.max_elements: raise ValueError(f'mesh elements {mesh.n_elements} exceeds {a.max_elements}')
            result=solve_mom(mesh,frequency_hz=float(f),voltage_V=1+0j,quadrature_order=a.quadrature_order,
                             include_pec_image=False)
            cur=np.asarray(reconstruct_nodal_currents(result),dtype=np.complex128)
            xyz=np.asarray([[n.x_m,n.y_m,n.z_m] for n in mesh.nodes],dtype=np.float64)*1000.0
            x,y,m,_,_=geometry_channels_and_targets(v,h,xyz,cur,grid_size=a.grid)
            zin=complex(result.input_impedance_ohm)
            if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(zin.real) and np.isfinite(zin.imag)):
                raise ValueError('non-finite solver output')
            xs.append(x); ys.append(y); masks.append(m); params.append([v,h]); freqs.append(f); zs.append([zin.real,zin.imag])
        except Exception as e:
            skipped.append({'sample':i,'V_mm':float(v),'H_mm':float(h),'frequency_hz':float(f),'reason':str(e)})
        if i%10==0 or i==a.samples:
            print(f'{i}/{a.samples} solved={len(xs)} skipped={len(skipped)} elapsed={time.time()-start:.1f}s',flush=True)
    if len(xs)<20: raise RuntimeError(f'Only {len(xs)} valid samples; need at least 20. See skipped sample log.')
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,inputs=np.asarray(xs,np.float32),targets=np.asarray(ys,np.float32),
        masks=np.asarray(masks,np.float32),parameters=np.asarray(params,np.float32),
        frequencies_hz=np.asarray(freqs,np.float32),impedances_ohm=np.asarray(zs,np.float32))
    meta={'dataset_type':'continuous_geometry_frequency_mom_labels','representation_version':REPRESENTATION_VERSION,'samples_requested':a.samples,'samples_written':len(xs),
        'samples_skipped':len(skipped),'vertical_range_mm':[a.v_min,a.v_max],'horizontal_range_mm':[a.h_min,a.h_max],
        'frequency_range_hz':[a.f_min_ghz*1e9,a.f_max_ghz*1e9],'grid_size':a.grid,'wire_radius_mm':1.0,
        'nominal_segment_length_mm':2.5,'quadrature_order':a.quadrature_order,'include_pec_image':False,
        'bend_angle_deg':90,'solver':'physics.thin_wire_mpiemom.build_mesh + solve_mom',
        'target_representation':'real/imaginary nodal current rasterized to 2D centreline mask; input impedance Re/Im',
        'warning':'Experimental solver-generated labels. Numerical execution is not physical validation. Extrapolation outside these generated parameter ranges is not validated.',
        'skipped_samples':skipped}
    out.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    print(f'Wrote {out.resolve()} with {len(xs)} samples; metadata: {out.with_suffix(".json").resolve()}')
if __name__=='__main__': main()
