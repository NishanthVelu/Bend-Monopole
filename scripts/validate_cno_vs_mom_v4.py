from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
ROOT = Path.cwd()
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from continuous_surrogate.predict import ContinuousCNOPredictor
from inference.on_demand_mom import solve_user_geometry

def parse_case(value: str):
    parts = [float(x.strip()) for x in value.split(',')]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError('Case must be V_mm,H_mm,F_GHz')
    return parts

def main():
    ap = argparse.ArgumentParser(description='Compare continuous CNO against direct MoM for identical geometries.')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--case', action='append', type=parse_case,
                    help='Repeat as --case V_mm,H_mm,F_GHz. Use at least 5 distinct in-envelope cases.')
    a = ap.parse_args()
    cases = a.case or [[80,20,1.0],[110,40,1.5],[140,60,2.0],[60,80,0.8],[170,10,2.5]]
    predictor = ContinuousCNOPredictor(a.checkpoint)
    rows = []
    for i, (v, h, fg) in enumerate(cases, 1):
        f = fg * 1e9
        mom = solve_user_geometry(v, h, f, wire_radius_mm=1.0,
                                  quadrature_order=8, include_pec_image=False)
        cno = predictor.predict(v, h, f, mom.node_xyz_mm)
        zm = complex(mom.impedance_ohm)
        zc = complex(cno['impedance_ohm'])
        im = np.asarray(mom.current_a, dtype=np.complex128)
        ic = np.asarray(cno['current_a'], dtype=np.complex128)
        if len(im) != len(ic):
            raise RuntimeError(f'Case {i}: current profile lengths differ ({len(im)} vs {len(ic)}).')
        z_abs = abs(zc-zm)
        z_rel = 100*z_abs/max(abs(zm), 1e-12)
        cur_mae = float(np.mean(np.abs(ic-im)))
        cur_rel = 100*cur_mae/max(float(np.mean(np.abs(im))), 1e-12)
        row = {'case':i,'V_mm':v,'H_mm':h,'frequency_GHz':fg,
               'Z_MoM_real_ohm':zm.real,'Z_MoM_imag_ohm':zm.imag,
               'Z_CNO_real_ohm':zc.real,'Z_CNO_imag_ohm':zc.imag,
               'impedance_abs_error_ohm':z_abs,'impedance_relative_error_percent':z_rel,
               'current_MAE_A':cur_mae,'current_MAE_mA':cur_mae*1000,
               'current_relative_error_percent':cur_rel,
               'condition_number':float(mom.condition_number),
               'mesh_elements':int(mom.n_elements),
               'out_of_training_envelope':bool(cno['out_of_training_envelope'])}
        rows.append(row)
        print(json.dumps(row, indent=2))
    summary = {
        'cases':len(rows),
        'mean_impedance_relative_error_percent':float(np.mean([r['impedance_relative_error_percent'] for r in rows])),
        'median_impedance_relative_error_percent':float(np.median([r['impedance_relative_error_percent'] for r in rows])),
        'mean_current_MAE_mA':float(np.mean([r['current_MAE_mA'] for r in rows])),
        'mean_current_relative_error_percent':float(np.mean([r['current_relative_error_percent'] for r in rows])),
        'all_cases_in_training_envelope':all(not r['out_of_training_envelope'] for r in rows)
    }
    out = Path('results/evaluation/cno_vs_mom_v4_pilot.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'summary':summary,'cases':rows},indent=2),encoding='utf-8')
    print('SUMMARY')
    print(json.dumps(summary,indent=2))
    print(f'Saved: {out.resolve()}')

if __name__ == '__main__':
    main()
