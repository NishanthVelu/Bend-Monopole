from __future__ import annotations
"""Read-only signed global-matrix contribution audit for the bent-monopole EFIE.

Reconstructs the production Galerkin matrix as four global complex matrices:
  direct vector, direct scalar, PEC-image vector, PEC-image scalar.
Reports global Frobenius norms, signed complex sums, cancellation ratios,
category matrices, and diagnostic current/port-impedance sensitivity when
one component is omitted. Does not modify the production solver or kernels.

Omission experiments are mathematical diagnostics only. They are NOT
physically valid alternative EFIE formulations and must not be used as models.
"""
from pathlib import Path
import sys, hashlib, json, csv, traceback
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from physics.thin_wire_mpiemom import (
    ETA0, _adjacent_pair_quadrature, _is_adjacent, assemble_galerkin_matrix,
    build_mesh, element_quadrature, green_regularized, wavenumber, solve_mom,
)

CASES = [(60.0, 15.0), (60.0, 30.0)]
MESHES_MM = [2.5, 1.25, 0.625]
Q = 16
RADIUS_MM = 1.0
PEC_SETTINGS = [False, True]
IMAGE_SCALAR_SIGN = -1.0
COMPONENTS = ["direct_vector", "direct_scalar", "image_vector", "image_scalar"]


def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()

def add_local_block(M, obs_nodes, src_nodes, B, node_to_col):
    # Production EFIE excludes the open-end node from the unknown vector.
    # Retain only local basis functions whose global node has an unknown column.
    oi=[i for i,node in enumerate(obs_nodes) if node in node_to_col]
    sj=[j for j,node in enumerate(src_nodes) if node in node_to_col]
    if oi and sj:
        rows=[node_to_col[obs_nodes[i]] for i in oi]
        cols=[node_to_col[src_nodes[j]] for j in sj]
        M[np.ix_(rows,cols)] += B[np.ix_(oi,sj)]

def local_blocks(mesh, em, en, freq, image_on):
    self_pair = em.index == en.index
    adjacent = _is_adjacent(em,en)
    if adjacent:
        xo,wo,bo0,bo1,xs,ws,bs0,bs1 = _adjacent_pair_quadrature(mesh,em,en,base_order=Q)
        so=ss=None
    else:
        xo,wo,bo0,bo1,so = element_quadrature(mesh,em.index,Q)
        xs,ws,bs0,bs1,ss = element_quadrature(mesh,en.index,Q)
    delta=xo[:,None,:]-xs[None,:,:]
    R=np.linalg.norm(delta,axis=2)
    if self_pair: Rk=np.sqrt((so[:,None]-ss[None,:])**2+mesh.radius_m**2)
    elif adjacent: Rk=np.sqrt(R**2+mesh.radius_m**2)
    else: Rk=R
    G=green_regularized(Rk,frequency_hz=freq,radius_m=mesh.radius_m)
    W=wo[:,None]*ws[None,:]
    ob=np.column_stack((bo0,bo1)); sb=np.column_stack((bs0,bs1))
    do=np.array([-1/em.length_m,1/em.length_m]); ds=np.array([-1/en.length_m,1/en.length_m])
    tm=np.array([em.tx,em.ty,em.tz]); tn=np.array([en.tx,en.ty,en.tz])
    k=wavenumber(freq); eta=ETA0
    out={x:np.zeros((2,2),complex) for x in COMPONENTS}
    for i in range(2):
        for j in range(2):
            av=np.sum(W*ob[:,i,None]*sb[None,:,j]*float(tm@tn)*G)
            ph=np.sum(W*do[i]*ds[j]*G)
            out['direct_vector'][i,j]=1j*k*eta*av
            out['direct_scalar'][i,j]=-1j*eta/k*ph
    if image_on:
        xsi=xs.copy(); xsi[:,1]*=-1
        Ri=np.linalg.norm(xo[:,None,:]-xsi[None,:,:],axis=2)
        Gi=green_regularized(Ri,frequency_hz=freq,radius_m=mesh.radius_m)
        tdot=float(-tm[0]*tn[0]+tm[1]*tn[1]-tm[2]*tn[2])
        for i in range(2):
            for j in range(2):
                av=np.sum(W*ob[:,i,None]*sb[None,:,j]*tdot*Gi)
                ph=np.sum(W*do[i]*ds[j]*Gi)
                out['image_vector'][i,j]=1j*k*eta*av
                out['image_scalar'][i,j]=-1j*eta/k*IMAGE_SCALAR_SIGN*ph
    return out

def matrix_stats(M):
    norm=float(np.linalg.norm(M,'fro'))
    signed=complex(np.sum(M))
    abs_sum=float(np.sum(np.abs(M)))
    return {
      'frobenius_norm':norm,'signed_real_sum':float(signed.real),'signed_imag_sum':float(signed.imag),
      'signed_sum_magnitude':float(abs(signed)),'entrywise_abs_sum':abs_sum,
      'cancellation_ratio':float(abs(signed)/abs_sum) if abs_sum else 0.0,
      'max_entry_magnitude':float(np.max(np.abs(M))) if M.size else 0.0,
    }

def rel(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),np.finfo(float).tiny))

def run_case(v,h,mesh_step,pec):
    freq=299_792_458.0/(4*v*1e-3)
    mesh=build_mesh(vertical_length_mm=v,horizontal_length_mm=h,bend_angle_deg=90.0,
                    segment_length_mm=mesh_step,wire_radius_mm=RADIUS_MM)
    # The open-end node is an index, not a matrix dimension. Obtain the
    # authoritative unknown count from the production assembly itself.
    production=assemble_galerkin_matrix(mesh,frequency_hz=freq,quadrature_order=Q,
                 include_pec_image=pec,image_scalar_sign=IMAGE_SCALAR_SIGN)
    n=production.shape[0]
    if production.shape[0] != production.shape[1]:
      raise RuntimeError(f'Production matrix is not square: {production.shape}')
    unknown_nodes=list(range(mesh.open_end_node))
    node_to_col={node:col for col,node in enumerate(unknown_nodes)}
    if len(node_to_col) != n:
      raise RuntimeError(f'Unknown-node map has {len(node_to_col)} entries but production matrix dimension is {n}')
    mats={x:np.zeros((n,n),complex) for x in COMPONENTS}
    cats={c:{x:np.zeros((n,n),complex) for x in COMPONENTS}
          for c in ('self','adjacent','near_nonadjacent','far_nonadjacent')}
    cutoff=2*mesh.radius_m
    # Segment distance is only used for descriptive near/far categorization.
    def xyz(node): return np.array([node.x_m,node.y_m,node.z_m])
    def segdist(a,b,c,d):
        # robust minimum via alternating clamped projections
        u=b-a; v2=d-c; w=a-c; aa=u@u; bb=u@v2; cc=v2@v2; dd=u@w; ee=v2@w
        den=aa*cc-bb*bb
        s=0.0 if den<=1e-30 else np.clip((bb*ee-cc*dd)/den,0,1)
        t=np.clip((bb*s+ee)/cc if cc else 0,0,1)
        s=np.clip((bb*t-dd)/aa if aa else 0,0,1)
        t=np.clip((bb*s+ee)/cc if cc else 0,0,1)
        return float(np.linalg.norm(w+s*u-t*v2))
    for em in mesh.elements:
      for en in mesh.elements:
        if em.index==en.index: cat='self'
        elif _is_adjacent(em,en): cat='adjacent'
        else:
          d=segdist(xyz(mesh.nodes[em.start_node]),xyz(mesh.nodes[em.end_node]),
                    xyz(mesh.nodes[en.start_node]),xyz(mesh.nodes[en.end_node]))
          cat='near_nonadjacent' if d<=cutoff else 'far_nonadjacent'
        B=local_blocks(mesh,em,en,freq,pec)
        oi=[em.start_node,em.end_node]; sj=[en.start_node,en.end_node]
        for name in COMPONENTS:
          add_local_block(mats[name],oi,sj,B[name],node_to_col)
          add_local_block(cats[cat][name],oi,sj,B[name],node_to_col)
    reconstructed=sum(mats.values(),np.zeros((n,n),complex))
    recon=rel(reconstructed,production)
    base=solve_mom(mesh,frequency_hz=freq,quadrature_order=Q,include_pec_image=pec,
                   image_scalar_sign=IMAGE_SCALAR_SIGN)
    I0=np.asarray(base.I).reshape(-1); V=np.asarray(base.V).reshape(-1)
    # Port estimate consistent with the solver's node-0 voltage excitation.
    z0=complex(V[0]/I0[0]) if abs(I0[0])>1e-30 else complex(np.nan,np.nan)
    rows=[]
    for name,M in mats.items():
      st=matrix_stats(M)
      rows.append(dict(vertical_mm=v,horizontal_mm=h,mesh_mm=mesh_step,pec=pec,component=name,**st,
                       fraction_of_production_fro=float(st['frobenius_norm']/max(np.linalg.norm(production,'fro'),1e-300))))
    # Include direct/image combined matrices and cancellation diagnostics.
    for name, M in [('direct_total',mats['direct_vector']+mats['direct_scalar']),
                    ('image_total',mats['image_vector']+mats['image_scalar']),
                    ('complete_reconstructed',reconstructed)]:
      st=matrix_stats(M); rows.append(dict(vertical_mm=v,horizontal_mm=h,mesh_mm=mesh_step,pec=pec,component=name,**st,
                       fraction_of_production_fro=float(st['frobenius_norm']/max(np.linalg.norm(production,'fro'),1e-300))))
    catrows=[]
    for cat, cm in cats.items():
      total=sum(cm.values(),np.zeros((n,n),complex))
      if np.linalg.norm(total,'fro')==0 and not any(np.linalg.norm(x,'fro') for x in cm.values()): continue
      st=matrix_stats(total)
      catrows.append(dict(vertical_mm=v,horizontal_mm=h,mesh_mm=mesh_step,pec=pec,interaction_class=cat,**st))
    omit=[]
    for name in COMPONENTS:
      M=production-mats[name]
      try:
        Ii=np.linalg.solve(M,V)
        currel=rel(Ii,I0)
        zi=complex(V[0]/Ii[0]) if abs(Ii[0])>1e-30 else complex(np.nan,np.nan)
        zrel=float(abs(zi-z0)/max(abs(z0),1e-300)) if np.isfinite(abs(zi)) and np.isfinite(abs(z0)) else float('nan')
        cond=float(np.linalg.cond(M))
        status='solved'
      except Exception as e:
        currel=zrel=cond=float('nan'); zi=complex(np.nan,np.nan); status=f'failed: {type(e).__name__}: {e}'
      omit.append(dict(vertical_mm=v,horizontal_mm=h,mesh_mm=mesh_step,pec=pec,omitted_component=name,
          solve_status=status,current_relative_change=currel,baseline_Z0_real=float(z0.real),baseline_Z0_imag=float(z0.imag),
          omitted_Z0_real=float(zi.real),omitted_Z0_imag=float(zi.imag),impedance_relative_change=zrel,
          omitted_matrix_condition_number=cond))
    summary=dict(vertical_mm=v,horizontal_mm=h,mesh_mm=mesh_step,frequency_GHz=freq/1e9,pec=pec,
       elements=mesh.n_elements,unknowns=n,open_end_node_index=int(mesh.open_end_node),production_matrix_frobenius_norm=float(np.linalg.norm(production,'fro')),
       reconstruction_relative_error=recon,baseline_condition_number=float(np.linalg.cond(production)),
       baseline_Z0_real=float(z0.real),baseline_Z0_imag=float(z0.imag),
       solver_reported_input_impedance_real=(float(base.input_impedance_ohm.real) if base.input_impedance_ohm is not None else None),
       solver_reported_input_impedance_imag=(float(base.input_impedance_ohm.imag) if base.input_impedance_ohm is not None else None))
    for cat,cm in cats.items():
      summary[f'{cat}_total_fro']=float(np.linalg.norm(sum(cm.values(),np.zeros((n,n),complex)),'fro'))
    print(f"V={v:g} H={h:g} mesh={mesh_step:g} PEC={int(pec)} | recon={recon:.3e} | cond={summary['baseline_condition_number']:.3e}")
    print(f"  baseline V0/I0={z0.real:.6g}{z0.imag:+.6g}j ohm")
    for r in rows:
      if r['component'] in COMPONENTS:
        print(f"  {r['component']:18s} ||M||F={r['frobenius_norm']:.5e} signed={r['signed_real_sum']:+.4e}{r['signed_imag_sum']:+.4e}j cancel={r['cancellation_ratio']:.3e}")
    for r in omit:
      print(f"  omit {r['omitted_component']:16s} status={r['solve_status']} dI/I={r['current_relative_change']:.3e} dZ/Z={r['impedance_relative_change']:.3e}")
    return rows,catrows,omit,summary

def write_csv(path,rows):
  if rows:
    with path.open('w',newline='',encoding='utf-8') as f:
      w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
  solver=ROOT/'physics'/'thin_wire_mpiemom.py'; before=sha256(solver)
  print('READ-ONLY SIGNED GLOBAL-MATRIX CONTRIBUTION AUDIT')
  print('Solver SHA256 before:',before);print(f'Q={Q}; cases={len(CASES)*len(MESHES_MM)*len(PEC_SETTINGS)}')
  print('Omission runs are diagnostic only; no solver/kernel edits.')
  comp=[];cats=[];omits=[];summ=[]
  for v,h in CASES:
    for m in MESHES_MM:
      for pec in PEC_SETTINGS:
        a,b,c,d=run_case(v,h,m,pec);comp+=a;cats+=b;omits+=c;summ.append(d)
  after=sha256(solver)
  integrity={'solver_sha256_before':before,'solver_sha256_after':after,'solver_unchanged':before==after,
    'quadrature_order':Q,'cases':len(summ),'component_rows':len(comp),'category_rows':len(cats),
    'omission_rows':len(omits),'near_far_boundary_multiplier_radius':2.0,
    'near_far_boundary_descriptive_only':True,
    'warning':'Omission experiments are not physically valid alternative EFIE models.'}
  out=ROOT/'experiments'/'frequency_dependent'/'signed_matrix_contribution_audit'
  out.mkdir(parents=True,exist_ok=True)
  write_csv(out/'global_component_matrix_metrics.csv',comp)
  write_csv(out/'interaction_category_matrix_metrics.csv',cats)
  write_csv(out/'component_omission_sensitivity.csv',omits)
  write_csv(out/'case_summary.csv',summ)
  (out/'integrity.json').write_text(json.dumps(integrity,indent=2),encoding='utf-8')
  print('\nAUDIT COMPLETE');print(json.dumps(integrity,indent=2));print('Output:',out)
  print('First acceptance gate: every reconstruction_relative_error should be near machine precision.')
  print('This audit is not independent physical validation of the EFIE.')
if __name__=='__main__': main()
