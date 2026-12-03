#!/usr/bin/env python3
"""Selected-pair independent EFIE kernel/quadrature audit.

Audits local 2x2 Galerkin blocks for direct self/adjacent and PEC-image
self/adjacent interactions at Q32/Q64/Q128. Re-evaluates the mixed-potential
integrals outside the production assembler, while using its documented
quadrature point generators so the test isolates kernel/integrand evaluation
and order sensitivity. It does NOT independently validate the physical
finite-radius model or the PEC boundary formulation.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, sys
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOLVER = ROOT / "physics" / "thin_wire_mpiemom.py"
OUTROOT = ROOT / "experiments" / "frequency_dependent"
EXPECTED = "cb6818e5680b7ec06ec92d0d853c9032f8a75e96408dc7883ca61c4b79cc2701"

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

def rel(a,b):
    return float(np.linalg.norm(a-b)/max(float(np.linalg.norm(b)),np.finfo(float).tiny))

def pair_data(mom, mesh, em, en, q, adjacent):
    if adjacent:
        data=mom._adjacent_pair_quadrature(mesh,em,en,base_order=q)
        xm,wm,bml,bmr,xn,wn,bnl,bnr=data
    else:
        xm,wm,bml,bmr,_=mom.element_quadrature(mesh,em.index,q)
        xn,wn,bnl,bnr,_=mom.element_quadrature(mesh,en.index,q)
    return (xm,wm,bml,bmr,xn,wn,bnl,bnr)

def block(mom, mesh, em, en, q, frequency, image=False):
    adjacent = em.index != en.index and len(
        {em.start_node,em.end_node}.intersection({en.start_node,en.end_node}))==1
    xm,wm,bml,bmr,xn,wn,bnl,bnr=pair_data(mom,mesh,em,en,q,adjacent)
    if image:
        xn=xn.copy()
        xn[:,1]*=-1.0
        tangent_dot=float(-em.tx*en.tx + em.ty*en.ty - em.tz*en.tz)
    else:
        tangent_dot=float(em.tx*en.tx+em.ty*en.ty+em.tz*en.tz)
    delta=xm[:,None,:]-xn[None,:,:]
    R=np.linalg.norm(delta,axis=2)
    if image:
        # Production image path is centerline/unregularized.
        if np.any(R<=0):
            raise FloatingPointError("Image pair quadrature sampled zero distance.")
        Reff=R
    else:
        # Production direct self and adjacent paths use finite-radius distance.
        Reff=np.sqrt(R*R+mesh.radius_m*mesh.radius_m)
    k=mom.wavenumber(frequency)
    G=np.exp(-1j*k*Reff)/(4*np.pi*Reff)
    W=wm[:,None]*wn[None,:]
    obs=((em.start_node,bml),(em.end_node,bmr))
    src=((en.start_node,bnl),(en.end_node,bnr))
    dpm={em.start_node:-1.0/em.length_m,em.end_node:1.0/em.length_m}
    dpn={en.start_node:-1.0/en.length_m,en.end_node:1.0/en.length_m}
    out=np.zeros((2,2),complex)
    for i,(nm,phim) in enumerate(obs):
        for j,(nn,phin) in enumerate(src):
            A=np.sum(W*phim[:,None]*phin[None,:]*tangent_dot*G)
            P=np.sum(W*dpm[nm]*dpn[nn]*G)
            scalar_sign=-1.0 if image else 1.0
            out[i,j]=1j*k*mom.ETA0*A-1j*mom.ETA0/k*scalar_sign*P
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--orders",type=int,nargs="+",default=[32,64,128])
    ap.add_argument("--geometries",choices=["all","H15","H30"],default="all")
    ap.add_argument("--meshes",type=float,nargs="+",default=[0.625,1.25])
    ap.add_argument("--frequency-ghz",type=float,default=1.249)
    args=ap.parse_args()
    if args.orders!=sorted(set(args.orders)) or len(args.orders)<2:
        raise ValueError("Use at least two unique increasing quadrature orders.")
    before=sha(SOLVER)
    if before!=EXPECTED: raise RuntimeError(f"Protected solver hash mismatch: {before}")
    sys.path.insert(0,str(ROOT))
    import physics.thin_wire_mpiemom as mom
    freq=args.frequency_ghz*1e9
    geoms=[(60.,15.),(60.,30.)] if args.geometries=="all" else (
        [(60.,15.)] if args.geometries=="H15" else [(60.,30.)])
    out=OUTROOT/f"selected_self_adjacent_pair_audit_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for v,h in geoms:
      for mh in args.meshes:
        mesh=mom.build_mesh(vertical_length_mm=v,horizontal_length_mm=h,
            bend_angle_deg=90.,segment_length_mm=mh,wire_radius_mm=1.)
        # Identify the first horizontal element; its predecessor is the bend pair.
        horiz=[e.index for e in mesh.elements if abs(e.tx)>0.5]
        if not horiz: raise RuntimeError("Could not identify horizontal arm.")
        bend_right=min(horiz); bend_left=bend_right-1
        pair_specs=[
          ("first_vertical_self",0,0,False),
          ("first_vertical_adjacent",0,1,False),
          ("bend_adjacent",bend_left,bend_right,False),
          ("first_vertical_image_self",0,0,True),
          ("first_vertical_image_adjacent",0,1,True),
          ("bend_image_adjacent",bend_left,bend_right,True),
        ]
        print(f"\nV{v:g}/H{h:g}/M{mh:g}: {len(mesh.elements)} elements",flush=True)
        for label,ei,ej,is_image in pair_specs:
          em,en=mesh.elements[ei],mesh.elements[ej]
          prev=None
          for q in args.orders:
            B=block(mom,mesh,em,en,q,freq,image=is_image)
            row={"vertical_mm":v,"horizontal_mm":h,"mesh_mm":mh,
                 "pair":label,"image":is_image,"q":q,
                 "obs_element":ei,"src_element":ej,
                 "block_frobenius_norm":float(np.linalg.norm(B)),
                 "block_max_abs":float(np.max(np.abs(B))),
                 "block_real_00":float(B[0,0].real),"block_imag_00":float(B[0,0].imag)}
            if prev is not None:
                row["relative_block_change_from_previous_q"]=rel(B,prev)
            else: row["relative_block_change_from_previous_q"]=""
            rows.append(row); prev=B
            print(f"  {label:32s} Q{q:<3d} ||B||F={row['block_frobenius_norm']:.6e} "
                  f"delta={row['relative_block_change_from_previous_q']}",flush=True)
    after=sha(SOLVER)
    if after!=before: raise RuntimeError("Protected solver changed during audit.")
    with (out/"pair_block_results.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # Compact summary: final refinement step for each selected pair.
    summaries=[]
    keys=sorted({(r["vertical_mm"],r["horizontal_mm"],r["mesh_mm"],r["pair"]) for r in rows})
    for key in keys:
        rr=[r for r in rows if (r["vertical_mm"],r["horizontal_mm"],r["mesh_mm"],r["pair"])==key]
        summaries.append({"vertical_mm":key[0],"horizontal_mm":key[1],"mesh_mm":key[2],
            "pair":key[3],"first_order":rr[0]["q"],"last_order":rr[-1]["q"],
            "last_step_relative_change":rr[-1]["relative_block_change_from_previous_q"],
            "first_to_last_change_not_recomputed":True})
    integrity={"solver_sha256_before":before,"solver_sha256_after":after,
      "solver_unchanged":before==after,"frequency_hz":freq,"orders":args.orders,
      "meshes_mm":args.meshes,"geometries_mm":geoms,"pair_blocks":len(rows),
      "scope":"independent local block integral evaluation using production quadrature point generators; direct finite-radius and PEC image centerline kernels; not independent physical-model validation"}
    (out/"integrity.json").write_text(json.dumps(integrity,indent=2),encoding="utf-8")
    (out/"summary.json").write_text(json.dumps(summaries,indent=2),encoding="utf-8")
    print(f"\nCOMPLETE: {out}\nSolver unchanged: {before==after}",flush=True)

if __name__=="__main__": main()
