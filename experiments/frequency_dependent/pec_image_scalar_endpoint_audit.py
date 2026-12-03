from __future__ import annotations
"""
Read-only PEC image scalar endpoint-interaction audit.

Reconstructs the production EFIE matrix from ordered element-pair blocks,
isolates image-scalar interactions involving the feed-adjacent basis support,
and sweeps quadrature order. No production solver source is modified.
"""
from pathlib import Path
import sys, csv, hashlib, json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from physics.thin_wire_mpiemom import (
    ETA0, _adjacent_pair_quadrature, _is_adjacent,
    assemble_galerkin_matrix, build_mesh, element_quadrature,
    green_regularized, wavenumber,
)

CASES = [(60.0, 15.0), (60.0, 30.0)]
MESHES_MM = [2.5, 1.25, 0.625]
QUADRATURE_ORDERS = [16, 32, 64, 128]
WIRE_RADIUS_MM = 1.0
IMAGE_SCALAR_SIGN = -1.0
PEC = True

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def add_block(M, node_to_col, obs_nodes, src_nodes, B):
    for i, ni in enumerate(obs_nodes):
        if ni not in node_to_col: continue
        for j, nj in enumerate(src_nodes):
            if nj in node_to_col:
                M[node_to_col[ni], node_to_col[nj]] += B[i, j]

def segment_distance(p1, q1, p2, q2):
    # Robust closest distance for finite 3-D segments.
    u, v, w = q1-p1, q2-p2, p1-p2
    a, b, c = float(u@u), float(u@v), float(v@v)
    d, e = float(u@w), float(v@w)
    D = a*c-b*b
    eps=1e-30
    if D < eps: sN,sD,tN,tD=0.,1.,e,c
    else: sN,sD,tN,tD=b*e-c*d,D,a*e-b*d,D
    if sN < 0: sN,tN,tD=0.,e,c
    elif sN > sD: sN,tN,tD=sD,e+b,c
    if tN < 0:
        tN=0.
        if -d < 0: sN=0.
        elif -d > a: sN=sD
        else: sN,sD=-d,a
    elif tN > tD:
        tN=tD
        if -d+b < 0: sN=0.
        elif -d+b > a: sN=sD
        else: sN,sD=-d+b,a
    sc=0. if abs(sN)<eps else sN/sD
    tc=0. if abs(tN)<eps else tN/tD
    return float(np.linalg.norm(w+sc*u-tc*v))

def node_xyz(mesh, idx):
    n=mesh.nodes[idx]
    return np.array([n.x_m,n.y_m,n.z_m],float)

def pair_blocks(mesh, em, en, q, freq):
    adjacent = _is_adjacent(em,en)
    if adjacent:
        xo,wo,bo0,bo1,xs,ws,bs0,bs1 = _adjacent_pair_quadrature(mesh,em,en,base_order=q)
    else:
        xo,wo,bo0,bo1,_ = element_quadrature(mesh,em.index,q)
        xs,ws,bs0,bs1,_ = element_quadrature(mesh,en.index,q)
    delta=xo[:,None,:]-xs[None,:,:]
    Rimg=delta.copy()
    # Reflect source points across PEC plane y=0.
    xs_img=xs.copy()
    xs_img[:,1]*=-1.0
    Rimg=xo[:,None,:]-xs_img[None,:,:]
    dist=np.linalg.norm(Rimg,axis=2)
    G=green_regularized(dist,frequency_hz=freq,radius_m=mesh.radius_m)
    W=wo[:,None]*ws[None,:]
    ob=np.column_stack((bo0,bo1))
    sb=np.column_stack((bs0,bs1))
    do=np.array([-1./em.length_m,+1./em.length_m])
    ds=np.array([-1./en.length_m,+1./en.length_m])
    k=wavenumber(freq)
    Phi=np.zeros((2,2),complex)
    Aimg=np.zeros((2,2),complex)
    tangent_obs=np.array([em.tx,em.ty,em.tz],float)
    tangent_src=np.array([-en.tx,en.ty,-en.tz],float)
    tangent_dot=float(tangent_obs@tangent_src)
    for i in range(2):
        for j in range(2):
            integral=np.sum(W*do[i]*ds[j]*G)
            vector_integral=np.sum(W*ob[:,i,None]*sb[None,:,j]*tangent_dot*G)
            Phi[i,j]=(-1j*ETA0/k)*IMAGE_SCALAR_SIGN*integral
            Aimg[i,j]=1j*k*ETA0*vector_integral
    return Aimg, Phi, float(np.min(dist)), float(np.max(dist))

def run_one(v,h,mesh_mm,q):
    freq=299_792_458.0/(4*v*1e-3)
    mesh=build_mesh(vertical_length_mm=v,horizontal_length_mm=h,bend_angle_deg=90.,
                    segment_length_mm=mesh_mm,wire_radius_mm=WIRE_RADIUS_MM)
    n=mesh.open_end_node
    node_to_col={i:i for i in range(n)}
    M=np.zeros((n,n),complex)
    Mvec=np.zeros((n,n),complex)
    pair_rows=[]
    # Feed node is node 0. Its only incident element is the first element.
    feed_element=next(e for e in mesh.elements if e.start_node==0 or e.end_node==0)
    feed_local=0 if feed_element.start_node==0 else 1
    for em in mesh.elements:
        for en in mesh.elements:
            Bvec,B,dmin,dmax=pair_blocks(mesh,em,en,q,freq)
            obs=[em.start_node,em.end_node]
            src=[en.start_node,en.end_node]
            add_block(M,node_to_col,obs,src,B)
            add_block(Mvec,node_to_col,obs,src,Bvec)
            obs_feed = em.index==feed_element.index
            src_feed = en.index==feed_element.index
            # Feed-row / feed-column are the local basis coefficient associated
            # with node 0, not every pair that merely touches the feed element.
            feed_row = B[feed_local,:] if obs_feed else np.zeros(2,complex)
            feed_col = B[:,feed_local] if src_feed else np.zeros(2,complex)
            feed_ff = B[feed_local,feed_local] if (obs_feed and src_feed) else 0j
            p1,q1=node_xyz(mesh,em.start_node),node_xyz(mesh,em.end_node)
            p2,q2=node_xyz(mesh,en.start_node),node_xyz(mesh,en.end_node)
            dseg=segment_distance(p1,q1,p2,q2)
            pair_rows.append({
                "vertical_mm":v,"horizontal_mm":h,"mesh_mm":mesh_mm,"quadrature_order":q,
                "frequency_GHz":freq/1e9,"obs_element":em.index,"src_element":en.index,
                "obs_is_feed_element":obs_feed,"src_is_feed_element":src_feed,
                "feed_feed_entry_real":float(np.real(feed_ff)),
                "feed_feed_entry_imag":float(np.imag(feed_ff)),
                "feed_row_block_norm":float(np.linalg.norm(feed_row)),
                "feed_column_block_norm":float(np.linalg.norm(feed_col)),
                "image_scalar_block_fro":float(np.linalg.norm(B,"fro")),
                "image_scalar_signed_real_sum":float(np.sum(B).real),
                "image_scalar_signed_imag_sum":float(np.sum(B).imag),
                "min_image_distance_mm":dmin*1e3,"max_image_distance_mm":dmax*1e3,
                "min_centerline_segment_distance_mm":dseg*1e3,
            })
    production=assemble_galerkin_matrix(mesh,frequency_hz=freq,quadrature_order=q,
                                        include_pec_image=True,image_scalar_sign=IMAGE_SCALAR_SIGN)
    # Independently assemble direct matrix; subtract to obtain total image matrix.
    direct=assemble_galerkin_matrix(mesh,frequency_hz=freq,quadrature_order=q,
                                    include_pec_image=False,image_scalar_sign=IMAGE_SCALAR_SIGN)
    image=production-direct
    reconstructed_image=M+Mvec
    reconstruction_error=float(np.linalg.norm(reconstructed_image-image,"fro") /
                               max(np.linalg.norm(image,"fro"),1e-300))
    if reconstruction_error > 1e-12:
        raise RuntimeError(f"Image matrix reconstruction failed: {reconstruction_error:.3e}")
    rows=[r for r in pair_rows if r["obs_is_feed_element"] or r["src_is_feed_element"]]
    near_feed=[r for r in rows if r["min_image_distance_mm"] <= 2*WIRE_RADIUS_MM]
    summary={
        "vertical_mm":v,"horizontal_mm":h,"mesh_mm":mesh_mm,"quadrature_order":q,
        "unknowns":n,"ordered_pairs":len(pair_rows),
        "image_matrix_reconstruction_relative_error":reconstruction_error,
        "image_vector_matrix_fro":float(np.linalg.norm(Mvec,"fro")),
        "image_scalar_matrix_fro":float(np.linalg.norm(M,"fro")),
        "image_scalar_signed_real_sum":float(np.sum(M).real),
        "image_scalar_signed_imag_sum":float(np.sum(M).imag),
        "image_total_matrix_fro":float(np.linalg.norm(image,"fro")),
        "image_total_signed_real_sum":float(np.sum(image).real),
        "image_total_signed_imag_sum":float(np.sum(image).imag),
        "feed_related_pair_count":len(rows),"feed_related_near_image_pair_count":len(near_feed),
        "feed_related_scalar_block_rss":float(np.linalg.norm([r["image_scalar_block_fro"] for r in rows])),
        "feed_related_scalar_block_max":max((r["image_scalar_block_fro"] for r in rows),default=0.),
        "feed_row_norm_sum":float(sum(r["feed_row_block_norm"] for r in rows)),
        "feed_column_norm_sum":float(sum(r["feed_column_block_norm"] for r in rows)),
        "feed_feed_signed_real_sum":float(sum(r["feed_feed_entry_real"] for r in pair_rows)),
        "feed_feed_signed_imag_sum":float(sum(r["feed_feed_entry_imag"] for r in pair_rows)),
        "scalar_signed_sum_cancellation_ratio":float(abs(np.sum(M))/max(np.linalg.norm(M,"fro"),1e-300)),
        "production_image_to_direct_relative_norm":float(np.linalg.norm(image,"fro")/max(np.linalg.norm(direct,"fro"),1e-300)),
    }
    return pair_rows,summary,M

def write_csv(path,rows):
    if not rows: return
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        w.writeheader();w.writerows(rows)

def main():
    solver=ROOT/"physics"/"thin_wire_mpiemom.py"
    before=sha256(solver)
    out=ROOT/"experiments"/"frequency_dependent"/"pec_image_scalar_endpoint_audit"
    out.mkdir(parents=True,exist_ok=False)
    print("READ-ONLY PEC IMAGE SCALAR ENDPOINT AUDIT")
    print("Solver SHA256 before:",before)
    print("Cases: 2 geometries x 3 meshes x 4 quadrature orders = 24")
    all_pairs=[]; summaries=[]; scalar_matrices={}
    for v,h in CASES:
        for m in MESHES_MM:
            for q in QUADRATURE_ORDERS:
                pairs,s,Mscalar=run_one(v,h,m,q)
                all_pairs.extend(pairs);summaries.append(s)
                scalar_matrices[(v,h,m,q)]=Mscalar
                print(f"V={v:g} H={h:g} mesh={m:g} Q={q} | "
                      f"||Phi_img||F={s['image_scalar_matrix_fro']:.6g} | "
                      f"feed pairs={s['feed_related_pair_count']} | "
                      f"feed-near={s['feed_related_near_image_pair_count']} | "
                      f"feed row/col={s['feed_row_norm_sum']:.4g}/{s['feed_column_norm_sum']:.4g}")
    # Q-convergence table, normalized to Q128 within each geometry/mesh.
    by={(r["vertical_mm"],r["horizontal_mm"],r["mesh_mm"],r["quadrature_order"]):r for r in summaries}
    conv=[]
    for v,h in CASES:
        for m in MESHES_MM:
            ref=by[(v,h,m,128)]
            for q in QUADRATURE_ORDERS:
                r=by[(v,h,m,q)]
                conv.append({
                    "vertical_mm":v,"horizontal_mm":h,"mesh_mm":m,"quadrature_order":q,
                    "relative_image_scalar_matrix_frobenius_change_vs_Q128":
                        float(np.linalg.norm(scalar_matrices[(v,h,m,q)]-scalar_matrices[(v,h,m,128)],"fro")/
                              max(np.linalg.norm(scalar_matrices[(v,h,m,128)],"fro"),1e-300)),
                    "relative_feed_related_scalar_block_rss_change_vs_Q128":
                        abs(r["feed_related_scalar_block_rss"]-ref["feed_related_scalar_block_rss"])/
                        max(abs(ref["feed_related_scalar_block_rss"]),1e-300),
                })
    after=sha256(solver)
    integrity={"solver_sha256_before":before,"solver_sha256_after":after,
               "solver_unchanged":before==after,"cases":len(summaries),
               "quadrature_orders":QUADRATURE_ORDERS,"pec_image_enabled":True,
               "note":"Pair blocks are diagnostic; no kernel or solver modification."}
    write_csv(out/"image_scalar_ordered_pair_contributions.csv",all_pairs)
    write_csv(out/"case_quadrature_summary.csv",summaries)
    write_csv(out/"quadrature_convergence.csv",conv)
    (out/"integrity.json").write_text(json.dumps(integrity,indent=2),encoding="utf-8")
    print("\nAUDIT COMPLETE")
    print(json.dumps(integrity,indent=2))
    print("Output:",out)

if __name__=="__main__":
    main()
