from __future__ import annotations
"""Independent 1-D-coordinate quadrature check of vertical PEC image scalar blocks."""
from pathlib import Path
import sys, csv, json, hashlib
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from physics.thin_wire_mpiemom import ETA0, build_mesh, wavenumber
import importlib.util

AUDIT=ROOT/"experiments"/"frequency_dependent"/"pec_image_scalar_endpoint_audit.py"
spec=importlib.util.spec_from_file_location("endpoint_audit",AUDIT)
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)

CASES=[(60.0,15.0),(60.0,30.0)]
MESHES=[2.5,1.25,0.625]
PAIRS=[(0,0),(0,1),(0,2),(0,3)]
ORDERS=[32,64,128,256,512,1024]
RADIUS_MM=1.0
IMAGE_SCALAR_SIGN=-1.0

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()

def independent_block(y0a,y0b,y1a,y1b,hobs,hsrc,freq,radius_m,n):
    """Direct tensor Gauss-Legendre integration in physical y coordinates."""
    x,w=np.polynomial.legendre.leggauss(n)
    yo=(y0a+y0b)/2+(y0b-y0a)*x/2
    ys=(y1a+y1b)/2+(y1b-y1a)*x/2
    wo=w*(y0b-y0a)/2
    ws=w*(y1b-y1a)/2
    # Reflection across y=0: source y becomes -ys.
    R=np.sqrt((yo[:,None]+ys[None,:])**2+radius_m**2)
    k=wavenumber(freq)
    G=np.exp(-1j*k*R)/(4*np.pi*R)
    integral=np.sum(wo[:,None]*ws[None,:]*G)
    deriv_o=np.array([-1.0/hobs,+1.0/hobs])
    deriv_s=np.array([-1.0/hsrc,+1.0/hsrc])
    out=np.empty((2,2),complex)
    prefactor=(-1j*ETA0/k)*IMAGE_SCALAR_SIGN
    for i in range(2):
        for j in range(2):
            out[i,j]=prefactor*deriv_o[i]*deriv_s[j]*integral
    return out

def main():
    solver=ROOT/"physics"/"thin_wire_mpiemom.py"
    before=sha(solver)
    out=ROOT/"experiments"/"frequency_dependent"/"independent_vertical_image_integral_check"
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for v,h in CASES:
        freq=299_792_458.0/(4*v*1e-3)
        mesh_by_size={}
        for mm in MESHES:
            mesh=audit.build_mesh(vertical_length_mm=v,horizontal_length_mm=h,
                bend_angle_deg=90.,segment_length_mm=mm,wire_radius_mm=RADIUS_MM)
            elements={e.index:e for e in mesh.elements}
            for oi,si in PAIRS:
                eo,es=elements[oi],elements[si]
                # Verify that the selected elements are vertical and aligned with y.
                if abs(eo.tx)+abs(eo.tz)>1e-12 or abs(es.tx)+abs(es.tz)>1e-12:
                    raise RuntimeError(f"Pair {oi},{si} is not on the vertical arm.")
                yo0=audit.node_xyz(mesh,eo.start_node)[1]
                yo1=audit.node_xyz(mesh,eo.end_node)[1]
                ys0=audit.node_xyz(mesh,es.start_node)[1]
                ys1=audit.node_xyz(mesh,es.end_node)[1]
                # Production-pair helper result, used only as comparison target.
                _,production,dmin,dmax=audit.pair_blocks(mesh,eo,es,128,freq)
                prev=None
                for n in ORDERS:
                    independent=independent_block(yo0,yo1,ys0,ys1,
                        eo.length_m,es.length_m,freq,mesh.radius_m,n)
                    rel_to_prod=float(np.linalg.norm(independent-production,"fro")/
                                      max(np.linalg.norm(production,"fro"),1e-300))
                    rel_to_prev=None if prev is None else float(np.linalg.norm(independent-prev,"fro")/
                                      max(np.linalg.norm(independent,"fro"),1e-300))
                    rows.append({
                        "vertical_mm":v,"horizontal_mm":h,"mesh_mm":mm,
                        "obs_element":oi,"src_element":si,"independent_order":n,
                        "independent_block_fro":float(np.linalg.norm(independent,"fro")),
                        "production_Q128_block_fro":float(np.linalg.norm(production,"fro")),
                        "relative_matrix_error_vs_production_Q128":rel_to_prod,
                        "relative_change_vs_previous_order":rel_to_prev,
                        "phi00_real":float(independent[0,0].real),
                        "phi00_imag":float(independent[0,0].imag),
                        "phi01_real":float(independent[0,1].real),
                        "phi01_imag":float(independent[0,1].imag),
                        "phi10_real":float(independent[1,0].real),
                        "phi10_imag":float(independent[1,0].imag),
                        "phi11_real":float(independent[1,1].real),
                        "phi11_imag":float(independent[1,1].imag),
                    })
                    prev=independent
    with (out/"independent_integral_comparison.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    after=sha(solver)
    integrity={"solver_sha256_before":before,"solver_sha256_after":after,
        "solver_unchanged":before==after,"geometries":len(CASES),
        "mesh_sizes_mm":MESHES,"element_pairs":PAIRS,
        "independent_gauss_orders":ORDERS,
        "method":"Independent tensor Gauss-Legendre integration in physical y coordinates for vertical-arm image scalar kernel.",
        "warning":"This checks the local scalar integral implementation; it does not validate the full EFIE or physical antenna model."}
    (out/"integrity.json").write_text(json.dumps(integrity,indent=2),encoding="utf-8")
    print(json.dumps(integrity,indent=2))
    print("Output:",out)

if __name__=="__main__":main()
