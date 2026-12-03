from __future__ import annotations
"""Read-only local 2x2 PEC image-interaction block audit."""
from pathlib import Path
import sys, csv, json, hashlib, importlib.util
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
AUDIT = ROOT / "experiments" / "frequency_dependent" / "pec_image_scalar_endpoint_audit.py"
spec = importlib.util.spec_from_file_location("endpoint_audit", AUDIT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

CASES = [(60.0,15.0),(60.0,30.0)]
MESHES = [2.5,1.25,0.625]
ORDERS = [16,32,64,128]
PAIR_SET = [(0,0),(0,1),(1,0),(0,2),(2,0),(0,3),(3,0)]
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

def main():
    solver=ROOT/"physics"/"thin_wire_mpiemom.py"
    before=sha(solver)
    out=ROOT/"experiments"/"frequency_dependent"/"pec_image_scalar_local_block_audit"
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for v,h in CASES:
        freq=299_792_458.0/(4*v*1e-3)
        for mesh_mm in MESHES:
            mesh=mod.build_mesh(vertical_length_mm=v,horizontal_length_mm=h,
                bend_angle_deg=90.,segment_length_mm=mesh_mm,wire_radius_mm=1.0)
            byidx={e.index:e for e in mesh.elements}
            for q in ORDERS:
                for oi,si in PAIR_SET:
                    if oi not in byidx or si not in byidx: continue
                    Avec,Phi,dmin,dmax=mod.pair_blocks(mesh,byidx[oi],byidx[si],q,freq)
                    row={"vertical_mm":v,"horizontal_mm":h,"mesh_mm":mesh_mm,
                         "quadrature_order":q,"obs_element":oi,"src_element":si,
                         "min_image_distance_mm":dmin*1e3,"max_image_distance_mm":dmax*1e3,
                         "scalar_block_fro":float(np.linalg.norm(Phi,"fro")),
                         "vector_block_fro":float(np.linalg.norm(Avec,"fro"))}
                    for i in range(2):
                        for j in range(2):
                            row[f"phi_{i}{j}_real"]=float(Phi[i,j].real)
                            row[f"phi_{i}{j}_imag"]=float(Phi[i,j].imag)
                    rows.append(row)
    with (out/"local_image_scalar_blocks.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    after=sha(solver)
    integrity={"solver_sha256_before":before,"solver_sha256_after":after,
        "solver_unchanged":before==after,"cases":len(CASES)*len(MESHES)*len(ORDERS),
        "ordered_pair_types":PAIR_SET,"quadrature_orders":ORDERS,
        "note":"Read-only extraction of local image scalar/vector 2x2 blocks."}
    (out/"integrity.json").write_text(json.dumps(integrity,indent=2),encoding="utf-8")
    print(json.dumps(integrity,indent=2))
    print("Output:",out)

if __name__=="__main__": main()
