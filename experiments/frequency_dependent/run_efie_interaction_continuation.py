"""
EFIE interaction continuation diagnostic.
Run from the Bend_Monopole_PDE repository root:
python experiments/frequency_dependent/run_efie_interaction_continuation.py

Does not modify the production solver or existing datasets.
"""
import csv
import numpy as np
from pathlib import Path
import physics.thin_wire_mpiemom as mom
from design_space.wavelength_scaling import calculate_quarter_wave_design

CASES = [(5.0, 30.0, 0.625), (5.0, 30.0, 0.3125)]
RADIUS_MM = 1.0
Q_ORDER = 32
ALPHAS = [0.0, 0.10, 0.25, 0.50, 0.75, 1.0]
SCENARIOS = {
    "same_arm": ("same_arm",),
    "across_bend": ("across_bend",),
    "combined": ("same_arm", "across_bend"),
}
PORT = mom.DistributedFeedPort(
    support_start_m=0.0, support_length_m=0.005,
    raw_profile=lambda s: np.ones_like(s),
    profile_name="uniform_5mm", integration_order=32,
    phasor_convention="peak",
)

def classify_pair(em, en):
    if em.index == en.index:
        return "self"
    if mom._is_adjacent(em, en):
        return "adjacent"
    tm = np.array([em.tx, em.ty, em.tz], dtype=float)
    tn = np.array([en.tx, en.ty, en.tz], dtype=float)
    return "same_arm" if abs(float(np.dot(tm, tn))) >= 1.0 - 1e-8 else "across_bend"

def assemble_diagnostic_matrix(mesh, frequency_hz, alpha, softened_categories):
    k, eta = mom.wavenumber(frequency_hz), mom.ETA0
    unknown_nodes = list(range(mesh.open_end_node))
    node_to_col = {node: col for col, node in enumerate(unknown_nodes)}
    Z = np.zeros((len(unknown_nodes), len(unknown_nodes)), dtype=complex)
    qdata = [mom.element_quadrature(mesh, e.index, Q_ORDER) for e in mesh.elements]
    radius = mesh.radius_m

    for em in mesh.elements:
        xm, wm, bml, bmr, sm = qdata[em.index]
        dphi_m = {em.start_node: -1.0/em.length_m, em.end_node: 1.0/em.length_m}
        tm = np.array([em.tx, em.ty, em.tz])
        for en in mesh.elements:
            category = classify_pair(em, en)
            if category == "adjacent":
                xmo,wmo,bmol,bmor,xns,wns,bnsl,bnsr = mom._adjacent_pair_quadrature(
                    mesh, em, en, base_order=Q_ORDER
                )
                sm_pair = sn_pair = None
            else:
                xmo,wmo,bmol,bmor = xm,wm,bml,bmr
                xns,wns,bnsl,bnsr,sn_pair = qdata[en.index]
                sm_pair = sm

            obs_basis = [(em.start_node,bmol),(em.end_node,bmor)]
            src_basis = [(en.start_node,bnsl),(en.end_node,bnsr)]
            dphi_n = {en.start_node:-1.0/en.length_m,en.end_node:1.0/en.length_m}
            tn = np.array([en.tx,en.ty,en.tz])
            R = np.linalg.norm(xmo[:,None,:]-xns[None,:,:],axis=2)

            if category == "self":
                ds = sm_pair[:,None]-sn_pair[None,:]
                Rk = np.sqrt(ds**2+radius**2)
            elif category == "adjacent":
                Rk = np.sqrt(R**2+radius**2)
            else:
                Rk = R.copy()
                if category in softened_categories and alpha > 0:
                    mask = Rk < radius
                    softened = np.sqrt(Rk**2+radius**2)
                    Rk = np.where(mask,(1-alpha)*Rk+alpha*softened,Rk)

            G = mom.green_regularized(Rk,frequency_hz=frequency_hz,radius_m=radius)
            W = wmo[:,None]*wns[None,:]
            tangent_dot = float(np.dot(tm,tn))
            for node_m,phi_m in obs_basis:
                if node_m not in node_to_col: continue
                cm = node_to_col[node_m]
                for node_n,phi_n in src_basis:
                    if node_n not in node_to_col: continue
                    cn = node_to_col[node_n]
                    A = np.sum(W*phi_m[:,None]*phi_n[None,:]*tangent_dot*G)
                    P = np.sum(W*dphi_m[node_m]*dphi_n[node_n]*G)
                    Z[cm,cn] += 1j*k*eta*A - 1j*eta/k*P
    return Z

def solve_metrics(Z,V,coefficients):
    current = np.linalg.solve(Z,V)
    port_current = mom.work_conjugate_port_current(coefficients,current)
    if abs(port_current)<1e-30: raise ValueError("Port current too small.")
    zin = 1.0/port_current
    residual = np.linalg.norm(Z@current-V)/max(np.linalg.norm(V),1e-30)
    return {
        "R_ohm":float(zin.real),"X_ohm":float(zin.imag),
        "Z_magnitude_ohm":float(abs(zin)),
        "condition_number":float(np.linalg.cond(Z)),
        "relative_residual":float(residual),
    }

def next_output_path(path):
    if not path.exists(): return path
    for n in range(1,1000):
        candidate=path.with_name(f"{path.stem}_{n:02d}{path.suffix}")
        if not candidate.exists(): return candidate
    raise RuntimeError("No unused output filename available.")

def main():
    rows=[]
    for f_ghz,h_mm,mesh_mm in CASES:
        design=calculate_quarter_wave_design(f_ghz)
        mesh=mom.build_mesh(
            vertical_length_mm=design.vertical_length_mm,
            horizontal_length_mm=h_mm,
            segment_length_mm=mesh_mm,
            wire_radius_mm=RADIUS_MM,
        )
        print(f"\nCASE {f_ghz} GHz | H={h_mm} mm | mesh={mesh_mm} mm | "
              f"elements={len(mesh.elements)}")
        V,coefficients,_=mom.distributed_port_excitation(
            mesh,PORT,voltage_V=1.0+0.0j
        )
        Zprod=mom.assemble_galerkin_matrix(
            mesh,frequency_hz=design.frequency_hz,
            quadrature_order=Q_ORDER,include_pec_image=False,
        )
        base=solve_metrics(Zprod,V,coefficients)
        Z0=assemble_diagnostic_matrix(mesh,design.frequency_hz,0.0,())
        reproduction=np.linalg.norm(Z0-Zprod,"fro")/max(np.linalg.norm(Zprod,"fro"),1e-30)
        print("Production baseline:",base)
        print(f"Matrix reproduction error: {reproduction:.8e}")
        if not np.isfinite(reproduction) or reproduction>1e-10:
            raise RuntimeError("Diagnostic reconstruction failed baseline reproduction; stopping.")

        for scenario,categories in SCENARIOS.items():
            for alpha in ALPHAS:
                Z=assemble_diagnostic_matrix(mesh,design.frequency_hz,alpha,categories)
                m=solve_metrics(Z,V,coefficients)
                matrix_change=np.linalg.norm(Z-Zprod,"fro")/max(np.linalg.norm(Zprod,"fro"),1e-30)
                dz=complex(m["R_ohm"]-base["R_ohm"],m["X_ohm"]-base["X_ohm"])
                dz_pct=100*abs(dz)/max(base["Z_magnitude_ohm"],1e-30)
                row={
                    "frequency_ghz":f_ghz,"horizontal_mm":h_mm,
                    "mesh_size_mm":mesh_mm,"elements":len(mesh.elements),
                    "scenario":scenario,"alpha":alpha,
                    **m,
                    "relative_matrix_change":float(matrix_change),
                    "impedance_change_percent":float(dz_pct),
                    "baseline_R_ohm":base["R_ohm"],
                    "baseline_X_ohm":base["X_ohm"],
                    "baseline_condition_number":base["condition_number"],
                    "baseline_relative_residual":base["relative_residual"],
                    "matrix_reproduction_error":float(reproduction),
                }
                rows.append(row)
                print(f"{scenario:12s} alpha={alpha:.2f} | "
                      f"Z={m['R_ohm']:.6f}{m['X_ohm']:+.6f}j | "
                      f"cond={m['condition_number']:.3e} | "
                      f"res={m['relative_residual']:.3e} | dZ={dz_pct:.4f}%")

    outdir=Path("experiments/frequency_dependent")
    outdir.mkdir(parents=True,exist_ok=True)
    output=next_output_path(outdir/"efie_interaction_continuation.csv")
    with output.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("\nCONTINUATION COMPLETE")
    print("Rows:",len(rows))
    print("CSV:",output.resolve())
    print("Production solver and existing datasets were not modified.")

if __name__=="__main__":
    main()
