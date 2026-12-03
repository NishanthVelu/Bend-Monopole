from __future__ import annotations
"""Corrected PEC image-scalar check: identical unregularized image kernel."""
from pathlib import Path
import sys, csv, json, hashlib
import numpy as np
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from physics.thin_wire_mpiemom import (
    ETA0, build_mesh, element_quadrature, _adjacent_pair_quadrature,
    _is_adjacent, wavenumber,
)

CASES = [(60.0, 15.0), (60.0, 30.0)]
MESHES_MM = [2.5, 1.25, 0.625]
PAIRS = [(0, 0), (0, 1), (0, 2), (0, 3)]
ORDERS = [16, 32, 64, 128]
IMAGE_SCALAR_SIGN = -1.0

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def overlap_weight(s, a, b, c, d):
    # Length of [a,b] intersect [s-d,s-c].
    return max(0.0, min(b, s-c) - max(a, s-d))

def independent_integral(a, b, c, d, k):
    """Independent 1-D convolution integral; no radius added to image distance."""
    lo, hi = a+c, b+d
    breaks = sorted(set([lo, hi, a+d, b+c]))
    breaks = [x for x in breaks if lo <= x <= hi]

    def integrand_real(s):
        if s <= 0.0:
            # For the only possible zero endpoint (a=c=0), overlap/s -> 1.
            ratio = 1.0 if abs(s) < 1e-30 and abs(lo) < 1e-30 else 0.0
        else:
            ratio = overlap_weight(s, a, b, c, d) / s
        return ratio * np.cos(k*s) / (4.0*np.pi)

    def integrand_imag(s):
        if s <= 0.0:
            ratio = 1.0 if abs(s) < 1e-30 and abs(lo) < 1e-30 else 0.0
        else:
            ratio = overlap_weight(s, a, b, c, d) / s
        return -ratio * np.sin(k*s) / (4.0*np.pi)

    re = sum(quad(integrand_real, x0, x1, epsabs=1e-13, epsrel=1e-12, limit=300)[0]
             for x0, x1 in zip(breaks[:-1], breaks[1:]) if x1 > x0)
    im = sum(quad(integrand_imag, x0, x1, epsabs=1e-13, epsrel=1e-12, limit=300)[0]
             for x0, x1 in zip(breaks[:-1], breaks[1:]) if x1 > x0)
    return complex(re, im)

def production_pair_scalar(mesh, em, en, freq, q):
    if _is_adjacent(em, en):
        (xo, wo, _, _, xs, ws, _, _) = _adjacent_pair_quadrature(
            mesh, em, en, base_order=q
        )
    else:
        xo, wo, _, _, _ = element_quadrature(mesh, em.index, q)
        xs, ws, _, _, _ = element_quadrature(mesh, en.index, q)

    xs_img = xs.copy()
    xs_img[:, 1] *= -1.0
    R_img = np.linalg.norm(xo[:, None, :] - xs_img[None, :, :], axis=2)
    # Match production exactly: no radius added to PEC image distance.
    if np.any(R_img <= 0.0):
        raise RuntimeError("Quadrature sampled the singular endpoint unexpectedly.")
    k = wavenumber(freq)
    G_img = np.exp(-1j*k*R_img)/(4.0*np.pi*R_img)
    W = wo[:, None] * ws[None, :]
    dphi_o = np.array([-1.0/em.length_m, +1.0/em.length_m])
    dphi_s = np.array([-1.0/en.length_m, +1.0/en.length_m])
    integral = np.sum(W*G_img)
    prefactor = -1j*ETA0/k*IMAGE_SCALAR_SIGN
    return prefactor * np.outer(dphi_o, dphi_s) * integral

def main():
    solver = ROOT/"physics"/"thin_wire_mpiemom.py"
    before = sha256(solver)
    out = ROOT/"experiments"/"frequency_dependent"/"corrected_pec_image_scalar_kernel_check"
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for v, h in CASES:
        freq = 299_792_458.0/(4.0*v*1e-3)
        k = wavenumber(freq)
        for mesh_mm in MESHES_MM:
            mesh = build_mesh(vertical_length_mm=v, horizontal_length_mm=h,
                bend_angle_deg=90.0, segment_length_mm=mesh_mm, wire_radius_mm=1.0)
            for oi, si in PAIRS:
                em, en = mesh.elements[oi], mesh.elements[si]
                # This independent convolution derivation applies to collinear
                # vertical elements only; reject anything else explicitly.
                if (abs(em.tx)+abs(em.tz)+abs(en.tx)+abs(en.tz)) > 1e-12:
                    raise RuntimeError("Selected pair is not on the vertical arm.")
                p0 = mesh.nodes[em.start_node]
                p1 = mesh.nodes[em.end_node]
                q0 = mesh.nodes[en.start_node]
                q1 = mesh.nodes[en.end_node]
                a, b = sorted([p0.y_m, p1.y_m])
                c, d = sorted([q0.y_m, q1.y_m])
                Iind = independent_integral(a, b, c, d, k)
                prefactor = -1j*ETA0/k*IMAGE_SCALAR_SIGN
                dpo = np.array([-1.0/em.length_m, +1.0/em.length_m])
                dps = np.array([-1.0/en.length_m, +1.0/en.length_m])
                independent = prefactor*np.outer(dpo, dps)*Iind
                for q in ORDERS:
                    production = production_pair_scalar(mesh, em, en, freq, q)
                    rel = float(np.linalg.norm(production-independent, "fro")/
                                max(np.linalg.norm(independent, "fro"), 1e-300))
                    rows.append({
                        "vertical_mm":v,"horizontal_mm":h,"mesh_mm":mesh_mm,
                        "obs_element":oi,"src_element":si,"quadrature_order":q,
                        "production_block_fro":float(np.linalg.norm(production,"fro")),
                        "independent_block_fro":float(np.linalg.norm(independent,"fro")),
                        "relative_error_vs_independent":rel,
                        "independent_integral_real":Iind.real,
                        "independent_integral_imag":Iind.imag,
                        "production_phi00_real":production[0,0].real,
                        "production_phi00_imag":production[0,0].imag,
                        "independent_phi00_real":independent[0,0].real,
                        "independent_phi00_imag":independent[0,0].imag,
                    })
    with (out/"corrected_kernel_comparison.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    after = sha256(solver)
    integrity = {
        "solver_sha256_before":before,"solver_sha256_after":after,
        "solver_unchanged":before==after,
        "geometries":len(CASES),"mesh_sizes_mm":MESHES_MM,
        "element_pairs":PAIRS,"quadrature_orders":ORDERS,
        "independent_method":"1-D convolution integral over s=y+y' with overlap-length weighting",
        "kernel":"exp(-j*k*(y+y'))/(4*pi*(y+y')); no wire-radius regularization on image path",
        "scope":"Vertical-arm PEC image scalar blocks only; not full EFIE physical validation."
    }
    (out/"integrity.json").write_text(json.dumps(integrity,indent=2),encoding="utf-8")
    print(json.dumps(integrity,indent=2))
    print("Output:",out)

if __name__=="__main__":
    main()
