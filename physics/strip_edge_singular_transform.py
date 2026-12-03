from __future__ import annotations
"""Experimental common-edge singularity-aware RWG pair integrals.

Diagnostic only: do not connect this routine to production EFIE assembly until
convergence and independent-reference checks pass.
"""
from dataclasses import dataclass
import numpy as np
from physics.strip_em_kernel import image_point, scalar_green_function, wavenumber
from physics.strip_rwg_evaluation import evaluate_rwg_on_triangle, evaluate_rwg_divergence

@dataclass(frozen=True)
class SharedEdgeIntegralResult:
    direct_vector: complex
    direct_scalar: complex
    image_vector: complex
    image_scalar: complex
    @property
    def vector_total(self): return self.direct_vector + self.image_vector
    @property
    def scalar_total(self): return self.direct_scalar + self.image_scalar

def _gauss(order):
    if not isinstance(order, (int, np.integer)) or order < 2:
        raise ValueError("order must be an integer >= 2")
    x,w=np.polynomial.legendre.leggauss(int(order))
    return (x+1)*0.5,w*0.5

def _area2(tri):
    return float(np.linalg.norm(np.cross(tri[1]-tri[0],tri[2]-tri[0])))

def _triangle(x,name):
    x=np.asarray(x,dtype=float)
    if x.shape!=(3,3) or not np.all(np.isfinite(x)) or _area2(x)<=1e-30:
        raise ValueError(f"{name} must be a finite nondegenerate (3, 3) triangle")
    return x

def _opposite(tri,A,B,tol):
    out=[p for p in tri if np.linalg.norm(p-A)>tol and np.linalg.norm(p-B)>tol]
    if len(out)!=1: raise ValueError("Could not identify triangle's opposite vertex")
    return out[0]

def _point(A,B,C,s,a):
    e=(1-s)*A+s*B
    r=(1-a)*e+a*C
    # Surface Jacobian for (s,a) is |(B-A) x (C-A)|*(1-a).
    jac=float(np.linalg.norm(np.cross(B-A,C-A)))*(1-a)
    return r,jac

def integrate_shared_edge_rwg_pair(
    basis_m,basis_n,receiver_triangle_index,source_triangle_index,
    receiver_triangle_vertices_m,source_triangle_vertices_m,global_vertices_m,
    frequency_hz,*,order=6,edge_tolerance_m=1e-10,
):
    """Return direct/image vector/scalar integrals for two edge-adjacent triangles.

    Parameterization: r(s,a)=(1-a)((1-s)A+sB)+aC. The edge-coordinate
    ordering is split into t>=s and t<=s. The three variables (a,b,d), with
    d the normalized edge-coordinate separation, are split into max-coordinate
    sectors. The sector Jacobian u**2 offsets the 1/R singularity's radial
    factor. Image contributions use the repository's PEC kernel convention.
    """
    tm=_triangle(receiver_triangle_vertices_m,"receiver triangle")
    tn=_triangle(source_triangle_vertices_m,"source triangle")
    V=np.asarray(global_vertices_m,dtype=float)
    if V.ndim!=2 or V.shape[1]!=3 or not np.all(np.isfinite(V)):
        raise ValueError("global_vertices_m must be finite with shape (N, 3)")
    if not np.isfinite(frequency_hz) or frequency_hz<=0: raise ValueError("frequency_hz must be positive")
    if not np.isfinite(edge_tolerance_m) or edge_tolerance_m<=0: raise ValueError("edge_tolerance_m must be positive")
    if receiver_triangle_index not in (basis_m.plus_triangle,basis_m.minus_triangle):
        raise ValueError("basis_m does not support receiver triangle")
    if source_triangle_index not in (basis_n.plus_triangle,basis_n.minus_triangle):
        raise ValueError("basis_n does not support source triangle")
    shared=[]
    for x in tm:
        for y in tn:
            if np.linalg.norm(x-y)<=edge_tolerance_m and not any(np.linalg.norm(x-z)<=edge_tolerance_m for z in shared):
                shared.append(x)
    if len(shared)!=2: raise ValueError("Triangles must share exactly one edge (two vertices)")
    A,B=shared
    C,D=_opposite(tm,A,B,edge_tolerance_m),_opposite(tn,A,B,edge_tolerance_m)
    if min(np.min(tm[:,2]),np.min(tn[:,2]))<=0:
        raise ValueError("PEC image integration requires triangles strictly above z=0")
    nodes,weights=_gauss(order)
    k=wavenumber(float(frequency_hz))
    dm=evaluate_rwg_divergence(basis_m,receiver_triangle_index)
    dn=evaluate_rwg_divergence(basis_n,source_triangle_index)
    dv=ds=iv=is_=0j
    # Two orderings; d is generated within each radial sector, not separately.
    for ordering in (0,1):
      for si,s in enumerate(nodes):
       for sector in range(3):
        for ui,u in enumerate(nodes):
         for vi,v in enumerate(nodes):
          for wi,w in enumerate(nodes):
           # Sector maps for (a,b,d); Jacobian = u^2.
           if sector==0: a,b,d=u,u*v,u*w
           elif sector==1: a,b,d=u*v,u,u*w
           else: a,b,d=u*v,u*w,u
           sector_jac=u*u
           if ordering==0: t=s+(1-s)*d; edge_jac=1-s
           else: t=s*(1-d); edge_jac=s
           rm,jm=_point(A,B,C,s,a)
           rn,jn=_point(A,B,D,t,b)
           wt=weights[si]*weights[ui]*weights[vi]*weights[wi]*sector_jac*edge_jac*jm*jn
           R=float(np.linalg.norm(rm-rn))
           if R<=1e-30: raise FloatingPointError("Transformed quadrature hit R=0")
           g=np.exp(-1j*k*R)/(4*np.pi*R)
           fm=evaluate_rwg_on_triangle(basis_m,receiver_triangle_index,rm[None,:],V)[0]
           fn=evaluate_rwg_on_triangle(basis_n,source_triangle_index,rn[None,:],V)[0]
           dv += wt*g*np.dot(fm,fn)
           ds += wt*dm*dn*g
           ri=image_point(rn)
           gi=scalar_green_function(rm,ri,frequency_hz)
           iv += wt*gi*np.dot(fm,np.diag([-1.,-1.,1.])@fn)
           is_ -= wt*dm*dn*gi
    vals=(dv,ds,iv,is_)
    if not all(np.isfinite(z.real) and np.isfinite(z.imag) for z in vals):
        raise FloatingPointError("Non-finite shared-edge integral")
    return SharedEdgeIntegralResult(*(complex(z) for z in vals))
