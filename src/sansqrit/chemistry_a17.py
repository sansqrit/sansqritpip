"""Bounded real s-type Gaussian integral generator for H2 and H-only fixtures.
Atomic units internally; no general angular-momentum integral engine.
STO-3G H data: Hehre, Stewart & Pople (1969); see docs/V2_A17_ARCHITECTURE.md.
"""
from __future__ import annotations
import math
from itertools import product
import numpy as np
from scipy.special import hyp1f1
from .errors import ValidationError,ResourceLimitExceeded
from .quantum.chemistry import rhf,molecular_terms,fci,hermitian_pauli,read_xyz
from .quantum.observables import PauliSum

BOHR_ANGSTROM=.529177210903
STO3G_EXPONENTS=(3.42525091,.62391373,.16885540)
STO3G_COEFFICIENTS=(.15432897,.53532814,.44463454)
def _boys(t):return float(hyp1f1(.5,1.5,-t))
def _pair(a,b,A,B):
    p=a+b;mu=a*b/p;P=(a*A+b*B)/p;r2=float(np.dot(A-B,A-B))
    K=math.exp(-mu*r2)
    S=(math.pi/p)**1.5*K
    T=mu*(3-2*mu*r2)*S
    return p,P,K,S,T
def hydrogen_integrals(positions,*,units="angstrom",exponents=STO3G_EXPONENTS,coefficients=STO3G_COEFFICIENTS):
    """Normalized contracted s AOs; overlap, kinetic, attraction, ERI (pq|rs),
    and position integrals. At most two H nuclei, at most 4 primitives.
    """
    R=np.asarray(positions,float);a=np.asarray(exponents,float);c=np.asarray(coefficients,float)
    if R.ndim!=2 or R.shape[1:]!=(3,) or not 1<=len(R)<=2 or not np.isfinite(R).all() or units not in ("bohr","angstrom"):raise ValidationError("one or two hydrogen coordinates required")
    if a.ndim!=1 or not 1<=len(a)<=4 or a.shape!=c.shape or not np.isfinite(a).all() or not np.isfinite(c).all() or np.any(a<=0) or np.any(a>1000) or np.linalg.norm(c)==0:raise ValidationError("bad s-Gaussian contraction")
    if units=="angstrom":R=R/BOHR_ANGSTROM
    if len(R)==2 and np.linalg.norm(R[0]-R[1])<.1:raise ValidationError("nuclei too close")
    w=c*(2*a/math.pi)**.75
    norm=sum(w[i]*w[j]*(math.pi/(a[i]+a[j]))**1.5 for i,j in product(range(len(a)),repeat=2))
    if norm<1e-14:raise ValidationError("degenerate contraction")
    w=w/math.sqrt(norm);n=len(R)
    S=np.zeros((n,n));H=np.zeros_like(S);D=np.zeros((3,n,n));G=np.zeros((n,)*4);pairs={}
    for i,j in product(range(n),repeat=2):
        ps=[]
        for k,l in product(range(len(a)),repeat=2):
            p,P,K,s,t=_pair(a[k],a[l],R[i],R[j]);v=w[k]*w[l]
            attraction=-sum(2*math.pi/p*K*_boys(p*np.dot(P-C,P-C)) for C in R)
            S[i,j]+=v*s;H[i,j]+=v*(t+attraction);D[:,i,j]+=v*s*P
            ps.append((p,P,K,v))
        pairs[i,j]=ps
    for i,j,k,l in product(range(n),repeat=4):
        G[i,j,k,l]=sum(v*z*2*math.pi**2.5/(p*q*math.sqrt(p+q))*K*L*_boys(p*q/(p+q)*np.dot(P-Q,P-Q)) for p,P,K,v in pairs[i,j] for q,Q,L,z in pairs[k,l])
    nuclear=sum(1/np.linalg.norm(R[i]-R[j]) for i,j in product(range(n),repeat=2) if i<j)
    return {"overlap":S,"core":H,"eri":G,"position_integrals":D,"nuclear_energy":float(nuclear),"coordinates_bohr":R,"units":"hartree","basis":"STO-3G hydrogen" if tuple(exponents)==STO3G_EXPONENTS and tuple(coefficients)==STO3G_COEFFICIENTS else "caller s-contraction"}

def h2_integrals(distance=.74,*,units="angstrom",**options):
    if type(distance) not in (float,int) or not np.isfinite(distance) or distance<=0:raise ValidationError("positive finite bond length required")
    return hydrogen_integrals([[0,0,-distance/2],[0,0,distance/2]],units=units,**options)

def _solve(I):
    r=rhf(I["core"],I["overlap"],I["eri"],2,nuclear_energy=I["nuclear_energy"])
    if not r["converged"]:raise ValidationError("RHF did not converge")
    return r

def h2_model(distance=.74,*,units="angstrom",**options):
    I=h2_integrals(distance,units=units,**options);r=_solve(I);C=r["coefficients"]
    h=C.T@I["core"]@C;g=np.einsum("pi,qj,rk,sl,pqrs->ijkl",C,C,C,C,I["eri"],optimize=True)
    # Spin orbitals ordered spatial*2+spin; chemist ERI (pr|qs) in h2body.
    hs=np.zeros((4,4));gs=np.zeros((4,)*4)
    for p,q in product(range(4),repeat=2):
        if p%2==q%2:hs[p,q]=h[p//2,q//2]
    for p,q,u,v in product(range(4),repeat=4):
        if p%2==u%2 and q%2==v%2:gs[p,q,u,v]=g[p//2,u//2,q//2,v//2]
    m=molecular_terms(hs,gs,constant=I["nuclear_energy"]);f=fci(4,2,m["terms"])
    jw=hermitian_pauli(4,m["terms"])
    dipole=I["coordinates_bohr"].sum(axis=0)-np.einsum("ij,kij->k",r["density"],I["position_integrals"])
    return {"distance":distance,"distance_units":units,"basis":I["basis"],"energy_units":"hartree","electrons":2,"active_spin_orbitals":[0,1,2,3],"nuclear_repulsion":I["nuclear_energy"],"constant_in_terms":m["constant_in_terms"],"rhf_energy":r["energy"],"fci_energy":f["ground_energy"],"sector_basis":f["basis"],"sector_energies":f["energies"],"qubit_hamiltonian":jw,"dipole_au":dipole,"integrals":I,"rhf":r,"fermionic_terms":m["terms"]}

def h2_from_xyz(text):
    d=read_xyz(text,max_atoms=2)
    if d["symbols"]!=["H","H"]:raise ValidationError("H2 XYZ required")
    return h2_model(float(np.linalg.norm(d["positions"][0]-d["positions"][1])))

def h2_response(distance=.74,*,parameter="distance",index=0,step=1e-4,units="angstrom"):
    """Stationary RHF response with central integral derivatives and Pulay overlap
    term. Independent energy finite difference reported; not analytic integral derivatives.
    """
    if type(step) not in (float,int) or not np.isfinite(step) or not 1e-7<=step<=.005:raise ValidationError("response step")
    if parameter not in ("distance","exponent","coefficient") or type(index)!=int or not 0<=index<3:raise ValidationError("response parameter")
    def integrals(delta):
        a=list(STO3G_EXPONENTS);c=list(STO3G_COEFFICIENTS);R=distance
        if parameter=="distance":R+=delta
        elif parameter=="exponent":a[index]+=delta
        else:c[index]+=delta
        return h2_integrals(R,units=units,exponents=a,coefficients=c)
    base=integrals(0);r=_solve(base);plus=integrals(step);minus=integrals(-step)
    def derivative(k):return (plus[k]-minus[k])/(2*step)
    P=r["density"];C=r["coefficients"][:,:1];W=2*(C*r["orbital_energies"][:1])@C.T
    G=derivative("eri")
    response=float(np.sum(P*derivative("core"))+.5*np.einsum("pq,rs,pqrs",P,P,G)-.25*np.einsum("pq,rs,prqs",P,P,G)-np.sum(W*derivative("overlap"))+derivative("nuclear_energy"))
    ref=(_solve(plus)["energy"]-_solve(minus)["energy"])/(2*step)
    return {"response":response,"energy_finite_difference":ref,"absolute_error":abs(response-ref),"step":step,"parameter":parameter,"index":index,"method":"stationary RHF response, finite-difference integral derivatives incl. Pulay term"}

def fermion_encoding(n,terms,*,encoding="parity"):
    """Conjugate Jordan-Wigner by explicit reversible bit encoding circuit.
    Parity bit q = prefix XOR 0..q. Fenwick bit q = XOR of interval
    [q+1-lowbit(q+1),q]. Validated against small occupation basis.
    """
    from .quantum.circuit_ir import CircuitIR
    from .compiler_a9 import pauli_propagate
    if type(n)!=int or not 1<=n<=12 or encoding not in ("parity","fenwick"):raise ValidationError("bounded encoding required")
    c=CircuitIR(n)
    if encoding=="parity":
        for q in range(n-1):c.cx(q,q+1)
    else:
        for q in range(n):
            parent=q|(q+1)
            if parent<n:c.cx(q,parent)
    jw=hermitian_pauli(n,terms);out={}
    for label,coef in jw.terms.items():
        sign,w=pauli_propagate(c,label[::-1]);out[w[::-1]]=out.get(w[::-1],0)+sign*coef
    return {"hamiltonian":PauliSum(n,out),"encoding_circuit":c,"encoding":encoding}

def h2_from_sdf(text):
    """Restricted V2000 H2 molecule record, no property/bond guessing."""
    if not isinstance(text,str) or len(text)>65536:raise ValidationError("SDF text limit")
    l=text.splitlines()
    if len(l)<8 or "V2000" not in l[3]:raise ValidationError("V2000 record required")
    try:n,b=int(l[3][:3]),int(l[3][3:6])
    except ValueError as e:raise ValidationError("invalid atom/bond counts") from e
    if (n,b)!=(2,1) or len(l)<4+n+b+1:raise ValidationError("single H2 bond required")
    R=[]
    for row in l[4:6]:
        if row[31:34].strip()!="H":raise ValidationError("hydrogen only")
        try:R.append([float(row[i:i+10]) for i in (0,10,20)])
        except ValueError as e:raise ValidationError("bad atom coordinate") from e
    try:bond=[int(l[6][i:i+3]) for i in (0,3,6)]
    except ValueError as e:raise ValidationError("bad bond") from e
    if sorted(bond[:2])!=[1,2] or bond[2]!=1 or l[7].strip()!="M  END" or any(x.strip() not in ("","$$$$") for x in l[8:]):raise ValidationError("unsupported SDF content")
    return h2_model(float(np.linalg.norm(np.array(R[0])-R[1])))

def active_sector(n,electrons,terms,*,active,frozen_occupied=()):
    """Project onto a declared occupation subspace. Frozen excluded orbitals
    are empty except explicitly frozen occupied; no downfolded correlation.
    """
    from .quantum.chemistry import sector_hamiltonian
    active=tuple(active);frozen=tuple(frozen_occupied)
    if any(type(q)!=int or not 0<=q<n for q in active+frozen) or len(set(active+frozen))!=len(active+frozen) or not 0<=electrons-len(frozen)<=len(active):raise ValidationError("invalid frozen/active partition")
    basis,h=sector_hamiltonian(n,electrons,terms)
    mask=sum(1<<q for q in active);fmask=sum(1<<q for q in frozen)
    ix=[k for k,x in enumerate(basis) if x&~mask==fmask]
    if not ix:raise ValidationError("empty active sector")
    sub=h[np.ix_(ix,ix)];e=np.linalg.eigvalsh(sub)
    return {"occupation_basis":[basis[k] for k in ix],"hamiltonian":sub,"energies":e,"ground_energy":float(e[0]),"active_electrons":electrons-len(frozen),"method":"projected number-sector Hamiltonian; no dynamical downfolding"}

def h2_dipole_operators(model):
    I=model["integrals"];C=model["rhf"]["coefficients"]
    result=[]
    from .quantum.chemistry import one_body_terms
    for axis in range(3):
        op=-C.T@I["position_integrals"][axis]@C;spin=np.kron(op,np.eye(2))
        terms=one_body_terms(spin)+[(float(I["coordinates_bohr"][:,axis].sum()),())]
        result.append(hermitian_pauli(4,terms))
    return result
