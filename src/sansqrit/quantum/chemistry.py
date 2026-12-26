"""Small, inspectable electronic-structure workflows from caller-supplied integrals.

No basis integral generator or external chemistry solver is bundled. All
reference calculations are bounded and use atomic units as declared by caller.
Mode 0 is the least significant occupation bit.
"""
from __future__ import annotations
import math,itertools
import numpy as np
from scipy.linalg import eigh
from ..errors import ValidationError,ResourceLimitExceeded
from .information import operator_product
from .observables import PauliSum

def _word(n,ops):
    p=["I"]*n
    for i,x in ops:p[n-1-i]=x
    return "".join(p)

def jordan_wigner(n,terms,*,max_terms=100000):
    """Map (coefficient, [(mode, creation_bool), ...]) products in written order."""
    if type(n)!=int or not 1<=n<=64:raise ValidationError("fermion mode count 1..64 required")
    out={};work=0
    for coef,ops in terms:
        if not np.isfinite(coef):raise ValidationError("nonfinite fermion coefficient")
        ops=list(ops);acc={"I"*n:complex(coef)}
        for mode,create in ops:
            if type(mode)!=int or not 0<=mode<n or type(create)!=bool:raise ValidationError("invalid ladder operator")
            z=[(i,"Z") for i in range(mode)]
            ladder={_word(n,z+[(mode,"X")]):.5,_word(n,z+[(mode,"Y")]):-0.5j if create else .5j}
            work+=len(acc)*2
            if work>max_terms:raise ResourceLimitExceeded("fermion mapping term budget")
            acc=operator_product(acc,ladder,max_terms=max_terms)
        for p,v in acc.items():out[p]=out.get(p,0)+v
        if len(out)>max_terms:raise ResourceLimitExceeded("fermion mapping output budget")
    return {p:v for p,v in out.items() if v}

def hermitian_pauli(n,terms,*,tol=1e-10):
    p=jordan_wigner(n,terms)
    if any(abs(v.imag)>tol for v in p.values()):raise ValidationError("fermion operator is not Hermitian")
    return PauliSum(n,{k:float(v.real) for k,v in p.items()})

def active_space(n,electrons,orbitals):
    """Validate caller-selected active spin-orbital set (no automatic freezing)."""
    orbitals=tuple(orbitals)
    if type(n)!=int or type(electrons)!=int or n<1 or len(set(orbitals))!=len(orbitals) or any(type(q)!=int or not 0<=q<n for q in orbitals) or not 0<=electrons<=len(orbitals):raise ValidationError("invalid active space")
    return {"spin_orbitals":orbitals,"active_electrons":electrons,"n_active":len(orbitals)}

def sector_hamiltonian(n,electrons,terms,*,max_dim=512,max_work=5000000):
    """Construct a number-conserving sector reference directly in occupation basis."""
    if type(n)!=int or type(electrons)!=int or not 1<=n<=24 or not 0<=electrons<=n:raise ValidationError("invalid occupation sector")
    d=math.comb(n,electrons)
    if d>max_dim:raise ResourceLimitExceeded("FCI sector dimension budget")
    terms=[(complex(c),tuple(ops)) for c,ops in terms]
    if d*sum(max(1,len(ops)) for _,ops in terms)>max_work:raise ResourceLimitExceeded("FCI work budget")
    for c,ops in terms:
        if not np.isfinite(c) or any(type(i)!=int or not 0<=i<n or type(create)!=bool for i,create in ops) or sum(1 if create else -1 for _,create in ops)!=0:raise ValidationError("invalid number-conserving fermion terms")
    basis=[sum(1<<q for q in qs) for qs in itertools.combinations(range(n),electrons)];basis.sort();index={v:i for i,v in enumerate(basis)}
    h=np.zeros((d,d),complex)
    for j,x in enumerate(basis):
        for coef,ops in terms:
            y=x;c=coef
            for q,create in reversed(ops):
                occupied=(y>>q)&1
                if occupied==int(create):c=0;break
                if (y&((1<<q)-1)).bit_count()&1:c=-c
                y^=1<<q
            if c:h[index[y],j]+=c
    if not np.allclose(h,h.conj().T,atol=1e-10):raise ValidationError("sector Hamiltonian not Hermitian")
    return basis,h

def fci(n,electrons,terms,*,constant=0.0,units="hartree"):
    if not np.isfinite(constant) or units not in {"hartree","eV","dimensionless"}:raise ValidationError("invalid energy convention")
    basis,h=sector_hamiltonian(n,electrons,terms);e,v=np.linalg.eigh(h)
    return {"basis":basis,"energies":e+constant,"eigenvectors":v,"ground_energy":float(e[0]+constant),"units":units,"dimension":len(basis),"method":"number-sector exact classical diagonalization"}

def hubbard_terms(sites,edges,hopping,interaction):
    """Spinful Hubbard: -t(c†_iσ c_jσ+h.c.) + U n_i↑n_i↓."""
    if type(sites)!=int or not 1<=sites<=12 or not np.isfinite([hopping,interaction]).all():raise ValidationError("invalid Hubbard parameters")
    seen=set();terms=[]
    for a,b in edges:
        if not 0<=a<sites or not 0<=b<sites or a==b or tuple(sorted((a,b))) in seen:raise ValidationError("invalid/repeated lattice edge")
        seen.add(tuple(sorted((a,b))))
        for spin in (0,1):
            i,j=2*a+spin,2*b+spin
            terms.extend([(-hopping,((i,True),(j,False))),(-hopping,((j,True),(i,False)))])
    for i in range(sites):
        x,y=2*i,2*i+1;terms.append((interaction,((x,True),(x,False),(y,True),(y,False))))
    return terms

def read_xyz(text,*,max_atoms=1000):
    """Strict XYZ text in angstrom; no network/file dereferencing."""
    lines=text.splitlines()
    try:n=int(lines[0].strip())
    except (IndexError,ValueError) as e:raise ValidationError("invalid XYZ header") from e
    if not 1<=n<=max_atoms or len(lines)!=n+2:raise ValidationError("XYZ atom count mismatch")
    from re import fullmatch
    atoms=[];coords=[]
    for line in lines[2:]:
        p=line.split()
        if len(p)!=4 or not fullmatch(r"[A-Z][a-z]?",p[0]):raise ValidationError("invalid XYZ atom record")
        try:r=[float(v) for v in p[1:]]
        except ValueError as e:raise ValidationError("invalid XYZ coordinate") from e
        if not np.isfinite(r).all():raise ValidationError("nonfinite XYZ coordinate")
        atoms.append(p[0]);coords.append(r)
    return {"symbols":atoms,"positions":np.asarray(coords),"units":"angstrom","comment":lines[1]}

def rhf(core,overlap,eri,electrons,*,nuclear_energy=0.0,max_iter=100,tol=1e-9,damping=.25):
    """Closed-shell restricted Hartree-Fock from real AO tensors.

    ERI convention (pq|rs), all energies hartree; overlap positive definite.
    No integral generation/analytic nuclear gradients. Returns convergence flag.
    """
    h,s,g=map(lambda x:np.asarray(x,float),(core,overlap,eri))
    if h.ndim!=2 or h.shape[0]!=h.shape[1] or not 1<=len(h)<=24:raise ValidationError("invalid AO dimension")
    n=len(h)
    if s.shape!=h.shape or g.shape!=(n,)*4 or not all(np.isfinite(x).all() for x in (h,s,g)) or not np.isfinite(nuclear_energy) or not np.allclose(h,h.T) or not np.allclose(s,s.T):raise ValidationError("invalid integral tensors")
    if not np.allclose(g,g.transpose(1,0,2,3)) or not np.allclose(g,g.transpose(0,1,3,2)) or not np.allclose(g,g.transpose(2,3,0,1)):raise ValidationError("invalid ERI symmetry")
    if type(electrons)!=int or electrons%2 or not 0<electrons<=2*n or not 0<=damping<1 or not 1<=max_iter<=1000 or not np.isfinite(tol) or tol<=0:raise ValidationError("invalid closed-shell SCF options")
    if np.linalg.eigvalsh(s).min()<1e-10:raise ValidationError("ill-conditioned AO overlap")
    _,c=eigh(h,s);occ=electrons//2;p=2*c[:,:occ]@c[:,:occ].T;history=[];last=None
    def fock(p):return h+np.einsum("rs,pqrs->pq",p,g)-.5*np.einsum("rs,prqs->pq",p,g)
    for it in range(max_iter):
        f=fock(p);eps,c=eigh(f,s);pn=2*c[:,:occ]@c[:,:occ].T
        res=float(np.linalg.norm(pn-p));p=(1-damping)*pn+damping*p
        e=float(.5*np.sum(p*(h+fock(p)))+nuclear_energy);history.append(e)
        if last is not None and abs(e-last)<tol and res<tol:
            p=pn;f=fock(p);eps,c=eigh(f,s)
            return {"energy":float(.5*np.sum(p*(h+f))+nuclear_energy),"density":p,"orbital_energies":eps,"coefficients":c,"converged":True,"iterations":it+1,"history":history,"units":"hartree"}
        last=e
    return {"energy":e,"density":p,"orbital_energies":eps,"coefficients":c,"converged":False,"iterations":max_iter,"history":history,"units":"hartree"}

def one_body_terms(matrix):
    a=np.asarray(matrix,complex)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or not np.isfinite(a).all() or not np.allclose(a,a.conj().T):raise ValidationError("Hermitian one-body integral matrix required")
    return [(complex(a[i,j]),((int(i),True),(int(j),False))) for i,j in zip(*np.nonzero(a))]

def molecular_terms(one_body,two_body,*,constant=0.0,units="hartree"):
    """Caller-supplied spin-orbital integrals: h[p,q], g[p,q,r,s].
    H = sum h[p,q] a†p a_q + 1/2 sum g[p,q,r,s] a†p a†q a_s a_r + constant.
    No AO-to-MO transformation or integral-generation guarantee.
    """
    h=np.asarray(one_body,complex);g=np.asarray(two_body,complex)
    if h.ndim!=2 or h.shape[0]!=h.shape[1] or not 1<=len(h)<=10 or g.shape!=(len(h),)*4 or not np.isfinite(g).all() or not np.isfinite(constant) or units not in {"hartree","eV"}:raise ValidationError("invalid molecular integrals")
    terms=one_body_terms(h)
    for p,q,r,s in zip(*np.nonzero(g)):terms.append((.5*g[p,q,r,s],((int(p),True),(int(q),True),(int(s),False),(int(r),False))))
    if constant:terms.append((constant,()))
    return {"n_modes":len(h),"terms":terms,"constant_in_terms":float(constant),"units":units,"convention":"explicit spin-orbital h,pq and g,pqrs; coefficient 1/2; no integral generator"}
