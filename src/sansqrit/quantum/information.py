"""Bounded dense quantum information, channel and open-system reference tools.

Qubit 0 is the least significant basis bit. Channel Choi matrices are
unnormalized, column-vectorized (output index fastest).
"""
from __future__ import annotations
import numpy as np
from scipy.linalg import expm
from ..errors import ValidationError, ResourceLimitExceeded

def _matrix(x,*,max_dim=256):
    a=np.asarray(x,complex)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or not a.size or not np.isfinite(a).all():raise ValidationError("finite square matrix required")
    if len(a)>max_dim:raise ResourceLimitExceeded("matrix dimension budget")
    return a

def density(state):
    a=np.asarray(state,complex)
    if a.ndim==1:
        if not 1<=len(a)<=256:raise ResourceLimitExceeded("density dimension budget")
        if not np.isfinite(a).all() or not np.isclose(np.vdot(a,a),1,atol=1e-9):raise ValidationError("state must be normalized")
        return np.outer(a,a.conj())
    a=_matrix(a)
    if not np.allclose(a,a.conj().T,atol=1e-9) or not np.isclose(np.trace(a),1,atol=1e-9) or np.linalg.eigvalsh(a).min()<-1e-9:raise ValidationError("not a density operator")
    return a

def _wires(d,keep):
    n=d.bit_length()-1
    if d!=1<<n:raise ValidationError("dimension must be a power of two")
    keep=tuple(keep)
    if len(set(keep))!=len(keep) or any(type(q)!=int or not 0<=q<n for q in keep):raise ValidationError("invalid subsystem")
    # specified keep order is most significant to least significant
    return n,keep,tuple(q for q in reversed(range(n)) if q not in keep)

def partial_trace(state,keep):
    r=density(state);n,k,t=_wires(len(r),keep)
    axes=[n-1-q for q in k+t];a=r.reshape((2,)*(2*n)).transpose(axes+[n+x for x in axes])
    return np.trace(a.reshape(1<<len(k),1<<len(t),1<<len(k),1<<len(t)),axis1=1,axis2=3)

def entropy(state):
    p=np.linalg.eigvalsh(density(state));p=p[p>1e-14];return float(-p@np.log2(p))

def mutual_information(state,a,b):
    a,b=tuple(a),tuple(b)
    if set(a)&set(b):raise ValidationError("subsystems must be disjoint")
    return max(0.,entropy(partial_trace(state,a))+entropy(partial_trace(state,b))-entropy(partial_trace(state,a+b)))

def _sqrt_psd(x):
    w,v=np.linalg.eigh((x+x.conj().T)/2)
    return (v*np.sqrt(np.maximum(w,0)))@v.conj().T

def fidelity(a,b):
    a,b=density(a),density(b)
    if a.shape!=b.shape:raise ValidationError("dimension mismatch")
    s=_sqrt_psd(a);return float(np.clip(np.trace(_sqrt_psd(s@b@s)).real**2,0,1))

def concurrence(state):
    r=density(state)
    if r.shape!=(4,4):raise ValidationError("concurrence requires two qubits")
    y=np.array([[0,-1j],[1j,0]]);yy=np.kron(y,y);s=_sqrt_psd(r)
    e=np.sqrt(np.maximum(np.linalg.eigvalsh(s@yy@r.conj()@yy@s),0))[::-1]
    return float(np.clip(e[0]-sum(e[1:]),0,1))

def schmidt(state,keep):
    a=np.asarray(state,complex)
    if a.ndim!=1:raise ValidationError("Schmidt decomposition requires pure vector")
    n,k,t=_wires(len(a),keep);density(a)
    m=a.reshape((2,)*n).transpose([n-1-q for q in k+t]).reshape(1<<len(k),-1)
    u,s,vh=np.linalg.svd(m,full_matrices=False)
    return u,s,vh

def kraus_to_choi(kraus):
    ks=[_matrix(k,max_dim=16) for k in kraus]
    if not ks or len(ks)>256 or any(k.shape!=ks[0].shape for k in ks):raise ValidationError("invalid Kraus operators")
    if not np.allclose(sum(k.conj().T@k for k in ks),np.eye(len(ks[0])),atol=1e-8):raise ValidationError("channel not trace preserving")
    vs=[k.reshape(-1,order='F') for k in ks]
    return sum(np.outer(v,v.conj()) for v in vs)

def choi_to_kraus(choi):
    j=_matrix(choi);d=int(np.sqrt(len(j)))
    if len(j)!=d*d or not np.allclose(j,j.conj().T):raise ValidationError("invalid Choi shape/hermiticity")
    w,v=np.linalg.eigh(j)
    if w.min()<-1e-9:raise ValidationError("channel not completely positive")
    ks=[(v[:,i]*np.sqrt(w[i])).reshape(d,d,order='F') for i in range(len(w)) if w[i]>1e-12]
    kraus_to_choi(ks)
    return ks

def apply_channel(state,kraus):
    r=density(state);ks=list(kraus);j=kraus_to_choi(ks)
    if j.shape!=(len(r)**2,len(r)**2):raise ValidationError("channel dimension mismatch")
    return density(sum(k@r@np.asarray(k).conj().T for k in map(np.asarray,ks)))

def process_fidelity(choi_a,choi_b):
    choi_to_kraus(choi_a);choi_to_kraus(choi_b)
    a,b=np.asarray(choi_a),np.asarray(choi_b)
    return fidelity(a/np.trace(a),b/np.trace(b))

def pauli_transfer(kraus):
    from itertools import product
    from .matrices import pauli_string_matrix
    ks=list(map(np.asarray,kraus));kraus_to_choi(ks);d=len(ks[0]);n=d.bit_length()-1
    if d!=1<<n or n>3:raise ResourceLimitExceeded("Pauli transfer limit: 3 qubits")
    labels=[''.join(p) for p in product('IXYZ',repeat=n)]
    ps=[pauli_string_matrix(p) for p in labels]
    vals=np.asarray([[np.trace(a@sum(k@b@k.conj().T for k in ks)).real/d for b in ps] for a in ps])
    return labels,vals

def povm_probabilities(state,effects):
    r=density(state);eff=[_matrix(e) for e in effects]
    if not eff or any(e.shape!=r.shape or not np.allclose(e,e.conj().T) or np.linalg.eigvalsh(e).min()<-1e-9 for e in eff) or not np.allclose(sum(eff),np.eye(len(r))):raise ValidationError("invalid POVM")
    p=np.array([np.trace(e@r).real for e in eff]);p=np.maximum(p,0);return p/p.sum()

def lindblad(state,hamiltonian,jumps,time):
    r=density(state);h=_matrix(hamiltonian,max_dim=16)
    if h.shape!=r.shape or not np.allclose(h,h.conj().T) or not np.isfinite(time) or time<0:raise ValidationError("invalid Lindblad evolution")
    d=len(h);i=np.eye(d);L=-1j*(np.kron(i,h)-np.kron(h.T,i))
    for jump in jumps:
        a=_matrix(jump,max_dim=16)
        if a.shape!=h.shape:raise ValidationError("jump dimension mismatch")
        b=a.conj().T@a;L+=np.kron(a.conj(),a)-.5*(np.kron(i,b)+np.kron(b.T,i))
    out=(expm(time*L)@r.reshape(-1,order='F')).reshape(d,d,order='F')
    return density((out+out.conj().T)/2)

def negativity(state,keep):
    r=density(state);n,k,_=_wires(len(r),keep);axes=list(range(2*n))
    for q in k:
        a=n-1-q;axes[a],axes[n+a]=axes[n+a],axes[a]
    t=r.reshape((2,)*(2*n)).transpose(axes).reshape(r.shape)
    return float(max(0,-np.minimum(np.linalg.eigvalsh(t),0).sum()))

def amplitude_damping(gamma):
    if not np.isfinite(gamma) or not 0<=gamma<=1:raise ValidationError("gamma must be a probability")
    return [np.diag([1,np.sqrt(1-gamma)]),np.array([[0,np.sqrt(gamma)],[0,0]])]

def pauli_product(a,b):
    """Multiply two equal-width Pauli words; return complex phase and resulting word."""
    if not a or len(a)!=len(b) or set(a+b)-set("IXYZ"):raise ValidationError("invalid Pauli words")
    pairs={("X","Y"):(1j,"Z"),("Y","Z"):(1j,"X"),("Z","X"):(1j,"Y")}
    phase=1+0j;out=[]
    for x,y in zip(a,b):
        if x=="I":out.append(y)
        elif y=="I":out.append(x)
        elif x==y:out.append("I")
        elif (x,y) in pairs:p,z=pairs[x,y];phase*=p;out.append(z)
        else:p,z=pairs[y,x];phase*=-p;out.append(z)
    return phase,"".join(out)

def operator_product(a,b,*,max_terms=100000):
    """Multiply sparse Pauli coefficient dictionaries, allowing non-Hermitian output."""
    if len(a)*len(b)>max_terms:raise ResourceLimitExceeded("Pauli product term budget")
    out={}
    for x,c in a.items():
        for y,d in b.items():
            if not np.isfinite(c) or not np.isfinite(d):raise ValidationError("nonfinite coefficient")
            phase,z=pauli_product(x,y);out[z]=out.get(z,0)+phase*c*d
    return {z:v for z,v in out.items() if v}

def commutator(a,b):
    ab=operator_product(a,b);ba=operator_product(b,a)
    return {k:ab.get(k,0)-ba.get(k,0) for k in ab.keys()|ba.keys() if ab.get(k,0)!=ba.get(k,0)}
