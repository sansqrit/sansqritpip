"""Bounded quantum information and channel-reference measures."""
import numpy as np
from ..errors import ValidationError,ResourceLimitExceeded
from .information import density,entropy,partial_trace,negativity
from .observables import PauliSum

def _rho(x):
    if np.asarray(x).ndim not in (1,2) or np.asarray(x).shape[0]>256:raise ResourceLimitExceeded("density dimension budget")
    return density(x)

def renyi_entropy(state,alpha):
    if not np.isfinite(alpha) or alpha<0:raise ValidationError("finite nonnegative Renyi order required")
    rho=_rho(state);p=np.clip(np.linalg.eigvalsh(rho),0,1);p=p[p>1e-14]
    if alpha==1:return entropy(rho)
    if alpha==0:return float(np.log2(len(p)))
    return float(np.log2(np.sum(p**alpha))/(1-alpha))

def relative_entropy(a,b):
    """Quantum relative entropy in bits; infinite if support is not contained."""
    x,y=_rho(a),_rho(b)
    if x.shape!=y.shape:raise ValidationError("density dimension mismatch")
    ev,q=np.linalg.eigh(y);weights=np.real(np.diag(q.conj().T@x@q));zero=ev<=1e-13
    if weights[zero].sum()>1e-10:return float("inf")
    return float(-entropy(x)-np.sum(weights[~zero]*np.log2(ev[~zero])))

def holevo(states,probabilities):
    vals=[_rho(x) for x in states];p=np.asarray(probabilities,float)
    if not vals or len(vals)>256 or p.shape!=(len(vals),) or np.any(p<0) or not np.isfinite(p).all() or not np.isclose(p.sum(),1) or any(r.shape!=vals[0].shape for r in vals):raise ValidationError("invalid ensemble")
    return float(entropy(sum(w*r for w,r in zip(p,vals)))-sum(w*entropy(r) for w,r in zip(p,vals)))

def conditional_entropy(state,keep):
    r=_rho(state);return float(entropy(r)-entropy(partial_trace(r,keep)))

def logarithmic_negativity(state,keep):
    return float(np.log2(1+2*negativity(_rho(state),keep)))

def helstrom(a,b,prior=.5):
    x,y=_rho(a),_rho(b)
    if x.shape!=y.shape or not 0<=prior<=1:raise ValidationError("invalid state discrimination")
    h=prior*x-(1-prior)*y;e,v=np.linalg.eigh(h);proj=v[:,e>0]@v[:,e>0].conj().T
    return {"success_probability":float((1+sum(abs(e)))/2),"effect_a":proj,"effect_b":np.eye(len(e))-proj}

def quantum_fisher_unitary(state,generator):
    r=_rho(state);h=np.asarray(generator,complex)
    if h.shape!=r.shape or not np.isfinite(h).all() or not np.allclose(h,h.conj().T):raise ValidationError("Hermitian generator required")
    e,v=np.linalg.eigh(r);g=v.conj().T@h@v;den=e[:,None]+e[None,:];num=(e[:,None]-e[None,:])**2
    return float(2*np.sum(np.divide(num,den,out=np.zeros_like(den),where=den>1e-14)*abs(g)**2))

def chsh(state,observables):
    r=_rho(state);ops=[np.asarray(o,complex) for o in observables]
    if r.shape!=(4,4) or len(ops)!=4 or any(x.shape!=(2,2) or not np.allclose(x,x.conj().T) or not np.allclose(x@x,np.eye(2)) for x in ops):raise ValidationError("two-qubit CHSH and dichotomic local operators required")
    a,b,c,d=ops;h=np.kron(a,c+d)+np.kron(b,c-d);s=float(np.trace(r@h).real)
    return {"value":s,"absolute_value":abs(s),"violates_classical_bound":abs(s)>2+1e-9}

def phase_damping(probability):
    p=float(probability)
    if not 0<=p<=1:raise ValidationError("probability outside [0,1]")
    return [np.sqrt(1-p)*np.eye(2),np.sqrt(p)*np.diag([1,0]),np.sqrt(p)*np.diag([0,1])]

def graph_state(n,edges):
    from .circuit_ir import CircuitIR
    if type(n)!=int or not 1<=n<=500 or len(edges)>10000:raise ValidationError("bounded graph state")
    c=CircuitIR(n)
    for q in range(n):c.h(q)
    seen=set()
    for a,b in edges:
        if type(a)!=int or type(b)!=int or not 0<=a<n or not 0<=b<n or a==b or tuple(sorted((a,b))) in seen:raise ValidationError("invalid or duplicate graph edge")
        seen.add(tuple(sorted((a,b))));c.cz(a,b)
    return c
