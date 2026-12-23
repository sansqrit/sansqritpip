"""Mixed-radix local-state reference and truncated photonic operators."""
from math import prod
import numpy as np
from scipy.linalg import expm
from .errors import ValidationError, ResourceLimitExceeded

def shift(d):
    if type(d)!=int or not 2<=d<=256:raise ValidationError("dimension must be 2..256")
    return np.roll(np.eye(d,dtype=complex),1,axis=0)

def clock(d):
    if type(d)!=int or not 2<=d<=256:raise ValidationError("dimension must be 2..256")
    return np.diag(np.exp(2j*np.pi*np.arange(d)/d))

def fourier(d):
    if type(d)!=int or not 2<=d<=256:raise ValidationError("dimension must be 2..256")
    return np.exp(2j*np.pi*np.outer(np.arange(d),np.arange(d))/d)/np.sqrt(d)

class QuditState:
    """First subsystem is the most significant mixed-radix axis."""
    def __init__(self,dimensions,*,max_elements=1<<20):
        self.dimensions=tuple(dimensions)
        if not self.dimensions or any(type(d)!=int or d<2 for d in self.dimensions):raise ValidationError("invalid subsystem dimensions")
        if prod(self.dimensions)>max_elements or len(self.dimensions)>30:raise ResourceLimitExceeded("mixed-radix state budget")
        from .planner_a31 import enter
        enter("levels",len(self.dimensions),bytes_needed=16*prod(self.dimensions))
        self.state=np.zeros(prod(self.dimensions),complex);self.state[0]=1
    def apply(self,matrix,subsystems):
        qs=tuple(subsystems)
        if not qs or len(set(qs))!=len(qs) or any(type(q)!=int or not 0<=q<len(self.dimensions) for q in qs):raise ValidationError("invalid subsystems")
        ds=tuple(self.dimensions[q] for q in qs);n=prod(ds)
        if n>256:raise ResourceLimitExceeded("local unitary dimension budget")
        u=np.asarray(matrix,complex)
        if u.shape!=(n,n) or not np.isfinite(u).all() or not np.allclose(u.conj().T@u,np.eye(n),atol=1e-9,rtol=0):raise ValidationError("invalid local unitary")
        rest=tuple(q for q in range(len(self.dimensions)) if q not in qs);order=qs+rest
        t=self.state.reshape(self.dimensions).transpose(order)
        self.state=(u@t.reshape(n,-1)).reshape(t.shape).transpose(np.argsort(order)).reshape(-1)
        return self
    def probabilities(self):return abs(self.state)**2

def annihilation(cutoff):
    if type(cutoff)!=int or not 2<=cutoff<=128:raise ValidationError("cutoff must be 2..128")
    return np.diag(np.sqrt(np.arange(1,cutoff)),1).astype(complex)

def beamsplitter(cutoff,theta):
    if type(cutoff)!=int or not 2<=cutoff<=16 or not np.isfinite(theta):raise ValidationError("bounded cutoff 2..16 and finite angle required")
    a=annihilation(cutoff);b=np.kron(np.eye(cutoff),a);a=np.kron(a,np.eye(cutoff))
    return expm(theta*(a.conj().T@b-a@b.conj().T))

def squeezing(cutoff,r):
    if not np.isfinite(r):raise ValidationError("invalid squeezing strength")
    a=annihilation(cutoff);aa=a@a
    return expm(r/2*(aa-aa.conj().T))

def cutoff_population(state,cutoff,modes):
    """Population of any highest retained Fock level; warning diagnostic, not error bound."""
    if type(cutoff)!=int or cutoff<2 or type(modes)!=int or modes<1 or modes>30:raise ValidationError("invalid Fock dimensions")
    p=abs(np.asarray(state,complex))**2
    if p.size!=cutoff**modes or not np.isfinite(p).all() or not np.isclose(p.sum(),1):raise ValidationError("normalized Fock state required")
    t=p.reshape((cutoff,)*modes)
    return float(np.clip(1-t[(slice(0,-1),)*modes].sum(),0,1))
