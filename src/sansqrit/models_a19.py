"""Typed bounded mixed-radix circuits and independently checked Fock convergence."""
import math
import numpy as np
from .qudit_a8 import QuditState,shift,clock,fourier,beamsplitter,squeezing,cutoff_population
from .errors import ValidationError,ResourceLimitExceeded

class QuditCircuit:
    """Validated local gates, ordered subsystem dimensions, exact state or sample.
    No qubit-only SDK export is implied."""
    def __init__(self,dimensions,*,max_elements=1<<18):
        if type(max_elements)!=int or not 2<=max_elements<=1<<20:raise ResourceLimitExceeded("mixed radix state budget")
        self.dimensions=QuditState(dimensions,max_elements=max_elements).dimensions;self.max_elements=max_elements;self._steps=[];self._bytes=0;self._work=0
    def append(self,matrix,subsystems):
        if len(self._steps)>=10000:raise ResourceLimitExceeded("gate count")
        qs=tuple(subsystems)
        if not qs or len(set(qs))!=len(qs) or any(type(q)!=int or not 0<=q<len(self.dimensions) for q in qs):raise ValidationError("invalid subsystems")
        d=math.prod(self.dimensions[q] for q in qs)
        if d>256:raise ResourceLimitExceeded("local gate size")
        work=d*math.prod(self.dimensions)
        if self._bytes+16*d*d>64*1024**2 or self._work+work>200_000_000:raise ResourceLimitExceeded("circuit matrix memory or state contraction work budget")
        u=np.array(matrix,complex,copy=True)
        if u.shape!=(d,d) or not np.isfinite(u).all() or not np.allclose(u.conj().T@u,np.eye(d),atol=1e-9,rtol=0):raise ValidationError("invalid local gate")
        u.setflags(write=False);self._steps.append((u,qs));self._bytes+=u.nbytes;self._work+=work;return self
    def then(self,other):
        if not isinstance(other,QuditCircuit) or other.dimensions!=self.dimensions:raise ValidationError("incompatible register")
        c=QuditCircuit(self.dimensions,max_elements=self.max_elements)
        for u,q in self._steps+other._steps:c.append(u,q)
        return c
    def statevector(self):
        s=QuditState(self.dimensions,max_elements=self.max_elements)
        for u,q in self._steps:s.apply(u,q)
        return s.state.copy()
    def sample(self,shots=1024,seed=0):
        if type(shots)!=int or not 1<=shots<=100000 or type(seed)!=int or seed<0:raise ValidationError("sample budget")
        p=abs(self.statevector())**2;r=np.random.default_rng(seed).multinomial(shots,p/p.sum())
        return {tuple(map(int,np.unravel_index(i,self.dimensions))):int(k) for i,k in enumerate(r) if k}
    def resources(self):
        return {"dimensions":self.dimensions,"state_elements":math.prod(self.dimensions),"state_bytes":16*math.prod(self.dimensions),"gates":len(self._steps),"gate_matrix_bytes":sum(u.nbytes for u,_ in self._steps)}

def fock_convergence(*,theta=.41,r=.55,photons=3,cutoffs=(4,6,8,12,16)):
    """Analytic binomial splitter with |n,0>, squeezed-vacuum infinite Fock
    probabilities (including omitted tail), vs exact finite-cutoff evolution."""
    if type(photons)!=int or not 1<=photons<=6 or not np.isfinite(theta) or not 0<=abs(r)<=1 or not 2<=len(cutoffs)<=8 or any(type(d)!=int or not 2<=d<=16 for d in cutoffs) or tuple(cutoffs)!=tuple(sorted(set(cutoffs))):raise ValidationError("Fock benchmark settings")
    rows=[]
    for d in cutoffs:
        if d<=photons:continue
        u=beamsplitter(d,theta);s=abs(u[:,photons*d])**2;ref=np.zeros(d*d)
        for k in range(photons+1):ref[k*d+photons-k]=math.comb(photons,k)*np.cos(theta)**(2*k)*np.sin(theta)**(2*(photons-k))
        v=squeezing(d,r)[:,0];p=abs(v)**2;exact=np.zeros(d)
        for n in range(d//2+1):
            if 2*n<d:exact[2*n]=math.comb(2*n,n)/4**n*np.tanh(r)**(2*n)/np.cosh(r)
        tail=max(0.,1-exact.sum())
        rows.append({"cutoff":d,"splitter_probability_l1":float(np.sum(abs(s-ref))),"splitter_norm_error":float(abs(s.sum()-1)),
            "squeezed_probability_tv_including_tail":float((np.sum(abs(p-exact))+tail)/2),"analytic_omitted_tail":float(tail),"highest_retained_population":cutoff_population(v,d,1),"squeezed_norm_error":float(abs(p.sum()-1)),"splitter_dense_bytes":u.nbytes})
    if len(rows)<2:raise ValidationError("at least two cutoffs above input photon number required")
    return {"rows":rows,"theta":theta,"r":r,"photons":photons,"scope":"ideal lossless photonic models; analytic vacuum reference only, not universal truncation certificate"}
