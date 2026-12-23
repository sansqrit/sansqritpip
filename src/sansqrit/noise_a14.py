"""Bounded calibrated noisy quantum trajectories with dynamic classical records."""
from __future__ import annotations
import math
from collections import Counter
import numpy as np
from .noise_a11 import NoiseModel
from .quantum.simulator import apply_matrix,instruction_matrix
from .compiler import _copy_validated
from .errors import ValidationError,ResourceLimitExceeded

def trajectories(c,model,*,shots=1000,seed=0,max_qubits=12,max_work=50_000_000):
    """Execute local Kraus jump sampling, measurement, reset and readout feedback.
    No density matrix allocation. Returns counts and sampling uncertainty.
    """
    c=_copy_validated(c);n=c.n_qubits
    if not isinstance(model,NoiseModel) or not c.is_bound():raise ValidationError("bound circuit and noise calibration required")
    if type(shots)!=int or not 1<=shots<=100000 or n>max_qubits or n>16 or c.n_clbits>64 or len(c)>10000:raise ResourceLimitExceeded("trajectory budget")
    if any(q>=n for q in model.readout):raise ValidationError("readout wire absent")
    from .planner_a31 import enter
    enter("noise",n)
    d=1<<n;ix=np.arange(d);work=0;gates={}
    for j,i in enumerate(c):
        if i.is_gate:
            if len(i.qubits)>6:raise ResourceLimitExceeded("local matrix budget")
            m=instruction_matrix(i);ks=model.channels.get(i.name,())
            if ks and ks[0].shape!=m.shape:raise ValidationError("gate noise dimension mismatch")
            gates[j]=(m,ks)
    # Upper workload model counts candidate local matrix applications, not actual flop/RAM.
    estimate=shots*d*(1+sum(1+len(gates[j][1]) if j in gates else max(1,len(i.qubits)) for j,i in enumerate(c)))
    if estimate>max_work:raise ResourceLimitExceeded("trajectory modeled work budget")
    rng=np.random.default_rng(seed);counts=Counter();tally=0
    def collapse(state,q):
        mask=(ix>>q)&1;probs=np.bincount(mask,weights=abs(state)**2,minlength=2);probs/=probs.sum()
        bit=int(rng.choice(2,p=probs));state=state*(mask==bit)/math.sqrt(probs[bit]);return state,bit
    def readout(q,bit):
        a=model.readout.get(q)
        return bit if a is None else int(rng.choice(2,p=a[:,bit]))
    measured=any(i.name=="measure" for i in c)
    for _ in range(shots):
        state=np.zeros(d,complex);state[0]=1;bits=0
        for j,i in enumerate(c):
            if i.condition and (bits>>i.condition[0])&1!=i.condition[1]:continue
            if i.name=="barrier":continue
            if i.name in ("measure","reset"):
                for k,q in enumerate(i.qubits):
                    state,b=collapse(state,q)
                    if i.name=="reset":
                        if b:state=state[ix^(1<<q)]
                    else:
                        cb=i.clbits[k];bits=(bits&~(1<<cb))|(readout(q,b)<<cb)
                continue
            m,ks=gates[j];state=apply_matrix(state,n,m,i.qubits)
            if ks:
                candidates=[apply_matrix(state,n,k,i.qubits) for k in ks]
                p=np.array([np.vdot(x,x).real for x in candidates]);total=p.sum()
                if not np.isclose(total,1,atol=1e-9):raise ValidationError("non-CPTP trajectory")
                k=int(rng.choice(len(p),p=p/total));state=candidates[k]/math.sqrt(p[k]);tally+=1
        if measured:key=format(bits,f"0{c.n_clbits}b")
        else:
            p=abs(state)**2;b=int(rng.choice(d,p=p/p.sum()))
            for q in model.readout:b=(b&~(1<<q))|(readout(q,(b>>q)&1)<<q)
            key=format(b,f"0{n}b")
        counts[key]+=1
    # Simultaneous Hoeffding bound across all possible outcomes (union bound).
    width=c.n_clbits if measured else n
    half=min(1.,math.sqrt((math.log(40)+width*math.log(2))/(2*shots)))
    return {"counts":dict(counts),"shots":shots,"seed":seed,"kraus_samples":tally,"simultaneous_95_halfwidth":half,"modeled_work":estimate,"scope":"seeded Monte Carlo gate-local CPTP trajectories, not hardware"}
