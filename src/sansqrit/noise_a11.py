"""Bounded calibrated density/instrument emulator with explicit measurement channels."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib,json,math
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .quantum.information import kraus_to_choi,density
from .quantum.simulator import instruction_matrix,apply_matrix
from .quantum.circuit_ir import CircuitIR,canonical_name
from .compiler_a10 import digest

def _assignment(x):
    a=np.asarray(x,float)
    if a.shape!=(2,2) or not np.isfinite(a).all() or np.any(a<0) or not np.allclose(a.sum(axis=0),1,atol=1e-10):raise ValidationError("readout requires 2x2 column-stochastic matrix")
    return a.copy()

class NoiseModel:
    """Local gate-dependent CPTP channels plus per-wire measurement confusion.

    Gate channels act on listed gate wires (matrix ordering follows CircuitIR).
    Readout errors alter the recorded classical bit, including feed-forward.
    Input is caller-supplied calibration, never a live hardware claim.
    """
    def __init__(self,*,calibration_id,source="synthetic",gate_channels=None,readout=None):
        if not isinstance(calibration_id,str) or not calibration_id or not isinstance(source,str) or not source:raise ValidationError("calibration provenance required")
        self.calibration_id=calibration_id;self.source=source
        self.channels={};self.readout={}
        for name,ops in (gate_channels or {}).items():
            g=canonical_name(name)
            if g in {"measure","reset","barrier"}:raise ValidationError("noise channel must follow a gate")
            ops=tuple(np.array(k,complex,copy=True) for k in ops)
            if not ops or len(ops)>64:raise ValidationError("bounded nonempty Kraus family required")
            kraus_to_choi(ops)
            for op in ops:op.flags.writeable=False
            self.channels[g]=ops
        for q,a in (readout or {}).items():
            if type(q)!=int or q<0:raise ValidationError("invalid calibration wire")
            a=_assignment(a);a.flags.writeable=False;self.readout[q]=a
    def manifest(self):
        payload={"calibration_id":self.calibration_id,"source":self.source,"gate_channels":{k:[{"real":m.real.tolist(),"imag":m.imag.tolist()} for m in v] for k,v in self.channels.items()},"readout":{str(q):a.tolist() for q,a in self.readout.items()}}
        payload["sha256"]=hashlib.sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest();return payload

def exact_noisy(c,model,*,max_qubits=6,max_branches=64,max_work=4_000_000,initial=None):
    """Exact (floating precision) unnormalized density branches by recorded bits.

    Resets use perfect physical measurement and conditional X; readout noise applies
    only to measurement records. Unmeasured outputs are sampled in computational basis.
    """
    from .compiler import _copy_validated
    c=_copy_validated(c)
    if not isinstance(model,NoiseModel) or not c.is_bound():raise ValidationError("bound circuit and NoiseModel required")
    n=c.n_qubits
    if n>min(max_qubits,6) or c.n_clbits>24 or len(c)>10000 or max_branches<1 or max_work<1:raise ResourceLimitExceeded("density instrument budget")
    if any(q>=n for q in model.readout):raise ValidationError("readout calibration wire not present")
    from .planner_a31 import enter
    enter("noise",n,bytes_needed=16<<2*n)
    d=1<<n;ix=np.arange(d);rho=np.zeros((d,d),complex);rho[0,0]=1
    if initial is not None:
        rho=density(initial)
        if rho.shape!=(d,d):raise ValidationError("initial state dimension differs")
    work=0
    def charge(mult=1):
        nonlocal work
        work+=mult*d*d
        if work>max_work:raise ResourceLimitExceeded("density modeled work limit")
    def transform(r,m,qs):
        charge(2)
        l=np.column_stack([apply_matrix(r[:,j],n,m,qs) for j in range(d)])
        return np.column_stack([apply_matrix(l.conj().T[:,j],n,m,qs) for j in range(d)]).conj().T
    def add(target,b,r):
        if not np.any(r):return
        if b not in target:
            if len(target)>=max_branches:raise ResourceLimitExceeded("classical density branch limit")
            target[b]=r
        else:target[b]=target[b]+r
    branches={0:rho};measured=False
    for i in c:
        if i.name=="barrier":continue
        out={}
        for b,r in branches.items():
            if i.condition is not None and ((b>>i.condition[0])&1)!=i.condition[1]:
                add(out,b,r);continue
            if i.name in ("measure","reset"):
                local={b:r}
                if i.name=="measure":measured=True
                for j,q in enumerate(i.qubits):
                    nxt={}
                    for bits,state in local.items():
                        for val in (0,1):
                            charge(); keep=((ix>>q)&1)==val
                            child=state*keep[:,None]*keep[None,:]
                            if i.name=="reset":
                                if val:child=child[np.ix_(ix^(1<<q),ix^(1<<q))]
                                add(nxt,bits,child)
                            else:
                                cb=i.clbits[j]
                                a=model.readout.get(q,np.eye(2))
                                for observed in (0,1):
                                    if a[observed,val]:
                                        add(nxt,(bits&~(1<<cb))|(observed<<cb),child*a[observed,val])
                    local=nxt
                for key,child in local.items():add(out,key,child)
            else:
                state=transform(r,instruction_matrix(i),i.qubits)
                ks=model.channels.get(i.name)
                if ks:
                    if ks[0].shape!=(1<<len(i.qubits),)*2:raise ValidationError("calibrated gate channel dimension mismatch")
                    state=sum(transform(state,k,i.qubits) for k in ks)
                add(out,b,state)
        branches=out
    final=density(sum(branches.values()))
    if any(i.name=="measure" for i in c):
        p={format(b,f"0{c.n_clbits}b"):float(np.trace(r).real) for b,r in branches.items()}
    else:
        # No explicit measurement: sample all wires; apply terminal readout.
        probs=np.maximum(np.real(np.diag(final)),0)
        for q,a in model.readout.items():
            updated=np.zeros_like(probs)
            for true,v in enumerate(probs):
                bit=(true>>q)&1
                for obs in (0,1):updated[(true&~(1<<q))|(obs<<q)]+=v*a[obs,bit]
            probs=updated
        p={format(b,f"0{n}b"):float(v) for b,v in enumerate(probs) if v>0}
    p={k:max(0,v) for k,v in p.items()}
    total=sum(p.values())
    if not np.isclose(total,1,atol=1e-9):raise ValidationError("noisy instrument probability not normalized")
    return {"density":final,"probabilities":{k:v/total for k,v in p.items()},"branches":branches,"work":work,"fingerprint":digest(c),"calibration":model.manifest(),"exact":True}

def sample_noisy(c,model,*,shots=1024,seed=0,**bounds):
    if type(shots)!=int or not 1<=shots<=100000:raise ResourceLimitExceeded("shot budget")
    r=exact_noisy(c,model,**bounds);keys=sorted(r["probabilities"]);counts=np.random.default_rng(seed).multinomial(shots,[r["probabilities"][k] for k in keys])
    r["counts"]={k:int(v) for k,v in zip(keys,counts) if v};r["shots"]=shots;r["seed"]=seed
    return r

def calibrate_readout(prep_counts):
    """Estimate independent binary readout from known |0>,|1> counts.
    Wilson 95% intervals on error probabilities; does not model SPAM separation.
    """
    from .qec_a9 import wilson
    if set(prep_counts)!={0,1}:raise ValidationError("both preparation labels required")
    a=np.zeros((2,2));intervals={}
    for true in (0,1):
        row=prep_counts[true]
        if set(row)-{"0","1"} or any(type(x)!=int or x<0 for x in row.values()):raise ValidationError("invalid counts")
        n=sum(row.values())
        if not n:raise ValidationError("empty calibration")
        for obs in (0,1):a[obs,true]=row.get(str(obs),0)/n
        intervals[str(true)]=wilson(row.get(str(1-true),0),n)
    return {"assignment":a,"error_intervals":intervals,"counts":prep_counts}

def process_tomography_1q(c,model):
    """Exact one-qubit process reconstruction from four independent input states.
    No finite-shot or physical process tomography claim.
    """
    if c.n_qubits!=1 or c.n_clbits or any(not i.is_gate or i.condition for i in c):raise ValidationError("one-qubit gate-only process required")
    from .quantum.information import choi_to_kraus
    inputs=[np.array([1,0],complex),np.array([0,1],complex),np.array([1,1],complex)/np.sqrt(2),np.array([1,1j],complex)/np.sqrt(2)]
    o0,o1,op,oi=[exact_noisy(c,model,initial=x)["density"] for x in inputs]
    a=2*op-o0-o1;b=2*oi-o0-o1
    off=(a+1j*b)/2
    choi=np.block([[o0,off],[off.conj().T,o1]])
    # Independent CPTP check of reconstructed Choi convention.
    checked=choi_to_kraus(choi)
    return {"choi":choi,"kraus":checked,"preparations":4,"trace":float(np.trace(choi).real),"min_eigenvalue":float(np.linalg.eigvalsh(choi).min()),"calibration":model.manifest()}
