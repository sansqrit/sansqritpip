"""Scheduled static circuits with independently calibrated idle T1/T2 channels."""
from __future__ import annotations
import math
import numpy as np
from .compiler import _copy_validated
from .compiler_a14 import idle_schedule
from .noise_a11 import NoiseModel,exact_noisy
from .dynamics_a8 import thermal_channel,dephasing_channel
from .quantum.information import density
from .quantum.circuit_ir import CircuitIR
from .quantum.simulator import instruction_matrix,apply_matrix
from .errors import ValidationError,ResourceLimitExceeded,FeatureNotAvailableError

def idle_kraus(dt,t1,t2,ground_population=1.):
    """Generalized amplitude damping plus pure dephasing; seconds.
    T2 <= 2*T1 is required for the independent Markovian model.
    """
    if any(not isinstance(v,(float,int)) or not math.isfinite(v) for v in (dt,t1,t2,ground_population)) or dt<0 or min(t1,t2)<=0 or t2>2*t1 or not 0<=ground_population<=1:raise ValidationError("invalid Markovian idle calibration")
    gamma=-math.expm1(-dt/t1);pure=max(0.,1/t2-1/(2*t1));p=-math.expm1(-dt*pure)/2
    return tuple(b@a for a in thermal_channel(gamma,ground_population) for b in dephasing_channel(p))

def timed_density(c,durations,relaxation,*,model=None,initial=None,max_work=20_000_000):
    """Gate durations are for scheduling; noise acts only during idle gaps and
    via explicitly supplied post-gate Kraus channels. Terminal measurements
    happen together at schedule completion, with optional readout confusion.
    Refuses dynamic measurement/reset and conditional operations.
    """
    c=_copy_validated(c);n=c.n_qubits
    if n>6 or len(c)>10000:raise ResourceLimitExceeded("timed density budget")
    if not c.is_bound() or any(i.condition or i.name=="reset" for i in c):raise FeatureNotAvailableError("static bound circuits only")
    if set(relaxation)!=set(range(n)):raise ValidationError("explicit calibration required for each wire")
    for v in relaxation.values():idle_kraus(0,*v)
    model=model or NoiseModel(calibration_id="explicit-idle")
    if not isinstance(model,NoiseModel):raise ValidationError("expected NoiseModel")
    from .planner_a31 import enter
    enter("noise",n,bytes_needed=16<<2*n)
    work=0;d=1<<n
    r=np.zeros((d,d),complex);r[0,0]=1
    if initial is not None:
        r=density(initial).copy()
        if r.shape!=(d,d):raise ValidationError("initial state width mismatch")
    g=CircuitIR(n,c.n_clbits,global_phase=c.global_phase);tail=CircuitIR(n,c.n_clbits)
    seen=False
    for i in c:
        if i.name=="measure":seen=True;tail.measure(i.qubits,i.clbits)
        elif i.name=="barrier":
            if not seen:g.barrier(*i.qubits)
        elif seen:raise FeatureNotAvailableError("mid-circuit measurement unsupported")
        else:g.append(i.name,i.qubits,i.params,matrix=i.matrix,label=i.label)
    schedule=idle_schedule(g,durations);last=[0.]*n;idle=[]
    def transform(r,k,qs):
        nonlocal work
        work+=2*d*d
        if work>max_work:raise ResourceLimitExceeded("timed density work budget")
        a=np.column_stack([apply_matrix(r[:,j],n,k,qs) for j in range(d)])
        return np.column_stack([apply_matrix(a.conj().T[:,j],n,k,qs) for j in range(d)]).conj().T
    def wait(q,until):
        nonlocal r
        dt=until-last[q]
        if dt>0:
            r=sum(transform(r,k,(q,)) for k in idle_kraus(dt,*relaxation[q]))
            idle.append({"qubit":q,"start":last[q],"end":until,"seconds":dt});last[q]=until
    for i,t in zip(g,schedule["operations"]):
        for q in i.qubits:wait(q,t["start"])
        if i.name!="barrier":
            r=transform(r,instruction_matrix(i),i.qubits)
            ks=model.channels.get(i.name,())
            if len(ks):
                if ks[0].shape!=(1<<len(i.qubits),)*2:raise ValidationError("gate noise dimension")
                r=sum(transform(r,k,i.qubits) for k in ks)
        for q in i.qubits:last[q]=t["end"]
    for q in range(n):wait(q,schedule["duration"])
    out=exact_noisy(tail,model,initial=density(r),max_work=max_work-work)
    return {**out,"modeled_gate_and_idle_work":work,"schedule":schedule,"applied_idle":idle,"calibration_seconds":{str(q):list(v) for q,v in relaxation.items()},"scope":"independent Markovian idle channels; instantaneous gate action plus explicit post-gate noise; terminal readout only"}
