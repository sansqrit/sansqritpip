"""Verified compiler rewrites, differentiable circuit optimization and parameter sweep."""
from __future__ import annotations
import time
import math
from itertools import islice
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .compiler import _copy_validated,_blank,_append
from .compiler_a8 import extract_phase_polynomial,synthesize_phase_polynomial
from .compiler_a17 import metrics
from .quantum.simulator import equivalent
from .qml_a14 import state_jacobian,expectation_gradient
from .execution_a17 import sample,observe

_PHASE={"I","CNOT","SWAP","Z","S","Sdg","T","Tdg","Rz","Phase","U1"}
_ROT={"Rx","Ry","Rz","RXX","RYY","RZZ","RZX","Phase","CP","U1"}
def optimize_phase_regions(c,*,max_operations=2048,weights=None):
    """Resynthesize maximal CNOT/phase regions inside mixed static circuits.
    Independent exhaustive basis-phase and whole-circuit matrix verification.
    Select only non-worsening candidates by configurable weighted metrics.
    """
    start=time.perf_counter();c=_copy_validated(c)
    if not c.is_bound() or any(not i.is_gate or i.condition for i in c):raise ValidationError("static bound circuit required")
    if c.n_qubits>8 or len(c)>max_operations:raise ResourceLimitExceeded("verified phase region width/operation budget")
    weights=dict(weights or {"gates":1.,"depth":.1})
    m=metrics(c)
    if any(k not in m or not math.isfinite(v) or v<0 for k,v in weights.items()) or not any(weights.values()):raise ValidationError("invalid phase cost")
    score=lambda x:sum(metrics(x)[k]*v for k,v in weights.items())
    out=_blank(c);region=_blank(c);region.global_phase=0;records=[]
    def flush():
        nonlocal region
        if not len(region):return
        p=extract_phase_polynomial(region);candidate=synthesize_phase_polynomial(p,max_operations=max_operations)
        # Independent basis formula sanity check, including global phase.
        U=region.unitary_matrix(max_qubits=8)
        err=0.
        for basis in range(1<<p.n_qubits):
            dest=sum(((basis&row).bit_count()%2)<<q for q,row in enumerate(p.linear))
            phase=p.global_phase+sum(t*((basis&mask).bit_count()%2) for mask,t in p.phases)
            ref=np.zeros(1<<p.n_qubits,complex);ref[dest]=np.exp(1j*phase)
            err=max(err,float(np.max(np.abs(U[:,basis]-ref))))
        if err>1e-9 or not equivalent(region,candidate,up_to_global_phase=False,max_qubits=8):raise ValidationError("phase-region reference disagreement")
        selected=candidate if score(candidate)<score(region)-1e-12 else region
        records.append({"before":metrics(region),"candidate":metrics(candidate),"selected":selected is candidate,"basis_formula_error":err})
        for i in selected:_append(out,i)
        out.global_phase+=selected.global_phase
        region=_blank(c);region.global_phase=0
    for i in c:
        if i.name in _PHASE:_append(region,i)
        else:flush();_append(out,i)
    flush()
    # Parallel depth may differ across region boundaries: legal baseline if worse.
    if score(out)>score(c)+1e-12:out=c.copy()
    if not equivalent(c,out,up_to_global_phase=False,max_qubits=8):raise ValidationError("whole phase-optimized circuit differs")
    return {"circuit":out,"regions":records,"before":metrics(c),"after":metrics(out),"seconds":time.perf_counter()-start,"verified":True}

def fuse_parametric(c):
    """Merge adjacent equal-axis rotations preserving symbolic nonlinear
    parameter expressions. No symbolic cancellation that could erase UIDs.
    """
    c=_copy_validated(c)
    if len(c)>4096 or any(not i.is_gate or i.condition for i in c):raise ValidationError("bounded static parametric circuit required")
    out=_blank(c);pending=None
    for i in c:
        if pending is not None and pending.name==i.name and i.name in _ROT and pending.qubits==i.qubits:
            from dataclasses import replace
            pending=replace(pending,params=(pending.params[0]+i.params[0],))
        else:
            if pending is not None:_append(out,pending)
            pending=i
    if pending is not None:_append(out,pending)
    # Do not silently remove symbolic inputs through simplification.
    if set(out.parameters)!=set(c.parameters):return c.copy()
    return out

def verified_gradient_compile(c,bindings,observable,*,step=1e-5,tolerance=1e-6):
    """Compare analytic state/observable gradients before and after symbolic
    fusion, plus independent central differences. Each supplied binding is verified.
    """
    from .quantum.gradients import _values_map
    from .quantum.simulator import StatevectorSimulator
    start=time.perf_counter()
    if c.n_qubits>8 or len(c.parameters)>32 or not 0<step<=1e-2 or not 0<tolerance<=1e-4:raise ResourceLimitExceeded("gradient compilation verification bound")
    out=fuse_parametric(c);values=_values_map(c,bindings)
    p=c.parameters
    a=state_jacobian(c,values);b=state_jacobian(out,values)
    ga=expectation_gradient(c,values,observable);gb=expectation_gradient(out,values,observable)
    obs=np.asarray(observable,complex);sim=StatevectorSimulator(max_qubits=8)
    fd=[]
    for param in p:
        plus=dict(values);minus=dict(values);plus[param]+=step;minus[param]-=step
        s=sim.statevector(c.bind(plus,strict=True));t=sim.statevector(c.bind(minus,strict=True))
        fd.append(float((np.vdot(s,obs@s).real-np.vdot(t,obs@t).real)/(2*step)))
    state_error=float(np.max(np.abs(a["state"]-b["state"])))
    jacobian_error=float(np.max(np.abs(a["jacobian"]-b["jacobian"]),initial=0))
    fd_error=float(np.max(np.abs(gb["gradient"]-fd),initial=0))
    if max(state_error,jacobian_error,fd_error,abs(ga["expectation"]-gb["expectation"]))>tolerance:raise ValidationError("differentiable compiler verification failed")
    return {"circuit":out,"before":metrics(c),"after":metrics(out),"expectation":gb["expectation"],"gradient":gb["gradient"],"finite_difference":fd,"state_error":state_error,"jacobian_error":jacobian_error,"finite_difference_error":fd_error,"seconds":time.perf_counter()-start}

def parameter_sweep(c,rows,*,backend="auto",shots=1024,seed=0,observable=None,templates=None,target=None,max_rows=128,emulator=None):
    """End-to-end bound circuit sweep retaining input order and independent seed.
    Optional persistent compiler template. All rows validated before execution.
    Returns sampler or observer output, never submits to external hardware.
    """
    if type(max_rows)!=int or not 1<=max_rows<=1024 or type(seed)!=int or seed<0:raise ValidationError("sweep options")
    rows=list(islice(iter(rows),max_rows+1))
    if not 1<=len(rows)<=max_rows:raise ResourceLimitExceeded("sweep row bound")
    c=_copy_validated(c)
    if c.n_qubits>12 or len(c)>4096:raise ResourceLimitExceeded("sweep circuit bound")
    # Bind every input before any job starts; exact template checks if supplied.
    if templates is None:
        if target is not None:raise ValidationError("target requires persistent template compiler")
        circs=[c.bind(v,strict=True) for v in rows]
    else:
        from .compiler_a15 import PersistentTemplates
        if not isinstance(templates,PersistentTemplates):raise ValidationError("persistent template required")
        circs=templates.sweep(c,rows,max_rows=max_rows,target=target,verify=True)
    if any(not x.is_bound() for x in circs):raise ValidationError("every sweep row must bind all source parameters")
    if observable is None and (type(shots)!=int or shots<1):raise ValidationError("sampler sweep requires positive shots")
    from .execution_a17 import checked_preflight,select_method
    from .emulator import Emulator
    em=emulator or Emulator()
    for x in circs:
        b="dense" if observable is not None else select_method(x,shots=shots,emulator=em)["selected"] if backend=="auto" else backend
        checked_preflight(x,backend=b,shots=1 if shots is None else shots,emulator=em)
    result=[]
    for i,x in enumerate(circs):
        r=observe(x,observable,shots=shots,seed=seed+i,emulator=em) if observable is not None else sample(x,backend=backend,shots=shots,seed=seed+i,emulator=em)
        result.append({"index":i,"seed":seed+i,"result":r})
    return result
