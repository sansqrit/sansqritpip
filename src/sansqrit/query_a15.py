"""Selected state and Pauli queries that never return expanded statevectors."""
from itertools import islice
from .errors import ValidationError,ResourceLimitExceeded
from .quantum.circuit_ir import CircuitIR
from .tensor_a9 import plan,execute

def selected_state(c,bases=(),observables=(),*,max_requests=64,max_elements=1<<20,max_live_elements=1<<24,store=None):
    """Exact selected amplitudes and Pauli expectation via <0|U† P U|0>.
    Bound static circuits. Structural topology plan shared over requested bases.
    Work and live limits are per contraction, not whole-process RSS.
    """
    if not isinstance(c,CircuitIR) or not c.is_bound() or any(i.condition or not i.is_gate and i.name!="barrier" for i in c):raise ValidationError("bound static circuit required")
    if type(max_requests)!=int or not 1<=max_requests<=256:raise ValidationError("invalid request budget")
    if not 1<=c.n_qubits<=500 or len(c)>5000:raise ResourceLimitExceeded("selected state circuit budget")
    bases=list(islice(iter(bases),max_requests+1));obs=list(islice(iter(observables),max_requests+1))
    if len(bases)+len(obs)>max_requests:raise ResourceLimitExceeded("selected state request budget")
    opts={"max_elements":max_elements,"max_live_elements":max_live_elements}
    p=store.get(c,**opts) if bases and store else plan(c,**opts) if bases else None
    amps=[];exps=[];work=0;peak=0
    for b in bases:
        r=execute(c,b,contraction_plan=p,**opts);amps.append({"basis":b,"amplitude":r.amplitude});work+=r.estimated_multiplications;peak=max(peak,r.peak_tensor_elements)
    for o in obs:
        if not isinstance(o,dict) or any(type(q)!=int or not 0<=q<c.n_qubits or p not in ("I","X","Y","Z") for q,p in o.items()):raise ValidationError("invalid Pauli observable")
        a=c.copy()
        for q,p in sorted(o.items()):
            if p!="I":a.append(p,[q])
        a=a.compose(c.inverse())
        r=execute(a,0,store=store,**opts)
        if abs(r.amplitude.imag)>1e-8 or abs(r.amplitude.real)>1+1e-8:raise ValidationError("invalid expectation result")
        exps.append({"observable":dict(o),"expectation":float(r.amplitude.real)});work+=r.estimated_multiplications;peak=max(peak,r.peak_tensor_elements)
    return {"amplitudes":amps,"expectations":exps,"estimated_multiplications":work,"peak_tensor_elements":peak,"scope":"selected exact floating-point contraction; no claim of arbitrary 500-qubit feasibility"}
