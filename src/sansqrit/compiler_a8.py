"""Exact numeric CNOT/diagonal phase-polynomial extraction and resynthesis."""
from collections import defaultdict
from dataclasses import dataclass
import math
from .errors import ValidationError,ResourceLimitExceeded
from .quantum.circuit_ir import CircuitIR

@dataclass(frozen=True)
class PhasePolynomial:
    n_qubits:int
    linear:tuple[int,...]
    phases:tuple[tuple[int,float],...]
    global_phase:float

def extract_phase_polynomial(circuit):
    """Represent U|x> = exp(i(global + sum theta * parity(mask & x))) |Lx>."""
    n=circuit.n_qubits
    if n>500:raise ResourceLimitExceeded("phase polynomial limited to 500 wires")
    rows=[1<<q for q in range(n)];terms=defaultdict(float);phase=circuit.global_phase
    fixed={'Z':math.pi,'S':math.pi/2,'Sdg':-math.pi/2,'T':math.pi/4,'Tdg':-math.pi/4}
    for i in circuit.instructions:
        if i.condition is not None:raise ValidationError("conditioned phase polynomial unsupported")
        if i.name in {'I','barrier'}:continue
        if i.name=='CNOT':
            a,b=i.qubits;rows[b]^=rows[a];continue
        if i.name=='SWAP':
            a,b=i.qubits;rows[a],rows[b]=rows[b],rows[a];continue
        if i.name in fixed: theta=fixed[i.name]
        elif i.name in {'Rz','Phase','U1'}:
            theta=i.numeric_params()[0]
            if i.name=='Rz':phase-=theta/2
        else:raise ValidationError("not a CNOT/phase polynomial circuit")
        terms[rows[i.qubits[0]]]+=theta
    return PhasePolynomial(n,tuple(rows),tuple(sorted((m,t) for m,t in terms.items() if t!=0)),phase)

def synthesize_phase_polynomial(poly,*,max_operations=200000):
    """Compute/uncompute each parity then synthesize invertible linear map with row elimination."""
    n=poly.n_qubits
    if not 1<=n<=500 or len(poly.linear)!=n:raise ValidationError("invalid polynomial dimensions")
    rows=list(poly.linear)
    if any(type(m)!=int or not 0<m<1<<n for m in rows):raise ValidationError("invalid linear map")
    c=CircuitIR(n,global_phase=poly.global_phase)
    def emit(name,qs,params=()):
        if len(c.instructions)>=max_operations:raise ResourceLimitExceeded("phase synthesis operation budget")
        c.append(name,qs,params)
    for mask,theta in poly.phases:
        if type(mask)!=int or not 0<mask<1<<n or not math.isfinite(theta):raise ValidationError("invalid phase term")
        qs=[q for q in range(n) if mask>>q&1];pivot=qs[-1]
        for q in qs[:-1]:emit('CNOT',[q,pivot])
        emit('Phase',[pivot],(theta,))
        for q in reversed(qs[:-1]):emit('CNOT',[q,pivot])
    elimination=[]
    for j in range(n):
        pivot=next((k for k in range(j,n) if rows[k]>>j&1),None)
        if pivot is None:raise ValidationError("singular linear map")
        if pivot!=j:
            rows[j],rows[pivot]=rows[pivot],rows[j];elimination.append(('SWAP',[j,pivot]))
        for k in range(n):
            if k!=j and rows[k]>>j&1:rows[k]^=rows[j];elimination.append(('CNOT',[j,k]))
        if len(elimination)>max_operations:raise ResourceLimitExceeded("linear synthesis operation budget")
    for name,qs in reversed(elimination):emit(name,qs)
    return c

def phase_optimize(circuit,*,max_operations=200000):
    """Return resynthesis only if gate count decreases; otherwise retain original."""
    if any(i.name=="barrier" for i in circuit.instructions):return circuit
    candidate=synthesize_phase_polynomial(extract_phase_polynomial(circuit),max_operations=max_operations)
    candidate.name=circuit.name;candidate.n_clbits=circuit.n_clbits;candidate.metadata=dict(circuit.metadata)
    return candidate if len(candidate.instructions)<len(circuit.instructions) else circuit

def circuit_cost(circuit, *, costs=None):
    """User-supplied additive gate costs and parallel wire-depth; no hardware calibration."""
    costs={} if costs is None else costs
    if any(not math.isfinite(v) or v<0 for v in costs.values()):raise ValidationError("invalid costs")
    end=[0]*circuit.n_qubits; counts=defaultdict(int);cost=0
    for i in circuit.instructions:
        if i.name=='barrier':
            # conservatively synchronize all wires
            end=[max(end)]*len(end);continue
        finish=max((end[q] for q in i.qubits),default=0)+1
        for q in i.qubits:end[q]=finish
        counts[i.name]+=1;cost+=costs.get(i.name,1)
    return {'gate_counts':dict(counts),'wire_depth':max(end),'weighted_cost':cost,'classical_dependencies_included':False}
