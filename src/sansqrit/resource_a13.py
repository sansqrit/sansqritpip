"""Conservative circuit structure/support resource analysis without dense state allocation."""
from __future__ import annotations
import math
import numpy as np
from .quantum.circuit_ir import CircuitIR
from .quantum.simulator import instruction_matrix
from .errors import ValidationError,ResourceLimitExceeded

def support_report(circuit,*,max_operations=100000,max_qubits=500,max_gate_qubits=5):
    """Worst-case amplitude support bound for a circuit from computational zero.
    Exact-zero tests only: no threshold-based deletion. Dynamic circuits refused.
    Component product is a bound, not proof of separability inside each component.
    """
    if not isinstance(circuit,CircuitIR) or not 1<=circuit.n_qubits<=max_qubits or len(circuit)>max_operations:raise ResourceLimitExceeded("circuit analysis budget")
    n=circuit.n_qubits;parents=list(range(n));sizes=[1]*n;supports=[1]*n;peak=1;steps=[];dynamic=False
    def find(x):
        while parents[x]!=x:
            parents[x]=parents[parents[x]];x=parents[x]
        return x
    for index,ins in enumerate(circuit):
        if not ins.is_gate:
            if ins.name not in ("barrier","measure"):raise ValidationError("dynamic circuit support not modeled")
            if ins.name=="measure":dynamic=True
            continue
        if dynamic or ins.condition:raise ValidationError("mid-circuit measurement or classical condition")
        roots={find(q) for q in ins.qubits};root=min(roots);size=sum(sizes[r] for r in roots);support=math.prod(supports[r] for r in roots)
        # local matrix dimension bounded; unknown/unbound gates get full branching.
        k=len(ins.qubits)
        if ins.name in {"X","Y","Z","I","S","Sdg","T","Tdg","CNOT","CZ","SWAP","Toffoli","CCZ","Fredkin","MCX","MCZ","Rz","Phase"}:branch=1
        elif k<=max_gate_qubits:
            try:
                m=instruction_matrix(ins)
                branch=int(np.count_nonzero(m,axis=0).max())
            except (ValidationError,ValueError,TypeError):branch=1<<k
        else:branch=1<<k
        for r in roots:parents[r]=root
        sizes[root]=size;supports[root]=min(1<<size,support*branch)
        total=math.prod(supports[r] for r in range(n) if parents[r]==r)
        peak=max(peak,total)
        steps.append({"instruction":index,"name":ins.name,"column_branch_bound":branch,"support_upper_bound":total})
    components=[{"qubits":[q for q in range(n) if find(q)==r],"support_upper_bound":supports[r]} for r in range(n) if parents[r]==r]
    return {"width":n,"components":components,"support_upper_bound":math.prod(x["support_upper_bound"] for x in components),"peak_support_upper_bound":peak,"dense_state_bytes":16*(1<<n),"steps":steps,"scope":"conservative structural support; cancellations ignored, not runtime guarantee"}
