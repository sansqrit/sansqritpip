"""Exact selected-output tensor network execution with bounded intermediates."""
from dataclasses import dataclass
from collections import defaultdict
import heapq
import numpy as np
from .errors import ValidationError, ResourceLimitExceeded
from .quantum.circuit_ir import CircuitIR
from .quantum.simulator import instruction_matrix, StatevectorSimulator, apply_matrix

@dataclass(frozen=True)
class ContractionResult:
    amplitude: complex
    contractions: int
    peak_tensor_elements: int
    estimated_multiplications: int

def _unitary(c):
    if any(i.name in {'measure','reset'} or i.condition is not None for i in c.instructions):
        raise ValidationError("tensor reference requires a measurement-free unitary circuit")
    if c.parameters:
        raise ValidationError("bind circuit parameters first")

def _network(c, basis, max_elements, engine):
    _unitary(c)
    n=c.n_qubits
    if isinstance(basis,str):
        if len(basis)!=n or set(basis)-{'0','1'}: raise ValidationError("invalid basis bitstring")
        basis=int(basis,2)
    if not isinstance(basis,int) or not 0<=basis<1<<n: raise ValidationError("invalid basis index")
    wires=list(range(n)); next_label=n
    tensors=[((q,),np.array([1,0],complex)) for q in wires]
    for i in c.instructions:
        if i.name=='barrier': continue
        k=len(i.qubits)
        if k>10 or 4**k>max_elements: raise ResourceLimitExceeded("local gate exceeds tensor budget")
        inputs=[wires[q] for q in i.qubits]
        outputs=list(range(next_label,next_label+k)); next_label+=k
        for q,label in zip(i.qubits,outputs): wires[q]=label
        m=instruction_matrix(i)
        if m.size<=engine.max_block_entries: m=engine.block(m)
        tensors.append((tuple(outputs+inputs),m.reshape((2,)*(2*k))))
    for q,label in enumerate(wires):
        v=np.zeros(2,complex);v[(basis>>q)&1]=1
        tensors.append(((label,),v))
    return tensors

def selected_amplitude(circuit, basis=0, *, max_elements=1<<20, max_tensors=20000, engine=None):
    """Greedy edge-connected exact contraction, not a full-state simulator.
    max_elements bounds each individual tensor, not process RSS.
    """
    if max_elements<2 or max_tensors<1: raise ValidationError("invalid tensor limits")
    if 2*circuit.n_qubits+len(circuit.instructions)>max_tensors: raise ResourceLimitExceeded("tensor count exceeds limit")
    from .matrix_engine import DEFAULT_MATRIX_ENGINE
    from .planner_a31 import enter
    enter("tensors",circuit.n_qubits)
    nodes=dict(enumerate(_network(circuit,basis,max_elements,engine or DEFAULT_MATRIX_ENGINE)))
    edges=defaultdict(set); heap=[]
    def enqueue(a,b):
        a,b=sorted((a,b)); la,lb=nodes[a][0],nodes[b][0]
        shared=set(la)&set(lb)
        if shared:
            rank=len(la)+len(lb)-2*len(shared)
            heapq.heappush(heap,(rank,rank+len(shared),a,b))
    for a,(labels,v) in nodes.items():
        for l in labels: edges[l].add(a)
    for pair in edges.values():
        if len(pair)!=2: raise ValidationError("invalid network edge")
        enqueue(*pair)
    peak=max(v.size for _,v in nodes.values()); steps=work=0; scalar=1+0j; next_id=len(nodes)
    while heap:
        rank,flops,a,b=heapq.heappop(heap)
        if a not in nodes or b not in nodes: continue
        if rank>30 or 1<<rank>max_elements: raise ResourceLimitExceeded("contraction intermediate exceeds tensor element budget")
        la,va=nodes.pop(a);lb,vb=nodes.pop(b); shared=sorted(set(la)&set(lb))
        labels=tuple(l for l in la if l not in shared)+tuple(l for l in lb if l not in shared)
        value=np.tensordot(va,vb,axes=([la.index(l) for l in shared],[lb.index(l) for l in shared]))
        peak=max(peak,value.size); steps+=1;work+=1<<flops
        for l in la: edges[l].discard(a)
        for l in lb: edges[l].discard(b)
        if not labels: scalar*=complex(value);continue
        node=next_id; next_id+=1; nodes[node]=(labels,value)
        neighbors=set()
        for l in labels:
            neighbors.update(edges[l]); edges[l].add(node)
        for other in neighbors: enqueue(node,other)
    if nodes: raise ValidationError("uncontracted tensor network")
    return ContractionResult(complex(scalar*np.exp(1j*circuit.global_phase)),steps,peak,work)

def lightcone(circuit, qubits):
    """Backward causal cone; returns compact IR and original-to-compact map."""
    _unitary(circuit)
    active=set(qubits)
    if not active or any(not isinstance(q,int) or not 0<=q<circuit.n_qubits for q in active): raise ValidationError("invalid observable support")
    chosen=[]
    for i in reversed(circuit.instructions):
        if i.name!='barrier' and active.intersection(i.qubits):
            chosen.append(i);active.update(i.qubits)
    mapping={q:j for j,q in enumerate(sorted(active))}
    reduced=CircuitIR(len(mapping))
    for i in reversed(chosen): reduced.append(i.name,[mapping[q] for q in i.qubits],i.params,matrix=i.matrix,label=i.label)
    return reduced,mapping

def local_expectation(circuit, paulis, *, max_qubits=24):
    """Exact expectation of sparse Pauli mapping e.g. {0:'X', 499:'Z'}."""
    if any(p not in 'XYZI' or len(p)!=1 for p in paulis.values()): raise ValidationError("invalid Pauli")
    if not paulis: return 1.0
    reduced,mapping=lightcone(circuit,paulis)
    from .planner_a31 import enter
    enter("cone",reduced.n_qubits)
    psi=StatevectorSimulator(max_qubits=max_qubits).statevector(reduced); out=psi
    for q,p in paulis.items():
        from .quantum.matrices import gate_matrix
        out=apply_matrix(out,reduced.n_qubits,gate_matrix(p,(),1),(mapping[q],))
    return float(np.vdot(psi,out).real)

def operator_schmidt(matrix, *, atol=1e-12):
    """Two-qubit operator decomposition sum_k A_k tensor B_k; tolerance truncation."""
    m=np.asarray(matrix,complex)
    if m.shape!=(4,4) or not np.isfinite(m).all() or not np.isfinite(atol) or atol<0: raise ValidationError("finite 4x4 matrix and nonnegative tolerance required")
    u,s,vh=np.linalg.svd(m.reshape(2,2,2,2).transpose(0,2,1,3).reshape(4,4),full_matrices=False)
    return [(np.sqrt(w)*u[:,j].reshape(2,2),np.sqrt(w)*vh[j].reshape(2,2)) for j,w in enumerate(s) if w>atol]

def cut_amplitude(circuit, left_qubits, basis=0, *, max_branches=4096,max_side_qubits=18):
    """Exact selected amplitude via two-way operator Schmidt cuts, no hardware sampling.
    Supports two-wire crossing gates and dense within-side branch vectors.
    """
    _unitary(circuit); n=circuit.n_qubits; left=sorted(set(left_qubits));right=[q for q in range(n) if q not in left]
    if not left or not right or any(type(q)!=int or not 0<=q<n for q in left):raise ValidationError("invalid bipartition")
    if max(len(left),len(right))>min(max_side_qubits,24):raise ResourceLimitExceeded("cut side size budget")
    if type(basis)!=int or not 0<=basis<1<<n:raise ValidationError("invalid basis")
    maps=[{q:i for i,q in enumerate(side)} for side in (left,right)]
    sim=StatevectorSimulator(max_qubits=max_side_qubits)
    branches=[(sim.initial_state(len(left)),sim.initial_state(len(right)))];cuts=0
    for i in circuit.instructions:
        if i.name=='barrier':continue
        u=instruction_matrix(i)
        if all(q in maps[0] for q in i.qubits):
            branches=[(apply_matrix(a,len(left),u,tuple(maps[0][q] for q in i.qubits)),b) for a,b in branches]
        elif all(q in maps[1] for q in i.qubits):
            branches=[(a,apply_matrix(b,len(right),u,tuple(maps[1][q] for q in i.qubits))) for a,b in branches]
        else:
            if len(i.qubits)!=2:raise ValidationError("only two-wire crossing gates supported")
            q,r=i.qubits
            if q not in maps[0]:
                q,r=r,q;u=u.reshape(2,2,2,2).transpose(1,0,3,2).reshape(4,4)
            factors=operator_schmidt(u,atol=0); count=len(branches)*len(factors)
            if count>max_branches or count*((1<<len(left))+(1<<len(right)))>4_000_000:raise ResourceLimitExceeded("cut branch budget")
            branches=[(apply_matrix(a,len(left),x,(maps[0][q],)),apply_matrix(b,len(right),y,(maps[1][r],))) for a,b in branches for x,y in factors];cuts+=1
    ai=sum(((basis>>q)&1)<<j for j,q in enumerate(left));bi=sum(((basis>>q)&1)<<j for j,q in enumerate(right))
    return {'amplitude':complex(sum(a[ai]*b[bi] for a,b in branches)*np.exp(1j*circuit.global_phase)),'cuts':cuts,'branches':len(branches)}
