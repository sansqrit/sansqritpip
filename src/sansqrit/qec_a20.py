"""Bounded Steane transversal Clifford compiler and fault checks.

No claim of fault-tolerant syndrome-extraction gadgets, preparation, magic state
factories, or universal logical gate set. Input already encoded. Single Pauli
faults and perfect intermediate recovery are the declared model.
"""
from itertools import product
from dataclasses import dataclass
import time
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .qec_research import SmallCode,word
from .qec_a9 import wilson
from .quantum.circuit_ir import CircuitIR
from .quantum.simulator import StatevectorSimulator,apply_matrix,instruction_matrix
from .quantum.matrices import gate_matrix
from .compiler_a9 import pauli_propagate

def steane_basis():
    s=SmallCode("steane7");gens=[x for x,z in s.checks if x and not z];words=[]
    for bits in product((0,1),repeat=len(gens)):
        k=0
        for b,g in zip(bits,gens):
            if b:k^=g
        words.append(k)
    v=np.zeros((128,2),complex)
    for k in words:v[k,0]=1/np.sqrt(len(words));v[k^s.lx[0],1]=1/np.sqrt(len(words))
    return v

@dataclass(frozen=True)
class SteaneProgram:
    logical: CircuitIR
    physical: CircuitIR
    gate_ranges:tuple
    assumptions:str="encoded input; transversal Clifford; perfect recovery between logical gates if used; no T or faulty measurement gadgets"

def compile_steane(logical,*,max_gates=512):
    """Lower a static 1-2 logical-qubit Clifford program with explicit
    source-to-physical ranges and a bounded transversal physical circuit."""
    if not isinstance(logical,CircuitIR) or not 1<=logical.n_qubits<=2 or len(logical)>max_gates or not logical.is_bound():raise ResourceLimitExceeded("logical compiler bound")
    c=CircuitIR(7*logical.n_qubits);ranges=[]
    for op in logical:
        if op.condition or op.name not in ("X","Z","H","S","Sdg","CNOT","CZ","SWAP","I","barrier"):raise ValidationError("unsupported logical Clifford or dynamic instruction")
        start=len(c)
        if op.name=="barrier":c.barrier(*range(c.n_qubits))
        elif op.name!="I":
            name={"S":"Sdg","Sdg":"S"}.get(op.name,op.name)
            for q in range(7):c.append(name,tuple(7*b+q for b in op.qubits))
        ranges.append((start,len(c)))
    c.global_phase=logical.global_phase
    return SteaneProgram(logical.copy(),c,tuple(ranges))

def verify_steane(logical):
    p=compile_steane(logical);start=time.perf_counter();V=steane_basis()
    if logical.n_qubits==2:V=np.kron(V,V)
    U=logical.unitary_matrix(max_qubits=2);ref=V@U
    sim=StatevectorSimulator(max_qubits=14)
    actual=np.column_stack([sim.statevector(p.physical,V[:,j]) for j in range(V.shape[1])])
    error=float(np.linalg.norm(actual-ref));leakage=float(np.linalg.norm(actual-V@(V.conj().T@actual)))
    if error>1e-9 or leakage>1e-9:raise ValidationError("logical transversal verification failed")
    return {"logical_qubits":logical.n_qubits,"physical_qubits":p.physical.n_qubits,"logical_gates":len(logical),"physical_gates":len(p.physical),"logical_depth":logical.depth(),"physical_depth":p.physical.depth(),"gate_ranges":p.gate_ranges,"operator_isometry_error":error,"code_space_leakage":leakage,"seconds":time.perf_counter()-start,"scope":p.assumptions}

def transversal_faults(logical):
    """Propagate every single input Pauli through a single transversal gate.
    Decode each affected block independently. More gates without recovery may
    spread faults; reject multi-gate program for this guarantee."""
    if len(logical)!=1:raise ValidationError("single logical gate required for fault containment")
    p=compile_steane(logical);s=SmallCode("steane7");table=s.table();rows=[];times=[]
    for q in range(p.physical.n_qubits):
        for a in "XYZ":
            fault=["I"]*p.physical.n_qubits;fault[q]=a;t=time.perf_counter()
            sign,image=pauli_propagate(p.physical,"".join(fault));logical_results=[];weights=[]
            for block in range(logical.n_qubits):
                w=image[7*block:7*(block+1)][::-1];weights.append(sum(x!="I" for x in w));logical_results.append(s.correct(w,table)["logical"])
            times.append(time.perf_counter()-t)
            rows.append({"wire":q,"pauli":a,"image_little_endian":image,"sign":sign,"block_weights":weights,"residual_logical":logical_results})
    failures=sum(any(x!="I" for x in r["residual_logical"]) for r in rows)
    return {"known_faults":len(rows),"failed_faults":failures,"uniform_fault_fixture_rate":failures/len(rows),"max_per_block_weight":max(max(r["block_weights"]) for r in rows),"p95_propagation_and_decode_seconds":float(np.quantile(times,.95)),"rows":rows,"scope":"exhaustive deterministic single input fault fixture, not a binomial hardware rate"}

def syndrome_extraction(code="steane7",*,max_faults=64):
    """Actual ancilla H-controlled-P-H syndrome measurements on an encoded
    stabilizer eigenstate. Ideal measurement, no noisy ancilla hooks."""
    s=SmallCode(code)
    if s.n>7 or type(max_faults)!=int or max_faults<3*s.n:raise ResourceLimitExceeded("syndrome fixture budget")
    # Project |0> onto all +1 checks and logical Z. For supported codes choose
    # first basis seed with nonzero projection (small dimensions).
    from .quantum.matrices import pauli_string_matrix
    matrices=[pauli_string_matrix(word(x,s.n)) for x in s.checks]
    L=pauli_string_matrix(word(s.lz,s.n));v=None
    for k in range(1<<s.n):
        a=np.zeros(1<<s.n,complex);a[k]=1
        for P in matrices+[L]:a=(a+P@a)/2
        if np.linalg.norm(a)>1e-9:v=a/np.linalg.norm(a);break
    if v is None:raise ValidationError("encoded state construction")
    rows=[];table=s.table();times=[]
    for q in range(s.n):
        for p in "XYZ":
            state=apply_matrix(v,s.n,gate_matrix(p),(q,));psi=np.r_[state,np.zeros_like(state)];actual=[];probs=[];fault=["I"]*s.n;fault[s.n-1-q]=p;fault="".join(fault);t=time.perf_counter()
            for check in s.checks:
                psi=apply_matrix(psi,s.n+1,gate_matrix("H"),(s.n,))
                for j,a in enumerate(reversed(word(check,s.n))):
                    if a!="I":psi=apply_matrix(psi,s.n+1,gate_matrix({"X":"CNOT","Y":"CY","Z":"CZ"}[a]),(s.n,j))
                psi=apply_matrix(psi,s.n+1,gate_matrix("H"),(s.n,))
                p1=float(np.vdot(psi[1<<s.n:],psi[1<<s.n:]).real);bit=int(p1>.5);probs.append(p1);actual.append(bit)
                if abs(p1-bit)>1e-9:raise ValidationError("unexpected probabilistic stabilizer check")
                part=psi[bit*(1<<s.n):(bit+1)*(1<<s.n)];psi=np.r_[part/np.linalg.norm(part),np.zeros_like(part)]
            expected=list(s.syndrome(fault));result=s.correct(fault,table);times.append(time.perf_counter()-t)
            if actual!=expected:raise ValidationError("syndrome disagreement")
            rows.append({"fault":fault,"measured":actual,"expected":expected,"probabilities_one":probs,"residual_logical":result["logical"]})
    return {"code":code,"known_faults":len(rows),"correct_syndromes":sum(r["measured"]==r["expected"] for r in rows),"correct_logical":sum(r["residual_logical"]=="I" for r in rows),"p95_seconds":float(np.quantile(times,.95)),"rows":rows,"scope":"ideal ancilla measurement, deterministic syndrome, no faulty extraction gadget"}
