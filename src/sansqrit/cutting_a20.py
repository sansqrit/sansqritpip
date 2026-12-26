"""One-CNOT bipartition observable circuit cutting using local Pauli samples.

U_cross=P0⊗I+P1⊗X. Expand four bra-ket contributions. Non-Hermitian
local operators represented by complex linear combinations of Hermitian Paulis.
No postselection or nonphysical matrix measurement. Sampling is independent
Born draws from local prepared fragments; all coefficients/overhead reported.
"""
from itertools import product
import math,time
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .quantum.circuit_ir import CircuitIR
from .quantum.simulator import StatevectorSimulator,apply_matrix
from .quantum.matrices import pauli_string_matrix
from .quantum.observables import PauliSum

def cut_observable(c,word,partition,*,shots=2048,seed=0,alpha=.05):
    if not isinstance(c,CircuitIR) or not 2<=c.n_qubits<=8 or not c.is_bound() or len(c)>256 or any(not i.is_gate or i.condition for i in c) or len(word)!=c.n_qubits or set(word)-set("IXYZ") or type(shots)!=int or not 2<=shots<=100000 or not 0<alpha<1:raise ValidationError("bounded static cutting workload")
    a=tuple(sorted(partition));b=tuple(q for q in range(c.n_qubits) if q not in a)
    if any(type(q)!=int or not 0<=q<c.n_qubits for q in a) or len(set(a))!=len(a) or not 1<=len(a)<=4 or not 1<=len(b)<=4:raise ValidationError("partition sizes 1..4")
    cross=[(k,i) for k,i in enumerate(c) if set(i.qubits)&set(a) and set(i.qubits)&set(b)]
    if len(cross)!=1 or cross[0][1].name!="CNOT":raise ValidationError("exactly one crossing CNOT supported")
    ci,gate=cross[0]
    if gate.qubits[0] in b:a,b=b,a
    groups=(a,b);local=[];t0=time.perf_counter()
    for qs in groups:
        pre=CircuitIR(len(qs));post=CircuitIR(len(qs));mapping={q:k for k,q in enumerate(qs)}
        for k,i in enumerate(c):
            if k==ci or not set(i.qubits)<=set(qs):continue
            dst=pre if k<ci else post
            dst.append(i.name,tuple(mapping[q] for q in i.qubits),i.params,matrix=i.matrix)
        psi=StatevectorSimulator(max_qubits=4).statevector(pre);u=post.unitary_matrix(max_qubits=4)
        local_word="".join(word[c.n_qubits-1-q] for q in reversed(qs));o=u.conj().T@pauli_string_matrix(local_word)@u
        q=mapping[gate.qubits[0] if qs==a else gate.qubits[1]]
        if qs==a:
            proj0=np.diag([1,0]);proj1=np.diag([0,1]);ops=[proj0,proj1]
        else:ops=[np.eye(2),np.array([[0,1],[1,0]])]
        def expand(m):
            d=1<<len(qs);eye=np.eye(d, dtype=complex)
            return np.column_stack([apply_matrix(eye[:,j],len(qs),m,(q,)) for j in range(d)])
        ops=list(map(expand,ops));basis=["".join(x) for x in product("IXYZ",repeat=len(qs))];paulis=[pauli_string_matrix(w) for w in basis]
        mats={}
        for i,j in product((0,1),repeat=2):
            mat=ops[j].conj().T@o@ops[i]
            coefs={k:complex(np.trace(P@mat)/len(psi)) for k,P in zip(basis,paulis)}
            # discard only negligible roundoff; include omitted coefficient 1-norm
            omitted=sum(abs(v) for v in coefs.values() if abs(v)<1e-13)
            mats[i,j]={"coefs":{k:v for k,v in coefs.items() if abs(v)>=1e-13},"omitted":omitted,"ref":complex(np.vdot(psi,mat@psi))}
        local.append((psi,basis,paulis,mats))
    count=sum(len(set().union(*(set(m["coefs"]) for m in ms.values()))-{"I"*len(groups[k])}) for k,(_,_,_,ms) in enumerate(local))
    if count*shots>20_000_000:raise ResourceLimitExceeded("cut sample budget")
    rng=np.random.default_rng(seed);radius=math.sqrt(2*math.log(2*max(1,count)/alpha)/shots);measurements=[];est=[]
    for k,(psi,basis,paulis,mats) in enumerate(local):
        active=set().union(*(set(m["coefs"]) for m in mats.values()));observed={};exact={}
        for label,P in zip(basis,paulis):
            if label not in active:continue
            p=float(np.clip(np.vdot(psi,P@psi).real,-1,1));exact[label]=p
            observed[label]=1. if set(label)=={"I"} else 2*rng.binomial(shots,(1+p)/2)/shots-1
        row={}
        for ij,m in mats.items():
            e=sum(v*observed[w] for w,v in m["coefs"].items());err=radius*sum(abs(v) for w,v in m["coefs"].items() if set(w)!={"I"})+m["omitted"]
            row[ij]=(e,float(err),m["ref"])
        est.append(row);measurements.append({"width":len(groups[k]),"pauli_settings":len(active-{"I"*len(groups[k])}),"shot_count":shots*len(active-{"I"*len(groups[k])})})
    estimate=exact_cut=0j;bound=0.
    for key in est[0]:
        x,dx,xr=est[0][key];y,dy,yr=est[1][key];estimate+=x*y;exact_cut+=xr*yr;bound+=abs(x)*dy+abs(y)*dx+dx*dy
    reference=PauliSum(c.n_qubits,{word:1}).expectation(StatevectorSimulator(max_qubits=8).statevector(c))
    if abs(exact_cut-reference)>1e-9:raise ValidationError("cut exact reconstruction differs from full reference")
    return {"partition":[a,b],"cross_gate_index":ci,"cut_count":1,"bra_ket_terms":4,"estimate":float(estimate.real),"imaginary_residual":float(estimate.imag),"exact_cut":float(exact_cut.real),"exact_reference":reference,"absolute_error":float(abs(estimate.real-reference)),
            "conservative_error_radius":float(bound),"confidence":1-alpha,"fragment_measurements":measurements,"total_shots":sum(r["shot_count"] for r in measurements),"seed":seed,"seconds":time.perf_counter()-t0,
            "scope":"one CNOT cut, local Pauli Born sampling, simultaneous Hoeffding plus product propagation; no general multi-cut or hardware advantage"}
