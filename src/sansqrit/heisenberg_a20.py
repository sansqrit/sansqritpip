"""Bounded Heisenberg Pauli expansion: exact finite arithmetic or opt-in
coefficient truncation. Backward causal-cone pruning avoids unrelated gates."""
from collections import defaultdict
from itertools import product
import math,time
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .quantum.circuit_ir import CircuitIR
from .quantum.observables import PauliSum
from .quantum.simulator import instruction_matrix
from .quantum.matrices import pauli_string_matrix

def observable_query(c,observable,*,max_terms=4096,max_work=5_000_000,approximate=False):
    if not isinstance(c,CircuitIR) or not isinstance(observable,PauliSum) or not 1<=c.n_qubits<=500 or c.n_qubits!=observable.n_qubits or not c.is_bound() or len(c)>100000 or any(not i.is_gate or i.condition or len(i.qubits)>3 for i in c) or not np.isfinite(list(observable.terms.values())).all():raise ValidationError("bound static local-gate observable query")
    if type(max_terms)!=int or not 1<=max_terms<=10000 or type(max_work)!=int or not 1<=max_work<=20_000_000 or type(approximate)!=bool or len(observable.terms)>max_terms:raise ResourceLimitExceeded("Pauli expansion bounds")
    terms=dict(observable.terms);dropped=0.;roundoff=0.;work=0;skips=0;active=0;peak=len(terms);cache={};started=time.perf_counter()
    for i in reversed(c.instructions):
        work+=len(terms)
        if work>max_work:raise ResourceLimitExceeded("Pauli traversal work cap")
        local_indices=[c.n_qubits-1-q for q in i.qubits]
        if all(all(label[k]=="I" for k in local_indices) for label in terms):skips+=1;continue
        active+=1;u=instruction_matrix(i);d=len(u);out=defaultdict(float)
        for label,v in terms.items():
            local="".join(label[k] for k in local_indices);key=(u.tobytes(),local)
            if set(local)=={"I"}:out[label]+=v;continue
            if key not in cache:
                A=u.conj().T@pauli_string_matrix(local)@u;exp=[];residual=0.
                for letters in product("IXYZ",repeat=len(local)):
                    w="".join(letters);coef=np.trace(pauli_string_matrix(w)@A)/d
                    residual+=abs(coef.imag)
                    if abs(coef.real)<1e-14:residual+=abs(coef.real)
                    else:exp.append((w,float(coef.real)))
                if len(cache)<4096:cache[key]=(exp,float(residual))
            else:exp,residual=cache[key]
            roundoff+=abs(v)*residual
            for w,f in exp:
                work+=1
                if work>max_work:raise ResourceLimitExceeded("Pauli expansion work cap")
                label2=list(label)
                for k,x in zip(local_indices,w):label2[k]=x
                out["".join(label2)]+=v*f
                if len(out)>max_terms*64:raise ResourceLimitExceeded("intermediate Pauli support cap")
        out={k:v for k,v in out.items() if v!=0}
        if len(out)>max_terms:
            if not approximate:raise ResourceLimitExceeded("Pauli term cap; explicitly opt in to truncation")
            ordered=sorted(out.items(),key=lambda kv:(-abs(kv[1]),kv[0]))
            dropped+=sum(abs(v) for _,v in ordered[max_terms:]);out=dict(ordered[:max_terms])
        terms=out;peak=max(peak,len(terms))
    expectation=sum(v for w,v in terms.items() if set(w)<={"I","Z"})
    return {"expectation":float(expectation),"terms":terms,"peak_retained_terms":peak,"expanded_transitions":work,"skipped_gates":skips,"active_gates":active,"total_gates":len(c),
            "discarded_l1_operator_bound":float(dropped),"numerically_discarded_coefficient_l1":float(roundoff),"approximation_used":bool(dropped),"seconds":time.perf_counter()-started,
            "scope":"zero-input Pauli observable; coefficient L1 bounds intentional discarded operator norm; floating-point arithmetic not a formally certified error bound"}
