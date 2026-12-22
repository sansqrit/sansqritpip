"""Bounded independent path enumeration and exact reversible synthesis studies.
Designed as research references, not scalable general symbolic simulators.
"""
from __future__ import annotations
from collections import defaultdict,deque
from itertools import product
import math,time
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded,FeatureNotAvailableError
from .quantum.circuit_ir import CircuitIR
from .compiler import _copy_validated
from .quantum.simulator import instruction_matrix,StatevectorSimulator
from .compiler_a10 import semantic_check

def path_sum(c,*,basis=None,max_paths=200000,max_work=2_000_000):
    """Enumerate computational paths, retaining interference until final sum.
    H and arbitrary <=2-wire unitary transitions are supported. No algebraic
    fusion of paths; path count may grow exponentially.
    """
    c=_copy_validated(c)
    if not c.is_bound() or any(not i.is_gate or i.condition or len(i.qubits)>2 for i in c):raise FeatureNotAvailableError("static <=2-wire gate path sum")
    if basis is not None and (type(basis)!=int or not 0<=basis<1<<c.n_qubits):raise ValidationError("basis out of range")
    paths=[(0,complex(np.exp(1j*c.global_phase)))];growth=[];work=0
    for i in c:
        u=instruction_matrix(i);mask=sum(1<<q for q in i.qubits);edges=[]
        for x,a in paths:
            col=0
            for q in i.qubits:col=(col<<1)|((x>>q)&1)
            for row,v in enumerate(u[:,col]):
                work+=1
                if work>max_work:raise ResourceLimitExceeded("path work")
                if v==0:continue
                y=x&~mask
                for k,q in enumerate(i.qubits):y|=((row>>(len(i.qubits)-1-k))&1)<<q
                edges.append((y,a*v))
                if len(edges)>max_paths:raise ResourceLimitExceeded("path growth")
        paths=edges;growth.append(len(paths))
    out=defaultdict(complex)
    for x,v in paths:out[x]+=v
    return {"amplitudes":dict(out) if basis is None else {basis:out.get(basis,0j)},"path_growth":growth,"paths":len(paths),"work":work,"scope":"exact floating amplitude sum, not scalable WMC SAT solver"}

def weighted_probability(c,accept,*,max_paths=200000):
    """Sum path amplitudes first then Born weights of eligible bitstrings.
    Acceptance must be explicit set of integers, no untrusted executable predicate.
    """
    if not isinstance(accept,(set,frozenset,list,tuple)) or any(type(x)!=int or not 0<=x<1<<c.n_qubits for x in accept):raise ValidationError("invalid accepted basis outcomes")
    r=path_sum(c,max_paths=max_paths);p=float(sum(abs(r["amplitudes"].get(k,0))**2 for k in set(accept)))
    return {"probability":p,"paths":r["paths"],"scope":"explicit weighted quantum path sum, not general model counter"}

def stabilizer_renyi2(c,*,max_qubits=6):
    """Pure-state stabilizer Rényi-2 magic monotone diagnostic:
    -log2(sum_P <P>^4 / 2^n). No mixed-state extension.
    """
    from .quantum.observables import PauliSum
    if c.n_qubits>max_qubits or max_qubits>6 or any(not i.is_gate or i.condition for i in c):raise ResourceLimitExceeded("magic diagnostic cap")
    psi=StatevectorSimulator(max_qubits=max_qubits).statevector(c);n=c.n_qubits
    vals=[PauliSum(n,{''.join(p):1.}).expectation(psi) for p in product("IXYZ",repeat=n)]
    norm=sum(float(v)**4 for v in vals)/(1<<n)
    return {"renyi2_bits":float(-math.log2(max(norm,1e-300))),"paulis":len(vals),"scope":"pure state diagnostic; exponential Pauli enumeration"}

def shortest_reversible(truth_table,*,max_states=500000):
    """Exhaustive BFS over 1..3-wire permutations using X,CX,CCX generators.
    Minimal gate count in this explicit library, not general SAT synthesis.
    """
    target=tuple(truth_table);d=len(target)
    if d not in (2,4,8) or any(type(x)!=int for x in target) or set(target)!=set(range(d)):raise ValidationError("bijective truth table 1..3 wires")
    n=d.bit_length()-1;start=tuple(range(d));generators=[]
    for q in range(n):generators.append(("X",(q,),tuple(x^(1<<q) for x in range(d))))
    for q,t in product(range(n),repeat=2):
        if q!=t:generators.append(("CNOT",(q,t),tuple(x^((1<<t) if x>>q&1 else 0) for x in range(d))))
    if n==3:
        for t in range(n):
            q=tuple(k for k in range(n) if k!=t);generators.append(("Toffoli",(*q,t),tuple(x^((1<<t) if all(x>>k&1 for k in q) else 0) for x in range(d))))
    seen={start:None};queue=deque([start])
    while queue and target not in seen:
        s=queue.popleft()
        for j,(_,_,g) in enumerate(generators):
            t=tuple(g[x] for x in s)
            if t not in seen:
                seen[t]=(s,j);queue.append(t)
                if len(seen)>max_states:raise ResourceLimitExceeded("reversible search budget")
    if target not in seen:raise ValidationError("no solution")
    moves=[];t=target
    while seen[t] is not None:t,j=seen[t];moves.append(j)
    c=CircuitIR(n)
    for j in reversed(moves):name,w,_=generators[j];c.append(name,w)
    u=c.unitary_matrix(max_qubits=3)
    expected=np.eye(d)[:,target]
    if not np.allclose(u,expected):raise ValidationError("truth table mismatch")
    return {"circuit":c,"gate_count":len(c),"visited_states":len(seen),"optimal_in_library":True}

def hoare_subspace(c,pre_indices,post_indices,*,tolerance=1e-10):
    """Check all computational basis states spanning the precondition subspace
    map into postcondition subspace. Linear extension holds for superpositions;
    no general assertion logic or measurement instruments.
    """
    c=_copy_validated(c)
    if c.n_qubits>6 or any(not i.is_gate or i.condition for i in c):raise ResourceLimitExceeded("subspace verification cap")
    n=1<<c.n_qubits;pre=set(pre_indices);post=set(post_indices)
    if not pre or not post or any(type(i)!=int or not 0<=i<n for i in pre|post):raise ValidationError("bad subspace")
    U=c.unitary_matrix(max_qubits=6);bad=sorted(set(range(n))-post)
    leakage=np.linalg.norm(U[np.ix_(bad,sorted(pre))],2) if bad else 0.
    return {"valid":bool(leakage<=tolerance),"leakage_operator_norm":float(leakage),"pre_dimension":len(pre),"post_dimension":len(post),"scope":"bounded numerical subspace implication"}

def uncompute(compute,action,*,ancillas):
    """Compute/action/uncompute with explicit ancilla contract.
    Verify that every logical input with zeroed ancillas returns ancillas to zero.
    """
    from .compiler import _append
    compute=_copy_validated(compute);action=_copy_validated(action)
    n=compute.n_qubits;anc=tuple(ancillas)
    if n!=action.n_qubits or n>6 or not anc or len(set(anc))!=len(anc) or any(type(q)!=int or not 0<=q<n for q in anc) or any(not i.is_gate or i.condition for c in (compute,action) for i in c):raise ValidationError("uncompute contract")
    out=compute.copy()
    for i in action:_append(out,i)
    out.global_phase+=action.global_phase
    inv=compute.inverse()
    for i in inv:_append(out,i)
    out.global_phase+=inv.global_phase
    mask=sum(1<<q for q in anc);ok=[i for i in range(1<<n) if not i&mask]
    proof=hoare_subspace(out,ok,ok)
    if not proof["valid"]:raise ValidationError("ancilla not clean after uncompute")
    return {"circuit":out,"clean_ancillas":anc,"proof":proof}
