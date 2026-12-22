"""Bounded adaptive variable ordering and reference study for structured circuits."""
from __future__ import annotations
from itertools import islice
import time
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .quantum.circuit_ir import CircuitIR
from .weighted_dd import circuit_state

def ordered_dd(c,*,orders=None,max_orders=6,max_nodes=100000,max_work=2_000_000):
    """Candidate whole-circuit DD layouts; no live in-place dynamic sifting.
    Output amplitudes are exposed in original logical wire order.
    Selection is measured, not a guaranteed polynomial compression.
    """
    if not isinstance(c,CircuitIR) or not c.is_bound() or any(not i.is_gate for i in c) or not 1<=c.n_qubits<=12 or len(c)>512:raise ValidationError("bound static DD study <=12 wires")
    if type(max_orders)!=int or not 1<=max_orders<=12:raise ValidationError("order limit")
    n=c.n_qubits
    if orders is None:
        neighbors=[set() for _ in range(n)]
        for i in c:
            for q in i.qubits:neighbors[q].update(set(i.qubits)-{q})
        greedy=[];todo=set(range(n))
        while todo:
            k=min(todo,key=lambda q:(-len(neighbors[q]&set(greedy)),-len(neighbors[q]),q))
            greedy.append(k);todo.remove(k)
        orders=[tuple(range(n)),tuple(reversed(range(n))),tuple(greedy),tuple(reversed(greedy))]
    candidates=[];best=None;seen=set()
    for order in islice(iter(orders),max_orders):
        order=tuple(order)
        if len(order)!=n or any(type(q)!=int for q in order) or set(order)!=set(range(n)):raise ValidationError("invalid wire permutation")
        if order in seen:continue
        seen.add(order);mapping={q:k for k,q in enumerate(order)};mapped=CircuitIR(n,global_phase=c.global_phase)
        for i in c:mapped.append(i.name,[mapping[q] for q in i.qubits],i.params,matrix=i.matrix,label=i.label)
        t=time.perf_counter()
        try:s=circuit_state(mapped,max_nodes=max_nodes,max_work=max_work)
        except ResourceLimitExceeded as exc:
            candidates.append({"order":order,"status":"resource_refused","reason":str(exc)});continue
        row={"order":order,"reachable_nodes":s.node_count,"manager_nodes":len(s.manager.nodes),"seconds":time.perf_counter()-t,"status":"executed"}
        candidates.append(row)
        if best is None or row["reachable_nodes"]<best[0]["reachable_nodes"]:best=(row,s)
    if best is None:raise ResourceLimitExceeded("no eligible DD candidate")
    row,s=best;order=row["order"]
    def amplitude(index):
        if type(index)!=int or not 0<=index<1<<n:raise ValidationError("invalid logical basis")
        mapped=sum(((index>>q)&1)<<k for k,q in enumerate(order))
        return s.entry(mapped,0)
    return {"amplitude":amplitude,"candidates":candidates,"winner":row,"scope":"whole-circuit candidate reorder; no in-place sifting"}
