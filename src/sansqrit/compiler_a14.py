"""Verified topology routing alternatives and resource-aware scheduling."""
from __future__ import annotations
import math,heapq,time
from .compiler import CompilerTarget,compile_circuit,_copy_validated,_blank,_append
from .quantum.circuit_ir import CircuitIR
from .quantum.simulator import equivalent
from .errors import ValidationError,ResourceLimitExceeded

def _graph(n,edges,errors):
    g={q:{} for q in range(n)}
    for a,b in edges:
        if any(type(q)!=int or not 0<=q<n for q in (a,b)) or a==b:raise ValidationError("invalid topology")
        e=errors.get(tuple(sorted((a,b))),0.)
        if not math.isfinite(e) or not 0<=e<1:raise ValidationError("invalid calibrated link error")
        w=1.-math.log1p(-e)
        g[a][b]=g[b][a]=w
    return g

def _path(g,a,b):
    todo=[(0.,(a,))];seen=set()
    while todo:
        cost,path=heapq.heappop(todo);q=path[-1]
        if q in seen:continue
        if q==b:return path
        seen.add(q)
        for r,w in sorted(g[q].items()):
            if r not in seen:heapq.heappush(todo,(cost+w,path+(r,)))
    raise ValidationError("disconnected coupling")

def route_candidates(c,edges,*,link_errors=None,lookahead=4,max_ops=10000,verify=True):
    """Undirected native one/two-qubit circuit routing.
    Persistent logical-to-physical layout, bounded lookahead, weighted links,
    exact distance-two CNOT bridge, and final permutation restoration.
    Baseline retained if alternatives are worse under explicit score.
    """
    if not isinstance(c,CircuitIR) or not 1<=c.n_qubits<=64 or len(c)>max_ops or not 0<=lookahead<=32:raise ResourceLimitExceeded("routing workload limit")
    c=_copy_validated(c)
    if not c.is_bound() or any(not i.is_gate or i.condition or not 1<=len(i.qubits)<=2 for i in c):raise ValidationError("static bound one/two-wire gates required")
    edges=tuple(tuple(e) for e in edges);errors={tuple(sorted(k)):v for k,v in (link_errors or {}).items()}
    g=_graph(c.n_qubits,edges,errors);paths={}
    def path(a,b):
        if (a,b) not in paths:paths[a,b]=_path(g,a,b)
        return paths[a,b]
    def metrics(x):
        score=0.
        for i in x:
            if len(i.qubits)==2:
                a,b=i.qubits
                if b not in g[a]:raise ValidationError("routing produced illegal interaction")
                score+=g[a][b]*(3 if i.name=="SWAP" else 1)
        return {"weighted_two_qubit_cost":score,"swaps":sum(i.name=="SWAP" for i in x),"cnot_equivalent_cost":sum(3 if i.name=="SWAP" else 1 for i in x if len(i.qubits)==2),"depth":x.depth(),"gate_count":len(x)}
    def run(persistent,bridge):
        out=_blank(c);loc=list(range(c.n_qubits));at=loc.copy();history=[]
        def swap(a,b):
            out.swap(a,b);x,y=at[a],at[b];at[a],at[b]=y,x;loc[x],loc[y]=b,a
        for j,i in enumerate(c):
            wires=[loc[q] for q in i.qubits]
            if len(wires)==1 or wires[1] in g[wires[0]]:
                out.append(i.name,wires,i.params,matrix=i.matrix,label=i.label);continue
            a,b=wires;route=path(a,b)
            if bridge and i.name=="CNOT" and len(route)==3:
                _,m,_=route
                # exact remote CNOT, restores the dirty intermediate wire
                out.cx(a,m).cx(m,b).cx(a,m).cx(m,b);continue
            swaps1=list(zip(route[:-2],route[1:-1]));rev=route[::-1];swaps2=list(zip(rev[:-2],rev[1:-1]))
            def estimate(moves):
                positions=loc.copy();occupants=at.copy()
                for x,y in moves:
                    u,v=occupants[x],occupants[y];positions[u],positions[v]=y,x;occupants[x],occupants[y]=v,u
                future=0.
                for nxt in c.instructions[j+1:j+1+lookahead]:
                    if len(nxt.qubits)==2:
                        u,v=[positions[k] for k in nxt.qubits]
                        try:future+=max(0,len(path(u,v))-2)
                        except ValidationError:future+=c.n_qubits
                return sum(3*g[x][y] for x,y in moves)+future
            moves=min((swaps1,swaps2),key=lambda m:(estimate(m),m)) if persistent else swaps1
            for x,y in moves:swap(x,y)
            out.append(i.name,[loc[q] for q in i.qubits],i.params,matrix=i.matrix,label=i.label)
            if persistent:history.extend(moves)
            else:
                for x,y in reversed(moves):swap(x,y)
            if len(out)+len(history)>max_ops*10:raise ResourceLimitExceeded("routed operation limit")
        if persistent:
            for x,y in reversed(history):swap(x,y)
        if loc!=list(range(c.n_qubits)):raise ValidationError("layout restoration failed")
        return out
    # Historical shortest-path baseline uses the same static input and unweighted links.
    baseline=compile_circuit(c,target=CompilerTarget(coupling=edges),optimize=False).circuit
    runs=[("restore_shortest",baseline),("weighted_restore",run(False,False)),("persistent_lookahead",run(True,False)),("persistent_bridge",run(True,True))]
    results=[]
    for name,x in runs:
        checked=False
        if verify:
            if c.n_qubits>6:raise ResourceLimitExceeded("dense routing verification limited to six wires; disable explicitly")
            checked=equivalent(c,x,up_to_global_phase=False)
            if not checked:raise ValidationError("routing equivalence failed")
        results.append({"name":name,"circuit":x,"metrics":metrics(x),"exact_verified":checked})
    best=min(results,key=lambda r:(r["metrics"]["weighted_two_qubit_cost"],r["metrics"]["depth"],r["metrics"]["gate_count"],r["name"]))
    return {"selected":best,"candidates":results,"scope":"undirected native gate costs; no calibrated fidelity prediction"}

def idle_schedule(c,durations,*,min_gap=0.):
    """Conservative dependency ASAP with explicit idle intervals; seconds."""
    from .compiler_a13 import dependency_report
    if not math.isfinite(min_gap) or min_gap<0:raise ValidationError("invalid gap")
    dag=dependency_report(c);rows=[];bywire=[[] for _ in range(c.n_qubits)];end=[]
    for j,i in enumerate(c):
        d=0. if i.name=="barrier" else durations.get(i.name)
        if d is None or not math.isfinite(d) or d<0:raise ValidationError("missing or invalid gate duration")
        start=max((end[k] for k in dag["parents"][j]),default=0.);finish=start+d;end.append(finish)
        rows.append({"gate":i.name,"qubits":list(i.qubits),"start":start,"end":finish})
        for q in i.qubits:bywire[q].append((start,finish))
    total=max(end,default=0.);idle=[]
    for q,intervals in enumerate(bywire):
        p=0.
        for a,b in intervals+[(total,total)]:
            if a-p>min_gap:idle.append({"qubit":q,"start":p,"end":a,"duration":a-p})
            p=max(p,b)
    return {"operations":rows,"idle":idle,"duration":total,"units":"seconds","scope":"modeled dependency timing, no pulse conflict calibration"}
