"""Bounded verified circuit transformations and target analysis."""
from dataclasses import dataclass
from itertools import permutations
from collections import defaultdict
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .quantum.circuit_ir import CircuitIR
from .quantum.simulator import instruction_matrix,apply_matrix
from .quantum.matrices import gate_matrix
from .compiler_a8 import phase_optimize

def _static(c):
    if not c.is_bound() or any(i.condition is not None or i.name in ('measure','reset') for i in c):raise ValidationError("bound static circuit required")

def _empty(c):
    out=CircuitIR(c.n_qubits,c.n_clbits,name=c.name);out.global_phase=c.global_phase;out.metadata=dict(c.metadata);return out

def _emit(c,i,qs=None):c.append(i.name,i.qubits if qs is None else qs,i.params,clbits=i.clbits,condition=i.condition,matrix=i.matrix,label=i.label)

def permutation_circuit(order):
    """Move input wire q to output wire order[q]."""
    n=len(order)
    if n<1 or sorted(order)!=list(range(n)):raise ValidationError("invalid wire permutation")
    c=CircuitIR(n);at=list(range(n));dest=[order.index(q) for q in range(n)]
    for j,x in enumerate(dest):
        k=at.index(x)
        if j!=k:c.swap(j,k);at[j],at[k]=at[k],at[j]
    return c

def diagonal_fuse(c):
    """Fuse contiguous same-wire numerical diagonal gates via parity polynomial; preserve barriers."""
    _static(c);out=_empty(c);run=[]
    allowed={'I','Z','S','Sdg','T','Tdg','Rz','Phase','U1','CNOT','SWAP'}
    def flush():
        if not run:return
        temp=CircuitIR(c.n_qubits)
        for i in run:_emit(temp,i)
        d=phase_optimize(temp)
        out.global_phase+=d.global_phase
        for i in d:_emit(out,i)
        run.clear()
    for i in c:
        if i.name in allowed:run.append(i)
        else:flush();_emit(out,i)
    flush();return out

def zx_local(c):
    """ZX-inspired sound circuit identities: spider involution/fusion and colour change.
    This is a circuit rewrite subset, not a general ZX graph-rewrite engine.
    """
    _static(c);out=_empty(c);stack=[]
    for i in c:
        stack.append(i)
        while True:
            if len(stack)>=2:
                a,b=stack[-2:]
                if a.qubits==b.qubits and a.name==b.name and a.name in {'H','X','Y','Z','CNOT','CZ','SWAP'}:
                    del stack[-2:];continue
                if a.qubits==b.qubits and a.name==b.name and a.name in {'Rx','Ry','Rz','Phase'}:
                    t=float(a.params[0])+float(b.params[0]);del stack[-2:]
                    if t!=0:stack.append(CircuitIR(c.n_qubits).append(a.name,a.qubits,[t]).instructions[-1])
                    continue
            if len(stack)>=3:
                a,b,d=stack[-3:]
                if a.name==d.name=='H' and a.qubits==b.qubits==d.qubits and b.name in {'X','Z','Rx','Rz'}:
                    name={'X':'Z','Z':'X','Rx':'Rz','Rz':'Rx'}[b.name];del stack[-3:]
                    stack.append(CircuitIR(c.n_qubits).append(name,b.qubits,b.params).instructions[-1]);continue
            break
    for i in stack:_emit(out,i)
    return out

def block_resynthesis(c,max_wires=2):
    """Collapse contiguous operations on same wire set to exact unitary; no KAK lowering."""
    _static(c);out=_empty(c);run=[];qs=()
    def flush():
        if len(run)<2:
            for i in run:_emit(out,i)
        else:
            n=len(qs);u=np.eye(1<<n,dtype=complex)
            for i in run:
                loc=tuple(qs.index(q) for q in i.qubits)
                # apply_matrix uses little endian; local gate matrix convention first qubit MSB.
                loc=tuple(n-1-q for q in loc)
                u=np.column_stack([apply_matrix(u[:,j],n,instruction_matrix(i),loc) for j in range(len(u))])
            out.append('unitary',qs,matrix=u)
        run.clear()
    for i in c:
        if i.name=='barrier' or len(i.qubits)>max_wires:
            flush();_emit(out,i);qs=();continue
        if run and not set(i.qubits).issubset(qs):flush()
        if not run:qs=tuple(i.qubits)
        run.append(i)
    flush();return out

def optimize_fixed(c,*,preset=2,max_rounds=8):
    if preset not in range(4) or not 1<=max_rounds<=32:raise ValidationError("invalid optimization preset")
    _static(c);current=c.copy();trace=[]
    for _ in range(max_rounds):
        candidate=current
        for fn in ([zx_local] if preset==1 else [zx_local,diagonal_fuse] if preset>=2 else []):candidate=fn(candidate)
        if preset==3:candidate=block_resynthesis(candidate)
        trace.append({'before':len(current),'after':len(candidate)})
        if len(candidate)>=len(current):break
        current=candidate
    return current,trace

def pauli_propagate(c,pauli,*,backward=False):
    """Clifford conjugation of sparse Pauli string, without building full matrix."""
    _static(c);n=c.n_qubits
    if len(pauli)!=n or set(pauli)-set('IXYZ'):raise ValidationError("invalid little endian Pauli string")
    v=list(pauli);sign=1
    for i in (reversed(c.instructions) if backward else c.instructions):
        if i.name=='barrier':continue
        if len(i.qubits)>2:raise ValidationError("only one/two-qubit Clifford gates allowed")
        u=instruction_matrix(i)
        if backward:u=u.conj().T
        from itertools import product
        def mat(word):
            x=np.array([[1]],complex)
            for p in word:x=np.kron(x,gate_matrix(p,(),1))
            return x
        old=mat([v[q] for q in i.qubits]);new=u@old@u.conj().T
        for word in product('IXYZ',repeat=len(i.qubits)):
            a=mat(word);coef=np.trace(a@new).real/len(a)
            if abs(abs(coef)-1)<1e-9 and np.allclose(new,round(coef)*a,atol=1e-9):
                sign*=round(coef)
                for q,p in zip(i.qubits,word):v[q]=p
                break
        else:raise ValidationError("Pauli image is not a single Pauli")
    return sign,''.join(v)

def interaction_graph(c):
    counts=defaultdict(int)
    for i in c:
        if len(i.qubits)==2:counts[tuple(sorted(i.qubits))]+=1
    return dict(counts)

def exact_placement(c,distances,*,pinned=None,reserved=()):
    """Enumerate small injective layouts minimizing weighted interaction distances."""
    d=np.asarray(distances,float);n=c.n_qubits
    if d.ndim!=2 or d.shape[0]!=d.shape[1] or not np.isfinite(d).all() or np.any(d<0):raise ValidationError("invalid distance matrix")
    if len(d)>9 or n>len(d):raise ResourceLimitExceeded("exact placement limited to nine physical wires")
    pins=dict(pinned or {});pool=[q for q in range(len(d)) if q not in reserved]
    if any(q not in range(n) or r not in pool for q,r in pins.items()) or len(set(pins.values()))!=len(pins):raise ValidationError("invalid pins")
    graph=interaction_graph(c);best=None
    for order in permutations(pool,n):
        if any(order[q]!=r for q,r in pins.items()):continue
        cost=sum(w*d[order[a],order[b]] for (a,b),w in graph.items())
        if best is None or cost<best[0]:best=(float(cost),order)
    if best is None:raise ValidationError("no feasible placement")
    return {'cost':best[0],'layout':best[1],'interactions':graph}

def timing_report(c,durations,*,tick=1.0,measurement_latency=0,reset_latency=0,conflicts=()):
    """ASAP schedule with quantized durations, classical dependencies, explicit resource conflict pairs."""
    import math
    if not np.isfinite(tick) or tick<=0 or any(not np.isfinite(x) or x<0 for x in list(durations.values())+[measurement_latency,reset_latency]):raise ValidationError("invalid timing")
    avail=[0]*c.n_qubits;classical=[0]*c.n_clbits;rows=[]
    conflict={q:set() for q in range(c.n_qubits)}
    for a,b in conflicts:
        if a not in conflict or b not in conflict:raise ValidationError("invalid conflict wire")
        conflict[a].add(b);conflict[b].add(a)
    for i in c:
        wires=set(i.qubits);resources=wires.union(*(conflict[q] for q in wires))
        start=max([avail[q] for q in resources]+([classical[i.condition[0]]] if i.condition else [0]))
        duration=0 if i.name=='barrier' else measurement_latency if i.name=='measure' else reset_latency if i.name=='reset' else durations.get(i.name,tick)
        end=start+math.ceil(duration/tick)*tick
        for q in resources:avail[q]=end
        if i.name=='measure':
            for cb in i.clbits:classical[cb]=end
        rows.append({'gate':i.name,'qubits':i.qubits,'start':start,'end':end})
    return {'makespan':max(avail+classical),'operations':rows}

def candidate_frontier(c,*,weights=None):
    """Pareto nondominated gate count/depth/weighted gate cost across compression presets."""
    from .compiler_a8 import circuit_cost
    candidates=[]
    for preset in range(4):
        x,trace=optimize_fixed(c,preset=preset);cost=circuit_cost(x,costs=weights)
        vals=(len(x),cost['wire_depth'],cost['weighted_cost'])
        candidates.append({'preset':preset,'circuit':x,'metrics':vals,'trace':trace})
    return [r for r in candidates if not any(all(a<=b for a,b in zip(s['metrics'],r['metrics'])) and s['metrics']!=r['metrics'] for s in candidates)]

def differential_cases(seed=0,cases=20,width=3,depth=12):
    if not 1<=width<=5 or not 1<=cases<=200 or not 1<=depth<=100:raise ValidationError("invalid fuzz budget")
    from .quantum.simulator import StatevectorSimulator
    rng=np.random.default_rng(seed);sim=StatevectorSimulator(max_qubits=5);records=[]
    for j in range(cases):
        x=CircuitIR(width)
        for _ in range(depth):
            q=int(rng.integers(width));choice=int(rng.integers(4))
            if choice==0:x.h(q)
            elif choice==1:x.rz(float(rng.normal()),q)
            elif choice==2:x.x(q)
            elif width>1:x.cx(q,(q+1)%width)
        y,_=optimize_fixed(x,preset=3);err=0.
        for k in range(1<<width):
            v=np.eye(1<<width)[k];err=max(err,float(np.linalg.norm(sim.statevector(x,v)-sim.statevector(y,v))))
        records.append({'case':j,'error':err,'passed':err<1e-9,'before':len(x),'after':len(y),'reproducer':None if err<1e-9 else x.to_json()})
    return records

class PauliFrame:
    """Track Pauli corrections through supported single-/two-wire Clifford gates."""
    def __init__(self,width):
        if not 1<=width<=500:raise ValidationError("invalid frame width")
        self.word='I'*width;self.phase=1+0j
    def propagate(self,circuit):
        if circuit.n_qubits!=len(self.word):raise ValidationError("frame width mismatch")
        sign,self.word=pauli_propagate(circuit,self.word);self.phase*=sign;return self
    def inject(self,wire,pauli):
        if not 0<=wire<len(self.word) or pauli not in 'IXYZ' or len(pauli)!=1:raise ValidationError("invalid frame correction")
        a=gate_matrix(pauli,(),1)@gate_matrix(self.word[wire],(),1)
        for name in 'IXYZ':
            b=gate_matrix(name,(),1);coef=np.trace(b@a)/2
            if np.isclose(abs(coef),1):
                self.word=self.word[:wire]+name+self.word[wire+1:];self.phase*=coef;return self
        raise ValidationError("invalid Pauli product")
