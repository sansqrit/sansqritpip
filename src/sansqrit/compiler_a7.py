"""Bounded exact dynamic-instrument verification, symbolic templates and interchange tools."""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
from itertools import combinations
import hashlib,html,json,math,threading
import numpy as np
from .errors import ResourceLimitExceeded,ValidationError,FeatureNotAvailableError
from .quantum.circuit_ir import CircuitIR
from .quantum.simulator import apply_matrix,instruction_matrix,equivalent
from .compiler_passes import blank,append,dependency_graph

def instrument(c,*,max_qubits=4,max_branches=256,max_operations=512,max_bytes=64<<20):
    """Choi matrices by final classical register; each includes the quantum output.
    Unnormalized Choi convention, exact branch enumeration within floating precision."""
    n=c.n_qubits
    if n>min(max_qubits,5) or len(c)>max_operations or c.n_clbits>20:
        raise ResourceLimitExceeded("instrument width/operation budget")
    if not c.is_bound():
        raise ValidationError("instrument requires bound angles")
    d=1<<n
    branches=[(0,np.eye(d,dtype=complex))]
    ix=np.arange(d)
    def guard(k):
        if k>max_branches or 3*k*d*d*16>max_bytes:
            raise ResourceLimitExceeded("instrument branch budget")
    guard(1)
    for i in c:
        if i.name=="barrier":continue
        result=[]
        for bits,v in branches:
            if i.condition and ((bits>>i.condition[0])&1)!=i.condition[1]:
                result.append((bits,v));continue
            if i.name in {"measure","reset"}:
                local=[(bits,v)]
                for j,q in enumerate(i.qubits):
                    guard(2*len(local)+len(result))
                    nxt=[]
                    mask=((ix>>q)&1).astype(bool)
                    for cb,k in local:
                        for val in (0,1):
                            child=k.copy();child[mask!=bool(val),:]=0
                            if not np.any(child):continue
                            if i.name=="measure":
                                b=i.clbits[j];new=(cb&~(1<<b))|(val<<b)
                            else:
                                new=cb
                                if val:child=child[ix^(1<<q)]
                            nxt.append((new,child))
                    local=nxt
                result.extend(local)
            else:
                u=instruction_matrix(i)
                result.append((bits,np.column_stack([apply_matrix(v[:,j],n,u,i.qubits) for j in range(d)])))
            guard(len(result))
        branches=result
    keys={b for b,_ in branches}
    if (len(keys)*d**4+3*len(branches)*d*d)*16>max_bytes:
        raise ResourceLimitExceeded("instrument Choi memory budget")
    out={b:np.zeros((d*d,d*d),complex) for b in keys}
    for b,k in branches:
        v=k.reshape(-1,order="F");out[b]+=np.outer(v,v.conj())
    return out

def equivalent_instrument(a,b,**limits):
    if (a.n_qubits,a.n_clbits)!=(b.n_qubits,b.n_clbits):return False
    x,y=instrument(a,**limits),instrument(b,**limits)
    if set(x)!=set(y):return False
    return all(np.allclose(x[k],y[k],atol=1e-9,rtol=1e-9) for k in x)

def lower_multicontrol(c,*,max_wires=8,max_operations=100000):
    """Ancilla-free parity phase synthesis; exact phase, exponential in controls."""
    out=blank(c)
    for i in c:
        if i.name not in {"MCX","MCZ"}:
            append(out,i);continue
        qs=i.qubits;m=len(qs)
        if m>max_wires or len(out)+m*(1<<m)>max_operations:
            raise ResourceLimitExceeded("multi-control parity synthesis exceeds budget")
        def emit(name,qubits,params=()):out.append(name,qubits,params,condition=i.condition)
        if i.name=="MCX":emit("H",[qs[-1]])
        for k in range(1,m+1):
            theta=math.pi*(-1)**(k-1)/(1<<(m-1))
            for subset in combinations(qs,k):
                p=subset[-1]
                for q in subset[:-1]:emit("CNOT",[q,p])
                emit("Phase",[p],[theta])
                for q in reversed(subset[:-1]):emit("CNOT",[q,p])
        if i.name=="MCX":emit("H",[qs[-1]])
    return out

class CircuitTemplates:
    """Thread-safe, bounded cache of compiled unbound IR. No numeric result caching."""
    def __init__(self,max_entries=32,max_bytes=8<<20):
        if type(max_entries)!=int or not 1<=max_entries<=4096 or max_bytes<1:raise ValidationError("invalid cache budget")
        self.max_entries=max_entries;self.max_bytes=max_bytes;self.items=OrderedDict();self._bytes=0;self.hits=0;self.misses=0;self.lock=threading.RLock()
    def compile(self,c,*,target=None,optimize=True):
        from .compiler import compile_circuit,CompilerTarget
        target=target or CompilerTarget()
        # Includes full parameter-expression tree, topology, basis, target and settings.
        raw=c.to_json(sort_keys=True)
        key=hashlib.sha256(json.dumps([raw,target.coupling,sorted(target.basis) if target.basis is not None else None,target.name,target.directed,optimize],sort_keys=True).encode()).hexdigest()
        with self.lock:
            if key in self.items:
                payload,size=self.items.pop(key);self.items[key]=(payload,size);self.hits+=1
            else:
                self.misses+=1;payload=compile_circuit(c,target=target,optimize=optimize).circuit.to_json(sort_keys=True)
                size=len(payload.encode())
                if size<=self.max_bytes:
                    while self.items and (len(self.items)>=self.max_entries or self._bytes+size>self.max_bytes):
                        _,(_,old)=self.items.popitem(last=False);self._bytes-=old
                    self.items[key]=(payload,size);self._bytes+=size
        return CircuitIR.from_json(payload)
    def bind(self,c,values,*,target=None,optimize=True,verify=True):
        template=self.compile(c,target=target,optimize=optimize)
        out=template.bind(values,strict=True)
        if not out.is_bound():raise ValidationError("template binding must bind all remaining symbols")
        if verify:
            original=c.bind(values,strict=True)
            if not original.is_bound():raise ValidationError("template verification requires fully bound source")
            if any(not i.is_gate and i.name!="barrier" or i.condition for i in original):
                ok=equivalent_instrument(original,out)
            else:
                if c.n_qubits>8:raise ResourceLimitExceeded("exact template equivalence supports <=8 qubits")
                ok=equivalent(original,out,up_to_global_phase=False,max_qubits=8)
            if not ok:raise ValidationError("template semantic mismatch")
        return out
    def stats(self):
        with self.lock:return {"entries":len(self.items),"bytes":self._bytes,"hits":self.hits,"misses":self.misses}

class CompositeLibrary:
    """Local explicit registration; no code loading. Templates are validated gate-only typed IR."""
    def __init__(self):self._items={}
    def register(self,name,c):
        from .compiler import _copy_validated
        if not isinstance(name,str) or not name.isidentifier() or name in self._items:raise ValidationError("invalid or duplicate composite name")
        if c.n_qubits>8 or c.n_clbits or not len(c) or len(c)>4096 or any(not i.is_gate or i.condition for i in c):
            raise ValidationError("bounded gate-only template required")
        self._items[name]=_copy_validated(c).to_json(sort_keys=True)
    def append(self,dest,name,wires,bindings=None,*,inverse=False):
        if name not in self._items:raise ValidationError("unknown composite")
        c=CircuitIR.from_json(self._items[name]);wires=tuple(wires)
        if len(wires)!=c.n_qubits or len(set(wires))!=len(wires) or any(type(w)!=int or not 0<=w<dest.n_qubits for w in wires):raise ValidationError("invalid composite wires")
        if bindings is not None:c=c.bind(bindings,strict=True)
        if inverse:c=c.inverse()
        # Validate all instructions before modifying destination.
        temp=CircuitIR(dest.n_qubits,dest.n_clbits,global_phase=c.global_phase)
        for i in c:temp.append(i.name,tuple(wires[q] for q in i.qubits),i.params,matrix=i.matrix,label=i.label)
        dest.instructions.extend(temp.instructions);dest.global_phase+=temp.global_phase
        return dest

def format_manifest():
    """No optional SDK is probed or executed merely to list capability."""
    return {
      "sqir":{"import":True,"export":True,"symbolic":True,"dynamic":True,"global_phase":True,"custom_unitary":True},
      "qasm2":{"import":True,"export":True,"symbolic":False,"dynamic":"subset","global_phase":False,"custom_unitary":False},
      "qasm3":{"import":True,"export":True,"symbolic":True,"dynamic":"subset","global_phase":False,"custom_unitary":False},
      "svg":{"import":False,"export":True,"diagram_only":True},
      **{f:{"import":False,"export":True,"optional_dependency":f,"symbolic":False,"dynamic":False,"global_phase":False,"custom_unitary":False} for f in ("qiskit","cirq","braket","pennylane")}
    }

def roundtrip_report(cases,formats=("sqir","qasm2","qasm3"),*,seed=9,bindings=3):
    from .compiler import export_circuit,decompile
    rng=np.random.default_rng(seed);reports=[]
    for label,c in cases.items():
        for fmt in formats:
            record={"case":label,"format":fmt}
            try:
                d=decompile(export_circuit(c,fmt))
                if {p.name for p in c.parameters}!={p.name for p in d.parameters}:raise ValidationError("parameter identities changed")
                good=True
                for _ in range(bindings if c.parameters else 1):
                    vals={p.name:float(rng.uniform(-np.pi,np.pi)) for p in c.parameters}
                    x=c.bind(vals,strict=True);y=d.bind(vals,strict=True)
                    if any(not i.is_gate and i.name!="barrier" or i.condition for i in x):
                        good &= equivalent_instrument(x,y)
                    else:
                        if x.n_qubits>8:raise ResourceLimitExceeded("roundtrip exact check <=8 qubits")
                        good &= equivalent(x,y,up_to_global_phase=False,max_qubits=8)
                record.update(status="passed" if good else "failed",reason="semantic verification")
            except (FeatureNotAvailableError,ResourceLimitExceeded) as e:record.update(status="unsupported",reason=str(e))
            except ValidationError as e:record.update(status="rejected",reason=str(e))
            reports.append(record)
    return reports

def circuit_svg(c,*,max_wires=50,max_ops=150):
    """Standalone escaped SVG, no remote assets or script; circuit schematic only."""
    if c.n_qubits+c.n_clbits>max_wires or len(c)>max_ops:raise ResourceLimitExceeded("diagram bounds")
    lanes=c.n_qubits+c.n_clbits;w=max(240,100+80*len(c));h=70+42*lanes
    def line(x1,y1,x2,y2,stroke="#334155",dash=""):
        return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="1.5" {dash}/>'
    def label(x,y,s,size=13):return f'<text x="{x}" y="{y}" fill="#0f172a" font-size="{size}" font-family="sans-serif" text-anchor="middle">{html.escape(str(s))}</text>'
    y=lambda q:50+42*q
    p=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}"><rect width="{w}" height="{h}" fill="#fff"/>']
    for q in range(lanes):
        p.extend([label(32,y(q)+4,f"q{q}" if q<c.n_qubits else f"c{q-c.n_qubits}"),line(60,y(q),w-15,y(q),dash='stroke-dasharray="5 3"' if q>=c.n_qubits else "")])
    for j,i in enumerate(c):
        x=90+80*j;qs=list(i.qubits)+[c.n_qubits+b for b in i.clbits]
        if i.condition:qs.append(c.n_qubits+i.condition[0])
        if not qs:continue
        p.append(line(x,y(min(qs)),x,y(max(qs))))
        for q in i.qubits:
            p.append(f'<rect x="{x-28}" y="{y(q)-14}" width="56" height="28" rx="4" fill="#e0f2fe" stroke="#0369a1"/>')
            p.append(label(x,y(q)+4,i.name,10))
        for b in i.clbits:p.append(label(x,y(c.n_qubits+b)-5,"M"))
        if i.condition:p.append(label(x,y(c.n_qubits+i.condition[0])-5,"="+str(i.condition[1])))
    return "".join(p)+"</svg>"
