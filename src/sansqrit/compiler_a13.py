"""Bounded immutable compiler artifact caching, dependency analysis and verified scheduling."""
from __future__ import annotations
from collections import OrderedDict
from threading import RLock
import hashlib,json,time
from .compiler import compile_circuit,CompilerTarget,CompiledCircuit,_copy_validated
from .quantum.circuit_ir import CircuitIR
from .errors import ValidationError,ResourceLimitExceeded

def _json(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)
class CompileCache:
    """Process-local LRU. No user pass, callback, remote cache or executable object."""
    def __init__(self,*,max_bytes=16<<20,max_entries=256):
        if type(max_bytes)!=int or type(max_entries)!=int or min(max_bytes,max_entries)<1:raise ValidationError("invalid cache limits")
        self.max_bytes=max_bytes;self.max_entries=max_entries;self._cache=OrderedDict();self._lock=RLock();self.bytes=0;self.hits=0;self.misses=0;self.evictions=0
    def compile(self,c,*,target=None,bindings=None,optimize=True,fuse=False,verify=False,phase_polynomial=False,compression_preset=None,linear_reversible=False):
        from . import __version__
        if not isinstance(c,CircuitIR):raise ValidationError("cache expects typed CircuitIR")
        c=_copy_validated(c)
        if bindings is not None:c=c.bind(bindings,strict=True)
        t=target or CompilerTarget()
        if not isinstance(t,CompilerTarget):raise ValidationError("invalid target")
        opts=dict(optimize=optimize,fuse=fuse,verify=verify,phase_polynomial=phase_polynomial,compression_preset=compression_preset,linear_reversible=linear_reversible)
        raw=_json({"version":__version__,"source":c.to_dict(),"target":{"name":t.name,"basis":None if t.basis is None else sorted(t.basis),"coupling":t.coupling,"directed":t.directed},"options":opts})
        key=hashlib.sha256(raw.encode()).hexdigest()
        with self._lock:
            if key in self._cache:
                data=self._cache[key];self._cache.move_to_end(key);self.hits+=1
                a=json.loads(data)
                return CompiledCircuit(CircuitIR.from_dict(a["circuit"]),a["source_digest"],a["target"],a["passes"],a["verification"])
            self.misses+=1
        r=compile_circuit(c,target=t,**opts)
        data=_json({"circuit":r.circuit.to_dict(),"source_digest":r.source_digest,"target":r.target,"passes":r.passes,"verification":r.verification}).encode()
        with self._lock:
            if len(data)<=self.max_bytes:
                if key in self._cache:self.bytes-=len(self._cache.pop(key))
                while self._cache and (self.bytes+len(data)>self.max_bytes or len(self._cache)>=self.max_entries):
                    _,old=self._cache.popitem(last=False);self.bytes-=len(old);self.evictions+=1
                self._cache[key]=data;self.bytes+=len(data)
        return r
    def stats(self):return {"hits":self.hits,"misses":self.misses,"evictions":self.evictions,"bytes":self.bytes,"entries":len(self._cache)}

def dependency_report(c,*,max_operations=100000):
    """Conservative RAW/WAR/WAW order on quantum wires and classical bits."""
    if not isinstance(c,CircuitIR) or len(c)>max_operations:raise ResourceLimitExceeded("dependency budget")
    last_q={};last_write={};readers={};parents=[];levels=[]
    for k,i in enumerate(c):
        p={last_q[q] for q in i.qubits if q in last_q}
        cond=i.condition
        if cond:
            bit=cond[0]
            if bit in last_write:p.add(last_write[bit])
            readers.setdefault(bit,set()).add(k)
        for bit in i.clbits:
            if bit in last_write:p.add(last_write[bit])
            p.update(readers.get(bit,())-{k} if isinstance(readers.get(bit),set) else ())
            readers[bit]=set();last_write[bit]=k
        for q in i.qubits:last_q[q]=k
        parents.append(sorted(p));levels.append(1+max((levels[j] for j in p),default=0))
    return {"parents":parents,"levels":levels,"depth":max(levels,default=0),"scope":"conservative dependency DAG, not unrestricted commuting optimization"}
