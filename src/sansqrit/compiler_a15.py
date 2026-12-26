"""Verified small linear superoptimization, conservative measurement deferral,
and persistent symbolic compilation. Local trusted artifact storage only."""
from __future__ import annotations
from contextlib import closing
from collections import deque
from functools import lru_cache
from hashlib import sha256
from itertools import islice
import json,sqlite3,time
from .compiler import _copy_validated,_blank,_append,compile_circuit,CompilerTarget
from .compiler_a12 import linear_map
from .compiler_a7 import equivalent_instrument
from .quantum.circuit_ir import CircuitIR
from .quantum.simulator import equivalent
from .errors import ValidationError,ResourceLimitExceeded,FeatureNotAvailableError

@lru_cache(maxsize=3)
def _linear_table(n):
    if not 2<=n<=4:raise ValidationError("linear table width 2..4")
    eye=tuple(1<<i for i in range(n));parent={eye:None};q=deque([eye])
    while q:
        s=q.popleft()
        for a in range(n):
            for b in range(n):
                if a==b:continue
                t=list(s);t[b]^=t[a];t=tuple(t)
                if t not in parent:parent[t]=(s,a,b);q.append(t)
    return parent

def linear_superopt(c,*,max_operations=10000,verify=True):
    """Minimum CNOT count over all-to-all 2..4-wire GF(2) subcircuits.
    SWAP cost is three CNOTs. Barriers, labels, conditions and wider blocks
    are retained. No directed topology assumption.
    """
    c=_copy_validated(c)
    if len(c)>max_operations:raise ResourceLimitExceeded("operation budget")
    start=time.perf_counter();out=_blank(c);block=[];reports=[]
    def flush():
        if not block:return
        wires=sorted({q for i in block for q in i.qubits});cost=sum(3 if i.name=="SWAP" else 1 for i in block)
        if len(wires)>4:
            for i in block:_append(out,i)
            block.clear();return
        rows=linear_map(c.n_qubits,block)
        key=tuple(sum(((rows[q]>>p)&1)<<j for j,p in enumerate(wires)) for q in wires)
        table=_linear_table(len(wires));moves=[];x=key
        while table[x] is not None:
            x,a,b=table[x];moves.append((wires[a],wires[b]))
        cand=CircuitIR(c.n_qubits)
        for a,b in reversed(moves):cand.cx(a,b)
        if linear_map(c.n_qubits,cand)!=rows:raise ValidationError("linear synthesis semantic mismatch")
        for i in cand if len(cand)<cost else block:_append(out,i)
        reports.append({"wires":wires,"before_cnot_cost":cost,"after_cnot_cost":min(cost,len(cand)),"table_states":len(table)})
        block.clear()
    for i in c:
        if i.name in ("CNOT","SWAP") and not i.condition and not i.label:block.append(i)
        else:flush();_append(out,i)
    flush()
    if len(out)>max_operations:raise ResourceLimitExceeded("output operation budget")
    if verify:
        if c.n_qubits>6:raise ResourceLimitExceeded("reference verification <=6 wires; disable explicitly for large circuits")
        ok=equivalent_instrument(c,out) if any(i.condition or not i.is_gate and i.name!="barrier" for i in c) else equivalent(c,out,up_to_global_phase=False,max_qubits=6)
        if not ok:raise ValidationError("superoptimizer reference mismatch")
    return {"circuit":out,"blocks":reports,"seconds":time.perf_counter()-start,"reference_verified":verify,"scope":"exact all-to-all CNOT-count optimum per eligible linear block"}

def defer_measurements(c,*,verify=True):
    """Coherently defer single-write computational-basis measurements.
    Only supported conditional one-qubit gates are lifted; any later ordinary
    use of the measured wire, reset, overwrite or uninitialized control refuses.
    """
    c=_copy_validated(c);out=_blank(c);measured={};used=set();pending=[]
    supported={"X":"CNOT","Y":"CY","Z":"CZ","H":"CH","Rx":"CRx","Ry":"CRy","Rz":"CRz","Phase":"CP","U1":"CP"}
    for i in c:
        if i.name=="barrier":
            if set(i.qubits)&used:raise FeatureNotAvailableError("barrier crosses deferred wire")
            _append(out,i);continue
        if i.name=="measure":
            if i.condition or any(q in used for q in i.qubits) or any(b in measured for b in i.clbits):raise FeatureNotAvailableError("measurement overwrite/condition unsupported")
            for q,b in zip(i.qubits,i.clbits):measured[b]=q;used.add(q);pending.append((q,b))
            continue
        if i.name=="reset" or set(i.qubits)&used:raise FeatureNotAvailableError("post-measurement measured-wire operation or reset unsupported")
        if i.condition:
            b,v=i.condition
            if b not in measured or i.name not in supported or len(i.qubits)!=1 or i.label:raise FeatureNotAvailableError("unsupported deferred condition")
            q=measured[b]
            if not v:out.x(q)
            out.append(supported[i.name],[q,i.qubits[0]],i.params)
            if not v:out.x(q)
        else:_append(out,i)
    for q,b in pending:out.measure(q,b)
    if verify:
        if not equivalent_instrument(c,out):raise ValidationError("deferred measurement instrument mismatch")
    return {"circuit":out,"deferred":len(pending),"reference_verified":verify,"scope":"restricted exact computational-basis measurement deferral"}

def _json(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

class PersistentTemplates:
    """Version/target/tenant scoped symbolic template LRU in local SQLite.
    No statevector, numeric result or external executable code is persisted.
    Caller authenticates tenant; checksum detects corruption, not malicious rewrites.
    """
    def __init__(self,path,*,max_bytes=32<<20,max_payload=4<<20,max_entries=256):
        if any(type(v)!=int or v<1 for v in (max_bytes,max_payload,max_entries)):raise ValidationError("positive cache bounds")
        self.path=str(path);self.max_bytes=max_bytes;self.max_payload=min(max_payload,max_bytes);self.max_entries=max_entries
        self.hits=0;self.misses=0;self.evictions=0
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS templates (key TEXT PRIMARY KEY, raw BLOB NOT NULL, checksum TEXT NOT NULL,touched INTEGER NOT NULL)")
    def prepare(self,c,*,tenant="local",target=None,optimize=True):
        from . import __version__
        if not isinstance(tenant,str) or not 1<=len(tenant)<=128:raise ValidationError("invalid tenant")
        c=_copy_validated(c);t=target or CompilerTarget()
        if not isinstance(t,CompilerTarget):raise ValidationError("invalid compiler target")
        data=_json({"version":__version__,"source":c.to_dict(),"tenant":tenant,"target":{"name":t.name,"basis":sorted(t.basis) if t.basis is not None else None,"coupling":t.coupling,"directed":t.directed},"optimize":optimize})
        if len(data)>self.max_payload:raise ResourceLimitExceeded("template source size")
        key=sha256(data).hexdigest()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT length(raw),CASE WHEN length(raw)<=? THEN raw END,checksum FROM templates WHERE key=?",(self.max_payload,key)).fetchone()
            if row:
                if row[1] is None or sha256(row[1]).hexdigest()!=row[2]:raise ValidationError("template checksum failure")
                try:out=CircuitIR.from_json(row[1].decode())
                except (ValueError,TypeError,KeyError) as exc:raise ValidationError("invalid template") from exc
                from .compiler_passes import validate_target
                validate_target(out,t);self.hits+=1
                db.execute("UPDATE templates SET touched=? WHERE key=?",(time.time_ns(),key))
                return out
        self.misses+=1;out=compile_circuit(c,target=t,optimize=optimize).circuit;payload=out.to_json(sort_keys=True).encode()
        if len(payload)<=self.max_payload:
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                existing=db.execute("SELECT 1 FROM templates WHERE key=?",(key,)).fetchone()
                if not existing:
                    count,size=db.execute("SELECT COUNT(*),COALESCE(SUM(length(raw)),0) FROM templates").fetchone()
                    while count>=self.max_entries or size+len(payload)>self.max_bytes:
                        old,n=db.execute("SELECT key,length(raw) FROM templates ORDER BY touched,key LIMIT 1").fetchone()
                        db.execute("DELETE FROM templates WHERE key=?",(old,));count-=1;size-=n;self.evictions+=1
                    db.execute("INSERT INTO templates VALUES (?,?,?,?)",(key,payload,sha256(payload).hexdigest(),time.time_ns()))
        return out
    def bind(self,c,values,*,verify=True,**options):
        from collections.abc import Mapping
        c=_copy_validated(c)
        if not isinstance(values,Mapping):values=list(values)
        source=c.bind(values,strict=True)
        if isinstance(values,Mapping):
            by_name={p.name:p for p in c.parameters}
            mapping={by_name[k] if isinstance(k,str) else k:float(v) for k,v in values.items()}
        else:mapping=dict(zip(c.parameters,values))
        if not source.is_bound():raise ValidationError("all source symbols must be bound")
        t=self.prepare(c,**options);out=t.bind({p:mapping[p] for p in t.parameters},strict=True)
        if not out.is_bound():raise ValidationError("symbolic template remains unbound")
        if verify:
            dynamic=any(i.condition or not i.is_gate and i.name!="barrier" for i in source)
            if dynamic:ok=equivalent_instrument(source,out)
            elif c.n_qubits<=6:ok=equivalent(source,out,up_to_global_phase=False,max_qubits=6)
            else:raise ResourceLimitExceeded("bound reference verifies <=6 wires")
            if not ok:raise ValidationError("symbolic template verification failed")
        return out
    def sweep(self,c,rows,*,max_rows=1024,**options):
        values=list(islice(iter(rows),max_rows+1))
        if len(values)>max_rows:raise ResourceLimitExceeded("sweep row budget")
        return [self.bind(c,v,**options) for v in values]
    def stats(self):
        with closing(sqlite3.connect(self.path)) as db, db:n,b=db.execute("SELECT COUNT(*),COALESCE(SUM(length(raw)),0) FROM templates").fetchone()
        return {"hits":self.hits,"misses":self.misses,"evictions":self.evictions,"entries":n,"logical_bytes":b}
