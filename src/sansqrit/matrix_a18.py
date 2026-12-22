"""Bounded, exact complex128 numerical expression sessions and analytic JVPs.

Each trusted local session owns a separate in-memory result table; there are
no cross-session lookups or global caches. Results have immutable byte backing.
The storage budget is exact retained encoded payload bytes, plus fixed-size
accounted key/shape metadata; process RSS and temporary work have separate bounds.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import OrderedDict
from hashlib import sha256
from threading import RLock
from math import prod
import math,time,uuid,hmac,secrets
import numpy as np
from scipy.linalg import block_diag as dense_block_diag
from .errors import ValidationError,ResourceLimitExceeded
from .matrix_a9 import Expr,matrix,add,kron,block_diag,adjoint
from .matrix_a10 import encode_expression,decode_expression
from .quantum.parameters import Parameter,ParameterExpression

@dataclass(frozen=True,slots=True)
class MatrixResult:
    session_id:str
    digest:str
    shape:tuple
    _payload:bytes
    _signature:bytes
    @property
    def value(self):
        return np.frombuffer(self._payload,"<c16").reshape(self.shape)
    @property
    def nbytes(self):
        return len(self._payload)

class NumericSession:
    """Explicit bounded evaluation table, with immutable result handles.
    Cache policy: LRU, work_priority or disabled. A digest encodes *bound*
    content including dependencies; changed inputs invalidate only descendants.
    No untrusted Python isolation, disk or network access; local session ownership.
    """
    def __init__(self,*,max_bytes=16<<20,max_entries=256,max_elements=1<<18,
                 max_workspace_bytes=64<<20,max_work=100_000_000,
                 max_nodes=2048,policy="work_priority",timeout=10.):
        vals=(max_bytes,max_entries,max_elements,max_workspace_bytes,max_work,max_nodes)
        if any(type(v)!=int or v<1 for v in vals) or not math.isfinite(timeout) or timeout<=0 or policy not in ("lru","work_priority","disabled"):raise ValidationError("invalid numeric session budget")
        if max_elements>1<<22 or max_nodes>10000 or max_workspace_bytes>512<<20 or max_work>10**10 or max_entries>100000 or max_bytes>512<<20:raise ResourceLimitExceeded("numeric session upper limits")
        self.max_bytes=max_bytes;self.max_entries=max_entries;self.max_elements=max_elements
        self.max_workspace_bytes=max_workspace_bytes;self.max_work=max_work;self.max_nodes=max_nodes
        self.policy=policy;self.timeout=timeout;self._id=uuid.uuid4().hex;self._secret=secrets.token_bytes(32)
        self._cache=OrderedDict();self._bytes=0;self._lock=RLock();self._closed=False
        self._totals={k:0 for k in ("hits","misses","evictions","admitted","rejected","work")}
    def _check_open(self):
        if self._closed:raise ValidationError("numeric session closed")
    def stats(self):
        with self._lock:
            return {**self._totals,"entries":len(self._cache),"retained_bytes":self._bytes,"max_bytes":self.max_bytes,"max_entries":self.max_entries,"policy":self.policy,"closed":self._closed}
    def clear(self):
        with self._lock:self._cache.clear();self._bytes=0
    def close(self):
        with self._lock:self.clear();self._closed=True
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def resolve(self,handle):
        """Resolve only this session's immutable, content-checked result handle.
        Eviction does not revoke already returned immutable result data.
        """
        with self._lock:
            self._check_open()
            if not isinstance(handle,MatrixResult) or handle.session_id!=self._id:raise ValidationError("foreign numeric result")
            if len(handle.shape)!=2 or any(type(n)!=int or n<1 for n in handle.shape) or prod(handle.shape)>self.max_elements or len(handle._payload)!=16*prod(handle.shape):raise ValidationError("invalid result handle")
            if not hmac.compare_digest(handle._signature,self._sign(handle.digest,handle.shape,handle._payload)):raise ValidationError("result handle integrity")
            # Handles are immutable and session-local. Check matching active entry
            # if present; evicted handles remain usable by the trusted caller.
            rec=self._cache.get(handle.digest)
            if rec is not None and rec[0]!=handle:raise ValidationError("result handle content mismatch")
            return handle.value
    def _sign(self,digest,shape,payload):
        mac=hmac.new(self._secret,digest.encode()+repr(shape).encode(),sha256);mac.update(payload);return mac.digest()
    @staticmethod
    def _charge_size(handle):
        return handle.nbytes+128  # explicit metadata accounting, not Python allocator RSS
    def _admit(self,key,h,work):
        size=self._charge_size(h)
        if self.policy=="disabled" or size>self.max_bytes:
            self._totals["rejected"]+=1;return
        score=work/size
        if self.policy=="lru":victims=list(self._cache)
        else:victims=sorted(self._cache,key=lambda k:self._cache[k][2])
        evict=[];used=self._bytes;count=len(self._cache)
        for k in victims:
            if used+size<=self.max_bytes and count<self.max_entries:break
            r=self._cache[k]
            if self.policy=="work_priority" and r[2]>=score:break
            evict.append(k);used-=r[1];count-=1
        if used+size>self.max_bytes or count>=self.max_entries:
            self._totals["rejected"]+=1;return
        for k in evict:
            self._bytes-=self._cache.pop(k)[1];self._totals["evictions"]+=1
        self._cache[key]=(h,size,score);self._bytes+=size;self._totals["admitted"]+=1
    def _bind(self,expr,bindings):
        """Validate complete structural graph, then substitute each named leaf once."""
        if not isinstance(expr,Expr) or not isinstance(bindings,dict):raise ValidationError("expression and binding mapping required")
        cap=min(32<<20,self.max_workspace_bytes)
        active=set();seen=set();raw_bytes=0
        def guard(x,depth=0):
            nonlocal raw_bytes
            if not isinstance(x,Expr) or not isinstance(x.shape,tuple) or len(x.shape)!=2 or any(type(n)!=int or n<1 for n in x.shape):raise ValidationError("invalid expression shape")
            if depth>128 or id(x) in active:raise ResourceLimitExceeded("expression traversal limit")
            if id(x) in seen:return
            if len(seen)+len(active)>=self.max_nodes or not isinstance(x.args,tuple) or not isinstance(x.payload,bytes):raise ResourceLimitExceeded("expression node limit")
            if prod(x.shape)>self.max_elements:raise ResourceLimitExceeded("numeric element limit; use coordinate query")
            raw_bytes+=len(x.payload)*2+256+80*len(x.args)
            if raw_bytes>cap:raise ResourceLimitExceeded("encoded expression budget")
            active.add(id(x))
            for child in x.args:guard(child,depth+1)
            active.remove(id(x));seen.add(id(x))
        guard(expr)
        root=decode_expression(encode_expression(expr,max_nodes=self.max_nodes,max_bytes=cap),max_nodes=self.max_nodes,max_bytes=cap)
        local={};names=set();leaf={}
        def f(x):
            if x.digest in local:return local[x.digest]
            if x.op=="parameter":
                name=x.payload.decode();names.add(name)
                if name not in bindings:raise ValidationError("missing matrix parameter "+name)
                if prod(x.shape)>self.max_elements:raise ResourceLimitExceeded("parameter element cap")
                if name not in leaf:
                    v=np.asarray(bindings[name],dtype="<c16")
                    if v.shape!=x.shape:raise ValidationError("parameter shape mismatch")
                    leaf[name]=matrix(v)
                out=leaf[name]
                if out.shape!=x.shape:raise ValidationError("inconsistent parameter shape")
            elif not x.args:out=x
            else:out=Expr(x.op,x.shape,tuple(f(a) for a in x.args),x.payload)
            local[x.digest]=out;return out
        e=f(root)
        if set(bindings)!=names:raise ValidationError("unexpected matrix binding")
        return e
    def evaluate(self,expr,bindings=None,*,cancel=None):
        """Evaluate a bound or named-leaf expression; report actual hits/misses.
        Work estimate counts complex multiply/add units, not hardware FLOPs.
        Deadline/cancellation checked at every operation boundary; native BLAS
        operations are bounded by size/work and are not hard-interruptible.
        """
        with self._lock:
            self._check_open()
            start=time.monotonic();old=self.stats();work=0;local={};local_bytes=0;computed=[];cached=[]
            def check():
                if cancel is not None and cancel.is_set():raise ResourceLimitExceeded("numeric evaluation cancelled")
                if time.monotonic()-start>self.timeout:raise ResourceLimitExceeded("numeric evaluation deadline")
            check();e=self._bind(expr,{} if bindings is None else bindings);binding_seconds=time.monotonic()-start
            def f(x,depth=0):
                nonlocal local_bytes,work
                check()
                if depth>128 or len(local)>=self.max_nodes:raise ResourceLimitExceeded("numeric traversal cap")
                k=x.digest;r,c=x.shape;n=r*c
                if k in local:return local[k]
                if n>self.max_elements:raise ResourceLimitExceeded("numeric output element cap; use coordinate query for large structured DAGs")
                if k in self._cache:
                    self._totals["hits"]+=1;h,_,_=self._cache[k];self._cache.move_to_end(k);cached.append(k)
                    if local_bytes+h.nbytes>self.max_workspace_bytes:raise ResourceLimitExceeded("numeric local workspace")
                    local[k]=h;local_bytes+=h.nbytes;return h
                self._totals["misses"]+=1;before=work
                vs=[f(a,depth+1).value for a in x.args]
                # 3 output-sized buffers conservatively account for output,
                # contiguous conversion and immutable byte copy, in addition
                # to local retained result arrays; BLAS internals excluded.
                if local_bytes+48*n>self.max_workspace_bytes:raise ResourceLimitExceeded("numeric workspace cap")
                op=x.op;charge=n*(2*x.args[0].shape[1] if op=="matmul" else 1)
                if work+charge>self.max_work:raise ResourceLimitExceeded("numeric work cap")
                work+=charge;self._totals["work"]+=charge
                if op=="dense":v=np.frombuffer(x.payload,"<c16").reshape(x.shape)
                elif op=="identity":v=np.eye(r,dtype=complex)
                elif op=="diagonal":v=np.diag(np.frombuffer(x.payload,"<c16"))
                elif op=="permutation":v=np.eye(r,dtype=complex)[:,np.frombuffer(x.payload,"<i8")]
                elif op=="matmul":v=vs[0]@vs[1]
                elif op=="kron":v=np.kron(*vs)
                elif op=="add":v=vs[0]+vs[1]
                elif op=="adjoint":v=vs[0].conj().T
                elif op=="block_diag":v=dense_block_diag(*vs)
                else:raise ValidationError("unsupported numeric operation")
                check()
                if v.shape!=x.shape or not np.isfinite(v).all():raise ValidationError("invalid numeric result")
                payload=np.ascontiguousarray(v,dtype="<c16").tobytes();h=MatrixResult(self._id,k,x.shape,payload,self._sign(k,x.shape,payload))
                local[k]=h;local_bytes+=h.nbytes;computed.append(k);self._admit(k,h,work-before)
                return h
            h=f(e);after=self.stats()
            return {"handle":h,"value":h.value,"computed":tuple(computed),"cached":tuple(cached),"work":work,"hits":after["hits"]-old["hits"],"misses":after["misses"]-old["misses"],"seconds":time.monotonic()-start,"binding_seconds":binding_seconds,"evaluation_seconds":max(0.,time.monotonic()-start-binding_seconds),"retained_bytes":after["retained_bytes"],"local_payload_bytes":local_bytes}
    def evaluate_batch(self,expr,rows,*,max_rows=256,cancel=None):
        from itertools import islice
        if type(max_rows)!=int or not 1<=max_rows<=1024:raise ValidationError("invalid batch cap")
        rows=list(islice(iter(rows),max_rows+1))
        if len(rows)>max_rows:raise ResourceLimitExceeded("numeric batch row cap")
        # Returned arrays have a separate cap, including repeated results.
        if not isinstance(expr,Expr):raise ValidationError("expected expression")
        if len(rows)*16*prod(expr.shape)>self.max_workspace_bytes:raise ResourceLimitExceeded("numeric batch output cap")
        return [self.evaluate(expr,row,cancel=cancel) for row in rows]
    def jvp(self,expr,bindings,tangents):
        """Analytic real-directional derivative through all expression node
        types; complex matrix entries and adjoints are supported. Tangents
        specify the derivative of each supplied leaf, e.g. nonlinear RX.
        """
        if not isinstance(tangents,dict) or not set(tangents)<=set(bindings):raise ValidationError("invalid tangent mapping")
        # Validate full graph and bindings using normal evaluation contract.
        bound=self._bind(expr,bindings);memo={};nodes=0
        def dual(x,y,depth=0):
            nonlocal nodes
            if depth>128 or nodes>=self.max_nodes:raise ResourceLimitExceeded("tangent graph cap")
            if x.digest in memo:return memo[x.digest]
            nodes+=1
            if prod(x.shape)>self.max_elements:raise ResourceLimitExceeded("tangent element cap")
            if x.op=="parameter":
                name=x.payload.decode();d=matrix(tangents[name]) if name in tangents else None
                if d is not None and d.shape!=x.shape:raise ValidationError("tangent shape mismatch")
            elif not x.args:d=None
            else:
                ds=[dual(a,b,depth+1) for a,b in zip(x.args,y.args)]
                v=y.args
                if x.op=="add":
                    terms=[a for a in ds if a is not None];d=None if not terms else terms[0] if len(terms)==1 else add(*terms)
                elif x.op in ("matmul","kron"):
                    def combine(a,b):
                        if x.op=="matmul":return Expr("matmul",x.shape,(a,b))
                        return kron(a,b)
                    terms=[]
                    if ds[0] is not None:terms.append(combine(ds[0],v[1]))
                    if ds[1] is not None:terms.append(combine(v[0],ds[1]))
                    d=None if not terms else terms[0] if len(terms)==1 else add(*terms)
                elif x.op=="adjoint":d=None if ds[0] is None else adjoint(ds[0])
                elif x.op=="block_diag":
                    d=None if all(a is None for a in ds) else block_diag(*(a if a is not None else matrix(np.zeros(b.shape,complex)) for a,b in zip(ds,v)))
                else:raise ValidationError("unsupported tangent node")
            memo[x.digest]=d;return d
        d=dual(expr,bound)
        v=self.evaluate(bound)
        g=self.evaluate(d if d is not None else matrix(np.zeros(bound.shape,complex)))
        return {"value":v["value"],"derivative":g["value"],"primal":v,"tangent":g}

def rotation_block(axis,angle,values,wrt):
    """Analytic RX/RY/RZ block and derivative w.r.t. a real scalar parameter.
    Supports native nonlinear ParameterExpression chain rule.
    """
    if axis not in ("X","Y","Z") or not isinstance(angle,ParameterExpression) or not isinstance(wrt,Parameter):raise ValidationError("rotation block expression")
    a=float(angle.evaluate(values));da=float(angle.diff(wrt).evaluate(values))
    if not math.isfinite(a) or not math.isfinite(da):raise ValidationError("nonfinite rotation binding")
    P={"X":np.array([[0,1],[1,0]],complex),"Y":np.array([[0,-1j],[1j,0]],complex),"Z":np.diag([1.,-1.]).astype(complex)}[axis]
    U=np.cos(a/2)*np.eye(2)-1j*np.sin(a/2)*P
    return U,(-.5j*da)*(P@U)


class CircuitExpressionPlan:
    """Compile a bounded static PQC to a reusable matrix expression DAG.
    Parameter identifiers come from CircuitIR; fixed gate matrices and
    parametric gate slots remain stable over all numeric rebindings.
    The dense gate embedding is restricted to <=6 qubits; this is not the
    structural 500-wire path. Real derivatives include shared/nonlinear angles.
    """
    def __init__(self,circuit,*,max_qubits=6,max_gates=256):
        from .compiler import _copy_validated
        from .matrix_a10 import parameter
        from .matrix_a9 import identity
        self.circuit=_copy_validated(circuit);c=self.circuit;n=c.n_qubits
        if type(max_qubits)!=int or not 1<=max_qubits<=6 or type(max_gates)!=int or not 1<=max_gates<=256 or n>max_qubits or len(c)>max_gates:raise ResourceLimitExceeded("circuit expression bound")
        if any(not i.is_gate or i.condition for i in c):raise ValidationError("static gate-only circuit expression")
        self.n=n;self.slots=[];d=1<<n
        factors=[matrix(np.eye(d)*np.exp(1j*c.global_phase))]
        allowed={"Rx","Ry","Rz","RXX","RYY","RZZ","RZX","Phase","CP","U1"}
        for j,i in enumerate(c):
            if i.parameters:
                if i.name not in allowed or len(i.params)!=1:raise ValidationError("unsupported parameterized matrix slot")
                name="gate_"+str(j);self.slots.append((name,i));g=parameter(name,(d,d))
            else:g=matrix(self._embed(i))
            factors.append(g)
        # Balanced chronological product; preserves noncommutative ordering
        # and limits expression depth as circuit length grows.
        def combine(lo,hi):
            if hi-lo==1:return factors[lo]
            mid=(lo+hi)//2
            return Expr("matmul",(d,d),(combine(mid,hi),combine(lo,mid)))
        self.expression=combine(0,len(factors))
    def _embed(self,i,local=None):
        from .quantum.simulator import apply_matrix,instruction_matrix
        d=1<<self.n;U=instruction_matrix(i) if local is None else local
        eye=np.eye(d,dtype=complex)
        return np.column_stack([apply_matrix(eye[:,j],self.n,U,i.qubits) for j in range(d)])
    def bindings(self,values,wrt=None):
        from dataclasses import replace
        from .quantum.gradients import _values_map
        from .quantum.simulator import instruction_matrix
        v=_values_map(self.circuit,values)
        if set(v)!=set(self.circuit.parameters) or not np.isfinite(list(v.values())).all() or wrt is not None and wrt not in v:raise ValidationError("invalid circuit expression bindings")
        bindings={};tangents={}
        for name,i in self.slots:
            angle=i.params[0];a=float(angle.evaluate(v));b=replace(i,params=(a,))
            bindings[name]=self._embed(b)
            if wrt is not None:
                da=float(angle.diff(wrt).evaluate(v))
                shift,scale=(np.pi,.25) if i.name in {"Rx","Ry","Rz","RXX","RYY","RZZ","RZX"} else (np.pi/2,.5)
                du=scale*da*(instruction_matrix(replace(b,params=(a+shift,)))-instruction_matrix(replace(b,params=(a-shift,))))
                tangents[name]=self._embed(b,du)
        return bindings,tangents
    def run(self,session,values,*,observable=None,wrt=None):
        if not isinstance(session,NumericSession):raise ValidationError("numeric session required")
        b,t=self.bindings(values,wrt)
        if wrt is None:
            r=session.evaluate(self.expression,b);state=r["value"][:,0];out={"state":state,"report":r}
        else:
            r=session.jvp(self.expression,b,t);state=r["value"][:,0];ds=r["derivative"][:,0];out={"state":state,"state_derivative":ds,"report":r}
        if observable is not None:
            o=np.asarray(observable,complex)
            if o.shape!=(len(state),len(state)) or not np.isfinite(o).all() or not np.allclose(o,o.conj().T):raise ValidationError("matching Hermitian observable required")
            out["expectation"]=float(np.vdot(state,o@state).real)
            if wrt is not None:out["gradient"]=float(2*np.vdot(ds,o@state).real)
        return out

class TenantMatrixCache:
    """Trusted local owner provisions/revokes one independent cache per tenant.
    Opaque random bearer tokens authenticate subsequent operations. No global
    result table, no external identity provider, not an untrusted-code sandbox.
    """
    def __init__(self,*,max_tenants=16,**session_limits):
        if type(max_tenants)!=int or not 1<=max_tenants<=128:raise ValidationError("tenant cap")
        self._max=max_tenants;self._limits=dict(session_limits);self._tenants={};self._lock=RLock()
        # Validate cache options before provisioning.
        NumericSession(**self._limits).close()
    def provision(self,tenant):
        if not isinstance(tenant,str) or not 1<=len(tenant)<=128:raise ValidationError("tenant identifier")
        with self._lock:
            if tenant in self._tenants:raise ValidationError("duplicate tenant")
            if len(self._tenants)>=self._max:raise ResourceLimitExceeded("tenant cap")
            key=secrets.token_urlsafe(32);self._tenants[tenant]=(sha256(key.encode()).digest(),NumericSession(**self._limits))
            return key
    def _authorized(self,tenant,token):
        if not isinstance(tenant,str) or not isinstance(token,str) or not 1<=len(token)<=128:raise ValidationError("cache authorization denied")
        rec=self._tenants.get(tenant)
        if rec is None or not hmac.compare_digest(rec[0],sha256(token.encode()).digest()):raise ValidationError("cache authorization denied")
        return rec[1]
    def evaluate(self,tenant,token,expr,bindings=None,**options):
        with self._lock:return self._authorized(tenant,token).evaluate(expr,bindings,**options)
    def resolve(self,tenant,token,handle):
        with self._lock:return self._authorized(tenant,token).resolve(handle)
    def stats(self,tenant,token):
        with self._lock:return self._authorized(tenant,token).stats()
    def revoke(self,tenant,token):
        with self._lock:
            self._authorized(tenant,token).close();del self._tenants[tenant]
