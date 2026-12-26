"""Work-aware bounded expression lookup and conservative symbolic rewrite."""
from __future__ import annotations
from collections import Counter
import math,time
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .matrix_a9 import Expr,identity,permutation,adjoint,multiply,kron,add,block_diag
from .matrix_a15 import CoordinateQuery

def simplify(expr,*,max_nodes=10000):
    """Shape-preserving algebraic identity rules only. No cancellation of
    unproved unitary or numerically approximate operands; no reassociation.
    """
    if not isinstance(expr,Expr):raise ValidationError("expression required")
    seen={};rules=Counter()
    def visit(e,depth=0):
        if depth>128 or len(seen)>=max_nodes:raise ResourceLimitExceeded("rewrite budget")
        if id(e) in seen:return seen[id(e)]
        a=tuple(visit(x,depth+1) for x in e.args)
        out=Expr(e.op,e.shape,a,e.payload)
        if e.op=="adjoint":
            x=a[0]
            if x.op=="adjoint":out=x.args[0];rules["double_adjoint"]+=1
            elif x.op=="identity":out=x;rules["identity_adjoint"]+=1
            elif x.op=="permutation":
                p=np.frombuffer(x.payload,"<i8")
                out=permutation(np.argsort(p));rules["inverse_permutation"]+=1
        elif e.op=="matmul":
            x,y=a
            if x.op=="identity":out=y;rules["identity_left"]+=1
            elif y.op=="identity":out=x;rules["identity_right"]+=1
            elif x.op==y.op=="permutation":
                p=np.frombuffer(x.payload,"<i8")[np.frombuffer(y.payload,"<i8")]
                if np.array_equal(p,np.arange(len(p))):out=identity(len(p));rules["permutation_inverse"]+=1
                else:out=permutation(p);rules["permutation_compose"]+=1
        elif e.op=="kron" and all(x.op=="identity" for x in a):
            out=identity(e.shape[0]);rules["tensor_identity"]+=1
        elif e.op=="block_diag" and all(x.op=="identity" for x in a):
            out=identity(e.shape[0]);rules["block_identity"]+=1
        if out.shape!=e.shape:raise ValidationError("rewrite shape mismatch")
        seen[id(e)]=out;return out
    out=visit(expr)
    return {"expression":out,"rules":dict(rules),"visited":len(seen),"scope":"exact symbolic algebra on finite inputs; floating bitwise signed-zero preservation not promised"}

class WorkPriorityQuery(CoordinateQuery):
    """Observe charged subtree computation work and retain the largest *useful*
    result (work per retained entry; ties prefer larger work), not the largest
    logical dimension. Cache keys include bound expression/content digest.
    """
    def __init__(self,*,enabled=True,**kw):
        super().__init__(**kw);self.enabled=bool(enabled);self.priorities={};self.saved_work=0;self.admitted=0;self.rejected=0
    def _cached(self,key,make):
        if key in self.cache:
            self.hits+=1;self.saved_work+=self.priorities[key][1];return self.cache[key][0]
        self.misses+=1;start=self.work;self._charge();v=make();cost=self.work-start
        size=len(v)+1 if isinstance(v,dict) else 1
        if not self.enabled or size>self.max_cache_entries:self.rejected+=1;return v
        score=(cost/size,cost)
        remaining=self.max_cache_entries-self.entries
        if size>remaining:
            victims=[];need=size-remaining
            for old in sorted(self.cache,key=lambda k:self.priorities[k]):
                if self.priorities[old]>=score:break
                victims.append(old);need-=self.cache[old][1]
                if need<=0:break
            if need>0:self.rejected+=1;return v
            for old in victims:
                _,s=self.cache.pop(old);del self.priorities[old];self.entries-=s;self.evictions+=1
        self.cache[key]=(v,size);self.priorities[key]=score;self.entries+=size;self.admitted+=1
        return v

def lookup_study(expr,positions,*,repeats=4,max_cache_entries=4096):
    """Same coordinates and exact output, uncached/LRU/work priority. Reports
    measured query times, logical charged work, cache hits, and priority decisions.
    """
    if type(repeats)!=int or not 2<=repeats<=32:raise ValidationError("repeat limit")
    from itertools import islice
    pos=list(islice(iter(positions),10001))
    if len(pos)>10000:raise ResourceLimitExceeded("coordinate count")
    rows=[];ref=None
    for name,q in [("disabled",WorkPriorityQuery(enabled=False,max_cache_entries=max_cache_entries)),("lru",CoordinateQuery(max_cache_entries=max_cache_entries)),("work_priority",WorkPriorityQuery(max_cache_entries=max_cache_entries))]:
        start=time.perf_counter();work=0
        for _ in range(repeats):
            r=q.query(expr,pos);work+=r["work"]
            if ref is None:ref=r["values"]
            elif not all(np.isclose(ref[k],v,atol=1e-12,rtol=1e-12) for k,v in r["values"].items()):raise ValidationError("lookup mismatch")
        rows.append({"policy":name,"seconds":time.perf_counter()-start,"work":work,"hits":q.hits,"misses":q.misses,"evictions":q.evictions,"logical_entries":q.entries,"admitted":getattr(q,"admitted",None),"rejected":getattr(q,"rejected",None)})
    return {"results":rows,"repeats":repeats,"coordinates":len(pos),"scope":"same bounded workload; charged work proxy, no universal speed or RSS claim"}
