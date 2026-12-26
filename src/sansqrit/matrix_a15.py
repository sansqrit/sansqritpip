"""Bounded coordinate contraction over sparse structural expression DAGs."""
from __future__ import annotations
from collections import defaultdict,OrderedDict
from itertools import islice
import numpy as np
from .matrix_a9 import Expr
from .errors import ValidationError,ResourceLimitExceeded

class CoordinateQuery:
    """Exact complex128 scalar queries with sparse row/column intersections.
    Cache belongs to this query instance; numeric leaf digests isolate bindings.
    Logical entry/work bounds, not a process-memory guarantee.
    """
    def __init__(self,*,max_work=1_000_000,max_support=10000,max_cache_entries=100000):
        if any(type(x)!=int or x<1 for x in (max_work,max_support,max_cache_entries)):raise ValidationError("positive query limits required")
        self.max_work=max_work;self.max_support=max_support;self.max_cache_entries=max_cache_entries
        self.cache=OrderedDict();self.entries=0;self.work=0;self.hits=0;self.misses=0;self.evictions=0
    def _charge(self,n=1):
        if self.work+n>self.max_work:raise ResourceLimitExceeded("coordinate query work budget")
        self.work+=n
    def _cached(self,key,make):
        if key in self.cache:
            self.hits+=1;v,size=self.cache.pop(key);self.cache[key]=(v,size);return v
        self.misses+=1;self._charge();v=make()
        size=len(v)+1 if isinstance(v,dict) else 1
        if size<=self.max_cache_entries:
            while self.cache and self.entries+size>self.max_cache_entries:
                _,(_,s)=self.cache.popitem(last=False);self.entries-=s;self.evictions+=1
            self.cache[key]=(v,size);self.entries+=size
        return v
    def _line(self,e,index,row,depth=0):
        if depth>128:raise ResourceLimitExceeded("expression nesting limit")
        def compute():
            a=e.args;op=e.op;m,n=e.shape
            def child(x,i,r):return self._line(x,i,r,depth+1)
            def combine(target,j,v):
                self._charge()
                if v:target[j]+=v
                if len(target)>self.max_support:raise ResourceLimitExceeded("line support limit")
            if op=="identity":return {index:1+0j}
            if op=="diagonal":
                v=complex(np.frombuffer(e.payload,"<c16")[index]);return {index:v} if v else {}
            if op=="permutation":
                p=np.frombuffer(e.payload,"<i8")
                if row:
                    self._charge(len(p));k=int(np.flatnonzero(p==index)[0])
                else:k=int(p[index])
                return {k:1+0j}
            if op=="dense":
                self._charge(n if row else m)
                mat=np.frombuffer(e.payload,"<c16").reshape(e.shape);v=mat[index,:] if row else mat[:,index]
                ix=np.flatnonzero(v)
                if len(ix)>self.max_support:raise ResourceLimitExceeded("dense leaf line support")
                return {int(j):complex(v[j]) for j in ix}
            if op=="adjoint":return {j:v.conjugate() for j,v in child(a[0],index,not row).items()}
            if op=="block_diag":
                ro=co=0
                for x in a:
                    self._charge()
                    off=ro if row else co;size=x.shape[0 if row else 1]
                    if off<=index<off+size:
                        return {j+(co if row else ro):v for j,v in child(x,index-off,row).items()}
                    ro+=x.shape[0];co+=x.shape[1]
                return {}
            if op=="kron":
                x,y=a;div=y.shape[0 if row else 1];stride=y.shape[1 if row else 0]
                l=child(x,index//div,row);r=child(y,index%div,row)
                if len(l)*len(r)>self.max_support:raise ResourceLimitExceeded("Kronecker line support")
                self._charge(len(l)*len(r));return {i*stride+j:v*w for i,v in l.items() for j,w in r.items() if v*w}
            ans=defaultdict(complex)
            if op=="add":
                for x in a:
                    for j,v in child(x,index,row).items():combine(ans,j,v)
            elif op=="matmul":
                x,y=a if row else a[::-1]
                for k,v in child(x,index,row).items():
                    for j,w in child(y,k,row).items():combine(ans,j,v*w)
            else:raise ValidationError("unbound or unsupported expression")
            return {j:v for j,v in ans.items() if v}
        return self._cached((e.digest,"row" if row else "col",index),compute)
    def _value(self,e,i,j,depth=0):
        if depth>128:raise ResourceLimitExceeded("expression nesting limit")
        def calc():
            op=e.op;a=e.args
            def val(x,r,c):return self._value(x,r,c,depth+1)
            if op=="kron":
                x,y=a;return val(x,i//y.shape[0],j//y.shape[1])*val(y,i%y.shape[0],j%y.shape[1])
            if op=="add":return val(a[0],i,j)+val(a[1],i,j)
            if op=="adjoint":return val(a[0],j,i).conjugate()
            if op=="identity":return complex(i==j)
            if op=="dense":return complex(np.frombuffer(e.payload,"<c16").reshape(e.shape)[i,j])
            if op=="diagonal":return complex(np.frombuffer(e.payload,"<c16")[i]) if i==j else 0j
            if op=="permutation":return complex(np.frombuffer(e.payload,"<i8")[j]==i)
            if op=="block_diag":
                ro=co=0
                for x in a:
                    self._charge()
                    if ro<=i<ro+x.shape[0] and co<=j<co+x.shape[1]:return val(x,i-ro,j-co)
                    ro+=x.shape[0];co+=x.shape[1]
                return 0j
            if op=="matmul":
                x,y=a
                # One row and one column, never scan enormous logical inner dimension.
                r=self._line(x,i,True,depth+1);c=self._line(y,j,False,depth+1)
                if len(r)>len(c):r,c=c,r
                self._charge(len(r));return sum((v*c[k] for k,v in r.items() if k in c),0j)
            raise ValidationError("unbound or unsupported expression")
        return self._cached((e.digest,"coordinate",i,j),calc)
    def query(self,e,positions,*,max_positions=10000):
        if not isinstance(e,Expr):raise ValidationError("expected Expr")
        pos=list(islice(iter(positions),max_positions+1))
        if len(pos)>max_positions:raise ResourceLimitExceeded("position limit")
        # The same instance can be reused, but each call has an independent work limit.
        self.work=0;before=self.hits;out={}
        for i,j in pos:
            if type(i)!=int or type(j)!=int or not 0<=i<e.shape[0] or not 0<=j<e.shape[1]:raise ValidationError("invalid query coordinate")
            v=self._value(e,i,j)
            if not np.isfinite(v):raise ValidationError("nonfinite coordinate result")
            out[i,j]=v
        return {"values":out,"work":self.work,"hits":self.hits-before,"cache_entries":self.entries,"scope":"exact floating point sparse coordinate contraction"}

def selected_coordinates(e,positions,**limits):
    return CoordinateQuery(**limits).query(e,positions)
