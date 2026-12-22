"""Bounded matrix-chain planning and selected-coordinate formula lookup."""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from .matrix_engine import SparseMatrix,DEFAULT_MATRIX_ENGINE
from .errors import ValidationError,ResourceLimitExceeded

def matrix_chain_plan(shapes,*,max_matrices=128):
    """Optimal dense scalar-operation parenthesization. Sparse cost can differ."""
    shapes=tuple(tuple(s) for s in shapes);n=len(shapes)
    if not 1<=n<=max_matrices or n>128:raise ResourceLimitExceeded("matrix chain length")
    if any(len(s)!=2 or any(type(x)!=int or x<1 or x.bit_length()>1024 for x in s) for s in shapes):raise ValidationError("invalid matrix shape")
    if any(a[1]!=b[0] for a,b in zip(shapes,shapes[1:])):raise ValidationError("incompatible chain")
    costs={};split={}
    for i in range(n):costs[i,i]=0
    for length in range(2,n+1):
        for i in range(n-length+1):
            j=i+length-1
            costs[i,j],split[i,j]=min((costs[i,k]+costs[k+1,j]+shapes[i][0]*shapes[k][1]*shapes[j][1],k) for k in range(i,j))
    def tree(i,j):
        if i==j:return i
        k=split[i,j];return (tree(i,k),tree(k+1,j))
    return {"shapes":shapes,"cost":costs[0,n-1],"tree":tree(0,n-1),"cost_model":"dense scalar products; sparse execution may differ"}

def multiply_chain(matrices,*,engine=None,max_bytes=64<<20,method="auto"):
    matrices=tuple(matrices)
    if any(not isinstance(x,SparseMatrix) for x in matrices):raise ValidationError("expected SparseMatrix")
    p=matrix_chain_plan([x.shape for x in matrices]);engine=engine or DEFAULT_MATRIX_ENGINE;trace=[]
    def execute(t):
        if isinstance(t,int):return matrices[t]
        a,b=map(execute,t);r,kind=engine.multiply_adaptive(a,b,method=method,max_bytes=max_bytes)
        trace.append({"left":a.shape,"right":b.shape,"nnz":r.nnz,"method":kind})
        return r
    return execute(p["tree"]),{**p,"execution":trace}

@dataclass(frozen=True)
class SelectedPlan:
    left_shape:tuple
    right_shape:tuple
    left_pattern:tuple
    right_pattern:tuple
    positions:tuple
    terms:tuple
    def evaluate(self,a,b):
        if (a.shape,b.shape,a.pattern,b.pattern)!=(self.left_shape,self.right_shape,self.left_pattern,self.right_pattern):raise ValidationError("selected plan pattern mismatch")
        out={p:0j for p in self.positions}
        for pos,x,y in self.terms:out[pos]+=a.entries[x][2]*b.entries[y][2]
        return out

def selected_plan(a,b,positions,*,max_terms=250000,max_positions=10000):
    """Store formulas only at requested coordinates, even for huge sparse shapes."""
    if a.shape[1]!=b.shape[0]:raise ValidationError("inner shape mismatch")
    if a.nnz+b.nnz>max_terms:raise ResourceLimitExceeded("input support budget")
    from itertools import islice
    positions=tuple(tuple(p) for p in islice(iter(positions),max_positions+1))
    if len(positions)>max_positions:raise ResourceLimitExceeded("query budget")
    if len(set(positions))!=len(positions) or any(len(p)!=2 or any(type(v)!=int for v in p) or not 0<=p[0]<a.shape[0] or not 0<=p[1]<b.shape[1] for p in positions):raise ValidationError("invalid or duplicate coordinate")
    left=defaultdict(dict);right=defaultdict(dict)
    for x,(i,k) in enumerate(a.pattern):left[i][k]=x
    for y,(k,j) in enumerate(b.pattern):right[j][k]=y
    terms=[];work=0
    for p in positions:
        i,j=p;ls,rs=left[i],right[j];work+=min(len(ls),len(rs))
        if work>max_terms:raise ResourceLimitExceeded("selected formula work budget")
        for k in sorted(ls.keys()&rs.keys()):terms.append((p,ls[k],rs[k]))
    return SelectedPlan(a.shape,b.shape,a.pattern,b.pattern,positions,tuple(terms))
