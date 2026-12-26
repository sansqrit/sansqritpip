"""Immutable matrix expressions, structural simplification and bounded materialization."""
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from fractions import Fraction
from math import prod
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded

@dataclass(frozen=True)
class Expr:
    op:str
    shape:tuple
    args:tuple=()
    payload:bytes=b""
    @cached_property
    def digest(self):
        h=sha256(repr((self.op,self.shape)).encode()+self.payload)
        for a in self.args:h.update(bytes.fromhex(a.digest))
        return h.hexdigest()

def matrix(a):
    a=np.asarray(a,dtype='<c16')
    if a.ndim!=2 or min(a.shape)<1 or not np.isfinite(a).all():raise ValidationError("finite matrix required")
    return Expr('dense',a.shape,payload=np.ascontiguousarray(a).tobytes())
def identity(n):
    if type(n)!=int or n<1:raise ValidationError("invalid identity size")
    return Expr('identity',(n,n))
def diagonal(v):
    a=np.asarray(v,dtype='<c16')
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all():raise ValidationError("invalid diagonal")
    return Expr('diagonal',(len(a),len(a)),payload=a.tobytes())
def permutation(order):
    p=np.asarray(order)
    if p.ndim!=1 or not len(p) or not np.issubdtype(p.dtype,np.integer) or sorted(p.tolist())!=list(range(len(p))):raise ValidationError("invalid permutation")
    return Expr('permutation',(len(p),len(p)),payload=p.astype('<i8').tobytes())
def multiply(a,b):
    if a.shape[1]!=b.shape[0]:raise ValidationError("incompatible product")
    if a.op=='identity':return b
    if b.op=='identity':return a
    if a.op==b.op=='diagonal':return diagonal(np.frombuffer(a.payload,'<c16')*np.frombuffer(b.payload,'<c16'))
    if a.op==b.op=='permutation':return permutation(np.frombuffer(a.payload,'<i8')[np.frombuffer(b.payload,'<i8')])
    return Expr('matmul',(a.shape[0],b.shape[1]),(a,b))
def kron(a,b):
    return Expr('kron',(a.shape[0]*b.shape[0],a.shape[1]*b.shape[1]),(a,b))
def kronecker_sum(a,b):
    if a.shape[0]!=a.shape[1] or b.shape[0]!=b.shape[1]:raise ValidationError("square factors required")
    return add(kron(a,identity(b.shape[0])),kron(identity(a.shape[0]),b))
def add(a,b):
    if a.shape!=b.shape:raise ValidationError("shape mismatch")
    return Expr('add',a.shape,(a,b))
def block_diag(*args):
    if not args:raise ValidationError("empty blocks")
    return Expr('block_diag',(sum(a.shape[0] for a in args),sum(a.shape[1] for a in args)),tuple(args))
def adjoint(a):
    if a.op=='adjoint':return a.args[0]
    if a.op=='identity':return a
    return Expr('adjoint',a.shape[::-1],(a,))
def materialize(a,max_elements=1<<20):
    cache={};used=0
    def visit(x):
        nonlocal used
        key=x.digest
        if key in cache:return cache[key]
        if prod(x.shape)>max_elements or used+prod(x.shape)>4*max_elements:raise ResourceLimitExceeded("expression materialization budget")
        if x.op=='dense':y=np.frombuffer(x.payload,'<c16').reshape(x.shape)
        elif x.op=='identity':y=np.eye(x.shape[0],dtype=complex)
        elif x.op=='diagonal':y=np.diag(np.frombuffer(x.payload,'<c16'))
        elif x.op=='permutation':y=np.eye(x.shape[0],dtype=complex)[:,np.frombuffer(x.payload,'<i8')]
        else:
            v=[visit(z) for z in x.args]
            if x.op=='matmul':y=v[0]@v[1]
            elif x.op=='kron':y=np.kron(*v)
            elif x.op=='add':y=v[0]+v[1]
            elif x.op=='adjoint':y=v[0].conj().T
            elif x.op=='block_diag':
                from scipy.linalg import block_diag as bd
                y=bd(*v)
            else:raise ValidationError("unknown expression")
        used+=y.size
        if used>4*max_elements:raise ResourceLimitExceeded("expression cache budget")
        cache[key]=y;return y
    return visit(a).copy()
def expression_stats(a):
    nodes={}
    def visit(x):
        key=x.digest
        if key in nodes:return
        nodes[key]=x
        for child in x.args:visit(child)
    visit(a)
    return {'unique_nodes':len(nodes),'payload_bytes':sum(len(x.payload) for x in nodes.values()),'logical_elements':prod(a.shape),'digest':a.digest}
def width_descriptor(qubits):
    if type(qubits)!=int or not 1<=qubits<=500:raise ValidationError("width outside 1..500")
    n=1<<qubits;return {'qubits':qubits,'dimension':n,'dense_matrix_entries':n*n,'dense_complex128_bytes':16*n*n}
def dyadic(numerator,exponent):
    if type(numerator)!=int or type(exponent)!=int or not 0<=exponent<=4096:raise ValidationError("invalid dyadic")
    return Fraction(numerator,1<<exponent)
def morton_index(row,column,bits):
    if type(bits)!=int or not 1<=bits<=500 or not all(type(v)==int and 0<=v<1<<bits for v in (row,column)):raise ValidationError("invalid Morton index")
    return sum(((row>>i&1)<<(2*i+1))|((column>>i&1)<<(2*i)) for i in range(bits))
def morton_decode(index,bits):
    if type(bits)!=int or not 1<=bits<=500 or type(index)!=int or not 0<=index<1<<(2*bits):raise ValidationError("invalid Morton code")
    return tuple(sum((index>>(2*i+offset)&1)<<i for i in range(bits)) for offset in (1,0))
def mixed_precision_product(a,b):
    a=np.asarray(a,complex);b=np.asarray(b,complex)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[0] or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValidationError("invalid matrices")
    ref=a@b;low=(a.astype(np.complex64)@b.astype(np.complex64)).astype(complex)
    return {'value':low,'absolute_error':float(np.linalg.norm(ref-low)),'relative_error':float(np.linalg.norm(ref-low)/max(np.linalg.norm(ref),np.finfo(float).tiny))}

def width_catalog():
    return [width_descriptor(n) for n in range(1,501)]

def controlled(a):
    if a.shape[0]!=a.shape[1]:raise ValidationError("controlled operator must be square")
    return block_diag(identity(a.shape[0]),a)

def apply_expression(a,v,max_elements=1<<20):
    """Matrix-free diagonal, permutation and identity; dense fallback otherwise."""
    v=np.asarray(v,complex)
    if v.ndim!=1 or len(v)!=a.shape[1] or not np.isfinite(v).all():raise ValidationError("invalid vector")
    if a.shape[0]>max_elements:raise ResourceLimitExceeded("output vector budget")
    if a.op=='identity':return v.copy()
    if a.op=='diagonal':return np.frombuffer(a.payload,'<c16')*v
    if a.op=='permutation':
        x=np.empty_like(v);x[np.frombuffer(a.payload,'<i8')]=v;return x
    if a.op=='matmul':return apply_expression(a.args[0],apply_expression(a.args[1],v,max_elements),max_elements)
    return materialize(a,max_elements)@v
