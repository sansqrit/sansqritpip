"""Bounded weighted matrix decision diagrams (QMDD-style quadtree).

Identical normalized submatrices share nodes. Each edge carries complex128-
equivalent Python complex weight; the largest-magnitude child is the pivot.
No tolerance-driven deletion or approximate merging is used. Ordinary
floating-point roundoff, including underflow, still applies. Memory/work
limits are cardinality bounds, not hard process RSS guarantees.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
import numpy as np
from .errors import ValidationError, ResourceLimitExceeded

Edge = tuple[int, complex]
ZERO: Edge = (0, 0j)
ONE: Edge = (0, 1+0j)

@dataclass(frozen=True)
class DDMatrix:
    manager: "DDManager"
    width: int
    edge: Edge

    @property
    def shape(self): return (1<<self.width,)*2
    @property
    def node_count(self): return self.manager.reachable(self)
    def entry(self,row,col): return self.manager.entry(self,row,col)
    def to_dense(self,*,max_entries=1<<18): return self.manager.to_dense(self,max_entries=max_entries)
    def __matmul__(self,other): return self.manager.multiply(self,other)
    def __add__(self,other): return self.manager.add(self,other)
    def scale(self,x): return DDMatrix(self.manager,self.width,self.manager._scale(self.edge,complex(x)))

class DDManager:
    def __init__(self,*,max_nodes=250000,max_work=2000000):
        if type(max_nodes)!=int or type(max_work)!=int or not 1<=max_nodes<=1000000 or not 1<=max_work<=10000000:
            raise ValidationError("invalid DD budget")
        self.max_nodes=max_nodes;self.max_work=max_work
        # node 0 is terminal; zero edge to terminal represents any-size zero
        self.nodes=[None];self.unique={};self.stats={"node_hits":0,"node_misses":0,"multiply_hits":0,"add_hits":0}
        self._work=0;self._mul={};self._sum={}

    def _width(self,n):
        if type(n)!=int or not 0<=n<=500:raise ValidationError("DD width must be 0..500")

    def _tick(self):
        self._work+=1
        if self._work>self.max_work:raise ResourceLimitExceeded("DD operation work budget")

    def _begin(self):
        self._work=0;self._mul.clear();self._sum.clear()

    @staticmethod
    def _edge(i,w):
        w=complex(w)
        if not (isfinite(w.real) and isfinite(w.imag)):raise ValidationError("nonfinite DD coefficient")
        return (i,w) if w else ZERO

    def _scale(self,e,w):return self._edge(e[0],e[1]*w)

    def _make(self,level,children):
        self._tick()
        p=max(range(4),key=lambda j:abs(children[j][1]))
        weight=children[p][1]
        if not weight:return ZERO
        # explicit 1 at pivot avoids numerical drift for the same pivot
        edges=tuple(self._edge(i,1 if j==p else w/weight) for j,(i,w) in enumerate(children))
        key=(level,edges)
        node=self.unique.get(key)
        if node is not None:self.stats["node_hits"]+=1
        else:
            if len(self.nodes)-1>=self.max_nodes:raise ResourceLimitExceeded("DD node budget")
            node=len(self.nodes);self.nodes.append(key);self.unique[key]=node;self.stats["node_misses"]+=1
        return self._edge(node,weight)

    def _split(self,e,level):
        if e==ZERO:return (ZERO,)*4
        i,w=e
        if level<1 or i==0 or self.nodes[i][0]!=level:raise ValidationError("DD edge level mismatch")
        return tuple(self._scale(x,w) for x in self.nodes[i][1])

    def _unit_children(self,i,level):
        if i==0 or self.nodes[i][0]!=level:raise ValidationError("DD node level mismatch")
        return self.nodes[i][1]

    def _check(self,a,b=None):
        if not isinstance(a,DDMatrix) or a.manager is not self:raise ValidationError("matrix belongs to another DD manager")
        if b is not None and (not isinstance(b,DDMatrix) or b.manager is not self or a.width!=b.width):raise ValidationError("DD shape/manager mismatch")

    def identity(self,n):
        self._width(n);self._begin();e=ONE
        for level in range(1,n+1):e=self._make(level,(e,ZERO,ZERO,e))
        return DDMatrix(self,n,e)

    def zero_state(self,n):
        """|0...0> as column zero of a square matrix (other columns zero)."""
        self._width(n);self._begin();e=ONE
        for level in range(1,n+1):e=self._make(level,(e,ZERO,ZERO,ZERO))
        return DDMatrix(self,n,e)

    def from_dense(self,matrix,*,max_entries=1<<18):
        a=np.asarray(matrix,complex)
        if a.ndim!=2 or a.shape[0]!=a.shape[1] or not a.size or len(a)&(len(a)-1) or a.size>max_entries:raise ValidationError("bounded power-of-two square matrix required")
        if not np.isfinite(a).all():raise ValidationError("nonfinite matrix")
        n=len(a).bit_length()-1;self._width(n);self._begin()
        def build(x,level):
            if not level:return self._edge(0,x[0,0])
            d=len(x)//2
            return self._make(level,(build(x[:d,:d],level-1),build(x[:d,d:],level-1),build(x[d:,:d],level-1),build(x[d:,d:],level-1)))
        return DDMatrix(self,n,build(a,n))

    def from_sparse(self,matrix):
        if matrix.shape[0]!=matrix.shape[1] or matrix.shape[0]&(matrix.shape[0]-1):raise ValidationError("power-of-two square matrix required")
        n=matrix.shape[0].bit_length()-1;self._width(n);self._begin()
        if matrix.nnz*max(1,n)>self.max_work:raise ResourceLimitExceeded("sparse conversion budget")
        def build(entries,level):
            self._tick()
            if not entries:return ZERO
            if not level:return self._edge(0,entries[0][2])
            parts=[[],[],[],[]];s=level-1
            for i,j,v in entries:parts[2*((i>>s)&1)+((j>>s)&1)].append((i,j,v))
            result=[]
            for p in parts:result.append(build(p,s))
            return self._make(level,result)
        return DDMatrix(self,n,build(matrix.entries,n))

    def embed(self,n,matrix,wires):
        """Embed local matrix; first listed wire is most significant local bit."""
        self._width(n);self._begin();wires=tuple(wires);k=len(wires)
        if not 1<=k<=5 or len(set(wires))!=k or any(type(q)!=int or not 0<=q<n for q in wires):raise ValidationError("invalid local gate wires")
        a=np.asarray(matrix,complex)
        if a.shape!=(1<<k,1<<k) or not np.isfinite(a).all():raise ValidationError("invalid local matrix")
        local={q:1<<(k-1-i) for i,q in enumerate(wires)};memo={}
        def rec(level,r,c):
            if level==0:return self._edge(0,a[r,c])
            key=(level,r,c)
            if key in memo:return memo[key]
            bit=local.get(level-1,0)
            if not bit:
                e=rec(level-1,r,c);out=self._make(level,(e,ZERO,ZERO,e))
            else:
                parts=[]
                for x,y in ((0,0),(0,1),(1,0),(1,1)):parts.append(rec(level-1,r+x*bit,c+y*bit))
                out=self._make(level,parts)
            memo[key]=out;return out
        return DDMatrix(self,n,rec(n,0,0))

    def _add(self,a,b,level):
        self._tick()
        if not a[1]:return b
        if not b[1]:return a
        if a[0]==b[0]:return self._edge(a[0],a[1]+b[1])
        if not level:return self._edge(0,a[1]+b[1])
        key=(level,a,b)
        if key in self._sum:self.stats["add_hits"]+=1;return self._sum[key]
        aa,bb=self._split(a,level),self._split(b,level);parts=[]
        for x,y in zip(aa,bb):parts.append(self._add(x,y,level-1))
        result=self._make(level,parts);self._sum[key]=result;return result

    def _multiply(self,a,b,level):
        self._tick()
        if not a[1] or not b[1]:return ZERO
        w=a[1]*b[1]
        if not level:return self._edge(0,w)
        key=(level,a[0],b[0])
        if key in self._mul:
            self.stats["multiply_hits"]+=1
            return self._scale(self._mul[key],w)
        aa=self._unit_children(a[0],level);bb=self._unit_children(b[0],level)
        parts=[]
        for i,j in ((0,0),(0,1),(1,0),(1,1)):
            x=self._multiply(aa[2*i],bb[j],level-1)
            y=self._multiply(aa[2*i+1],bb[2+j],level-1)
            parts.append(self._add(x,y,level-1))
        result=self._make(level,parts);self._mul[key]=result
        return self._scale(result,w)

    def multiply(self,a,b):
        self._check(a,b);self._begin()
        try:return DDMatrix(self,a.width,self._multiply(a.edge,b.edge,a.width))
        finally:self._mul.clear();self._sum.clear()

    def add(self,a,b):
        self._check(a,b);self._begin()
        try:return DDMatrix(self,a.width,self._add(a.edge,b.edge,a.width))
        finally:self._sum.clear()

    def entry(self,a,row,col):
        self._check(a)
        if type(row)!=int or type(col)!=int or not 0<=row<1<<a.width or not 0<=col<1<<a.width:raise ValidationError("DD index out of range")
        e=a.edge
        for q in reversed(range(a.width)):
            if not e[1]:return 0j
            e=self._scale(self.nodes[e[0]][1][2*((row>>q)&1)+((col>>q)&1)],e[1])
        return e[1]

    def reachable(self,a):
        self._check(a);seen=set();todo=[a.edge[0]]
        while todo:
            i=todo.pop()
            if not i or i in seen:continue
            seen.add(i);todo.extend(x[0] for x in self.nodes[i][1])
        return len(seen)

    def to_dense(self,a,*,max_entries=1<<18):
        self._check(a);d=1<<a.width
        if d*d>max_entries:raise ResourceLimitExceeded("DD expansion budget")
        return np.array([[self.entry(a,i,j) for j in range(d)] for i in range(d)],complex)

    def compact(self,a):
        """Copy only reachable nodes into a fresh manager; old handles unaffected."""
        self._check(a);new=type(self)(max_nodes=self.max_nodes,max_work=self.max_work)
        reachable=set();todo=[a.edge[0]]
        while todo:
            i=todo.pop()
            if not i or i in reachable:continue
            reachable.add(i);todo.extend(x[0] for x in self.nodes[i][1])
        mapping={0:0}
        for i in sorted(reachable):
            level,edges=self.nodes[i];key=(level,tuple((mapping[j],w) for j,w in edges))
            j=len(new.nodes);new.nodes.append(key);new.unique[key]=j;mapping[i]=j
        return DDMatrix(new,a.width,(mapping[a.edge[0]],a.edge[1]))

    def sample_column(self,a,shots,*,seed=None):
        """Sample the normalized first column; never expand the state."""
        self._check(a)
        if type(shots)!=int or not 1<=shots<=100000 or shots*max(a.width,1)>10000000:raise ResourceLimitExceeded("DD sampling budget")
        # Nodes created in topological order. Compute column-zero mass for normalized nodes.
        mass=[1.]
        for node in self.nodes[1:]:
            _,es=node
            mass.append(sum(abs(es[j][1])**2*mass[es[j][0]] for j in (0,2)))
        total=abs(a.edge[1])**2*mass[a.edge[0]]
        if not np.isfinite(total) or not np.isclose(total,1,atol=1e-8):raise ValidationError("DD state column not normalized")
        rng=np.random.default_rng(seed);counts={}
        for _ in range(shots):
            i=a.edge[0];bits=[]
            for _q in range(a.width):
                es=self.nodes[i][1];m0=abs(es[0][1])**2*mass[es[0][0]];m1=abs(es[2][1])**2*mass[es[2][0]]
                if not m0+m1:raise ValidationError("zero-probability path")
                b=int(rng.random()<m1/(m0+m1));bits.append(str(b));i=es[2*b][0]
            key="".join(bits);counts[key]=counts.get(key,0)+1
        return counts

def circuit_state(circuit,*,max_nodes=250000,max_work=2000000,compact_threshold=0.5,engine=None):
    from .quantum.simulator import instruction_matrix
    from .matrix_engine import DEFAULT_MATRIX_ENGINE
    if len(circuit)>100000:raise ResourceLimitExceeded("DD circuit operation budget")
    if not circuit.is_bound() or circuit.has_mid_circuit_measurement() or any(i.condition or i.name=="reset" for i in circuit):
        raise ValidationError("DD backend requires bound static circuit")
    if not 0<compact_threshold<1:raise ValidationError("invalid compaction threshold")
    engine=engine or DEFAULT_MATRIX_ENGINE
    from .planner_a31 import enter
    enter("diagram",circuit.n_qubits)
    mgr=DDManager(max_nodes=max_nodes,max_work=max_work);state=mgr.zero_state(circuit.n_qubits)
    for ins in circuit:
        if not ins.is_gate:continue
        if len(ins.qubits)>5 or (1<<(2*len(ins.qubits)))>engine.max_block_entries:raise ResourceLimitExceeded("DD local block too large")
        gate=mgr.embed(circuit.n_qubits,engine.block(instruction_matrix(ins)),ins.qubits)
        state=mgr.multiply(gate,state)
        if len(mgr.nodes)>max_nodes*compact_threshold:
            state=mgr.compact(state);mgr=state.manager
    return state.scale(np.exp(1j*circuit.global_phase))

def encode_dd(matrix,*,max_bytes=64<<20):
    """Portable exact-byte DD6 record: topologically ordered nodes, SHA-256, zlib."""
    import struct,zlib,hashlib
    matrix=matrix.manager.compact(matrix);m=matrix.manager;n=len(m.nodes)-1
    record=struct.Struct(">H"+"Idd"*4);head=struct.Struct(">4sHII dd")
    raw_size=record.size*n
    if raw_size+head.size+32>max_bytes:raise ResourceLimitExceeded("DD serialization budget")
    body=bytearray()
    for level,es in m.nodes[1:]:
        vals=[level]
        for i,w in es:vals.extend([i,w.real,w.imag])
        body+=record.pack(*vals)
    i,w=matrix.edge;raw=head.pack(b"SDD6",matrix.width,n,i,w.real,w.imag)+zlib.compress(body)
    if len(raw)+32>max_bytes:raise ResourceLimitExceeded("encoded DD budget")
    return hashlib.sha256(raw).digest()+raw

def decode_dd(data,*,max_bytes=64<<20,max_nodes=250000):
    import struct,zlib,hashlib
    record=struct.Struct(">H"+"Idd"*4);head=struct.Struct(">4sHII dd")
    if not isinstance(data,bytes) or len(data)>max_bytes or len(data)<32+head.size:raise ValidationError("invalid DD payload length")
    digest,raw=data[:32],data[32:]
    if hashlib.sha256(raw).digest()!=digest:raise ValidationError("DD checksum mismatch")
    magic,width,n,root,re,im=head.unpack(raw[:head.size])
    if magic!=b"SDD6" or not 0<=width<=500 or root>n or not isfinite(re) or not isfinite(im):raise ValidationError("invalid DD header")
    needed=n*record.size
    if n>max_nodes or needed>max_bytes:raise ResourceLimitExceeded("DD decoding budget")
    try:
        dec=zlib.decompressobj();body=dec.decompress(raw[head.size:],needed+1)
    except zlib.error as e:raise ValidationError("invalid DD compressed payload") from e
    if len(body)!=needed or not dec.eof or dec.unconsumed_tail or dec.unused_data:raise ValidationError("invalid DD body size")
    mgr=DDManager(max_nodes=max_nodes)
    for j,vals in enumerate(record.iter_unpack(body),1):
        level=vals[0]
        if not 1<=level<=width:raise ValidationError("invalid DD node level")
        es=[]
        for k in range(4):
            i,r,s=vals[1+3*k:4+3*k];w=complex(r,s)
            if not isfinite(r) or not isfinite(s) or i>=j or (not w and i!=0) or (w and ((level==1 and i!=0) or (level>1 and (i==0 or mgr.nodes[i][0]!=level-1)))):raise ValidationError("invalid DD child")
            es.append((i,w))
        if not any(w==1 for _,w in es) or any(abs(w)>1+1e-12 for _,w in es):raise ValidationError("non-normalized DD node")
        pair=(level,tuple(es))
        if pair in mgr.unique:raise ValidationError("duplicate DD node")
        mgr.nodes.append(pair);mgr.unique[pair]=j
    edge=mgr._edge(root,complex(re,im))
    if (not edge[1] and root) or (edge[1] and ((width==0 and root!=0) or (width>0 and (root==0 or mgr.nodes[root][0]!=width)))):raise ValidationError("invalid DD root")
    result=DDMatrix(mgr,width,edge)
    if result.node_count!=n:raise ValidationError("unreachable DD nodes")
    return result
