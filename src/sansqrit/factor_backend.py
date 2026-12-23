"""Exact connected-component simulation with dynamically merged entangled blocks."""
from __future__ import annotations
import numpy as np
from .errors import ValidationError, ResourceLimitExceeded
from .quantum.simulator import instruction_matrix
from .matrix_engine import DEFAULT_MATRIX_ENGINE

class FactorState:
    """Independent pure-state factors, each using local little-endian wire order.

    No global vector is built. Gates join only the factors they touch. A local
    SWAP relabels wire identities (not a numerical tensor contraction).
    """
    def __init__(self,n,*,engine=None,max_block_qubits=14,max_bytes=128*1024**2):
        if not isinstance(n,int) or not 1<=n<=500 or not 1<=max_block_qubits<=24 or max_bytes<64*n:
            raise ResourceLimitExceeded("factor-state initialization exceeds budget")
        from .planner_a31 import enter
        enter("factor",n)
        self.n=n;self.engine=engine or DEFAULT_MATRIX_ENGINE
        self.limit=max_block_qubits;self.budget=max_bytes
        self.blocks={q:((q,),np.array([1,0],complex)) for q in range(n)}
        self.owner=list(range(n));self.peak=1
    def apply(self,ins):
        q=ins.qubits
        if ins.name=="SWAP":
            a,b=q;ka,kb=self.owner[a],self.owner[b]
            for key in {ka,kb}:
                wires,v=self.blocks[key]
                self.blocks[key]=(tuple(b if x==a else a if x==b else x for x in wires),v)
            self.owner[a],self.owner[b]=kb,ka
            return
        if not ins.is_gate or ins.condition or not q:raise ValidationError("factor backend needs unitary gates")
        keys=sorted({self.owner[x] for x in q})
        wires=tuple(w for key in keys for w in self.blocks[key][0])
        m=len(wires);size=1<<m
        resident=sum(v.nbytes for _,v in self.blocks.values())
        if m>self.limit or resident+size*64>self.budget or (1<<(2*len(q)))>self.engine.max_block_entries:
            raise ResourceLimitExceeded("entangled factor growth exceeds budget")
        state=np.ones(1,complex)
        for key in keys:state=np.kron(self.blocks[key][1],state)
        matrix=instruction_matrix(ins)
        state=self.engine.apply_dense(state,m,matrix,tuple(wires.index(x) for x in q))
        for key in keys:del self.blocks[key]
        key=keys[0];self.blocks[key]=(wires,state)
        for w in wires:self.owner[w]=key
        self.peak=max(self.peak,m)
    def amplitude(self,index):
        if not isinstance(index,int) or not 0<=index<1<<self.n:raise ValidationError("basis index out of range")
        result=1+0j
        for wires,v in self.blocks.values():result*=v[sum(((index>>w)&1)<<i for i,w in enumerate(wires))]
        return complex(result)
    def sample(self,shots,seed=None,measures=(),n_clbits=0):
        if not isinstance(shots,int) or shots<1 or shots*self.n>10_000_000:raise ResourceLimitExceeded("factor sampling budget")
        rng=np.random.default_rng(seed);bits=np.zeros((shots,self.n),dtype=np.uint8)
        for wires,v in self.blocks.values():
            p=np.abs(v)**2; norm=p.sum()
            if not np.isfinite(norm) or abs(norm-1)>1e-8:raise ValidationError("factor norm invalid")
            draw=rng.choice(len(v),size=shots,p=p/norm)
            for i,w in enumerate(wires):bits[:,w]=(draw>>i)&1
        if measures:
            if n_clbits*shots>10_000_000:raise ResourceLimitExceeded("classical sampling budget")
            out=np.zeros((shots,n_clbits),np.uint8)
            for m in measures:
                for w,b in zip(m.qubits,m.clbits):out[:,b]=bits[:,w]
            bits=out
        counts={}
        for row in bits:
            s="".join(str(int(b)) for b in row[::-1]);counts[s]=counts.get(s,0)+1
        return counts
    @property
    def stored_amplitudes(self):return sum(len(v) for _,v in self.blocks.values())
    @classmethod
    def from_circuit(cls,c,**kwargs):
        if not c.is_bound() or c.has_mid_circuit_measurement() or any(i.condition or i.name=="reset" for i in c):
            raise ValidationError("factor backend requires bound static circuit")
        f=cls(c.n_qubits,**kwargs)
        for i in c:
            if i.is_gate:f.apply(i)
        if c.global_phase:
            key=min(f.blocks);w,v=f.blocks[key];f.blocks[key]=(w,v*np.exp(1j*c.global_phase))
        return f
