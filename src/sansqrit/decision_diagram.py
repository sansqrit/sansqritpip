"""Reduced ordered binary amplitude DAG with exact byte-key leaf interning.

Unlike a weighted quantum decision diagram, identical unweighted subtrees share
nodes; amplitude values are not normalized to merge proportional subtrees.
"""
import math
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded

class AmplitudeDAG:
    def __init__(self,n,*,max_nodes=100000):
        if type(n)!=int or not 1<=n<=500 or not 1<=max_nodes<=1_000_000:raise ValidationError("invalid DAG budget")
        self.n=n;self.max_nodes=max_nodes;self.nodes=[];self.index={};self.root=None
    def _intern(self,key):
        if key not in self.index:
            if len(self.nodes)>=self.max_nodes:raise ResourceLimitExceeded("amplitude DAG node budget")
            self.index[key]=len(self.nodes);self.nodes.append(key)
        return self.index[key]
    def _leaf(self,v):
        if not np.isfinite(v):raise ValidationError("nonfinite amplitude")
        return self._intern(("leaf",np.asarray(v,dtype="<c16").tobytes()))
    @classmethod
    def from_dense(cls,v,*,max_nodes=100000,max_entries=2**18):
        a=np.asarray(v,complex)
        if a.ndim!=1 or not 2<=a.size<=max_entries or a.size&(a.size-1):raise ResourceLimitExceeded("invalid dense DAG size")
        d=cls(a.size.bit_length()-1,max_nodes=max_nodes)
        ids=[d._leaf(x) for x in a]
        while len(ids)>1:ids=[d._intern(("node",ids[i],ids[i+1])) for i in range(0,len(ids),2)]
        d.root=ids[0];return d
    @classmethod
    def uniform(cls,n,*,max_nodes=100000):
        d=cls(n,max_nodes=max_nodes);root=d._leaf(2.**(-n/2))
        for _ in range(n):root=d._intern(("node",root,root))
        d.root=root;return d
    def amplitude(self,index):
        if type(index)!=int or not 0<=index<1<<self.n or self.root is None:raise ValidationError("invalid basis index")
        k=self.root
        for i in reversed(range(self.n)):k=self.nodes[k][1+((index>>i)&1)]
        return complex(np.frombuffer(self.nodes[k][1],dtype="<c16")[0])
    def norm_squared(self):
        masses=[]
        for node in self.nodes:
            if node[0]=="leaf":masses.append(float(abs(np.frombuffer(node[1],dtype="<c16")[0])**2))
            else:masses.append(masses[node[1]]+masses[node[2]])
        return masses[self.root]
    def sample(self,shots,seed=None):
        if type(shots)!=int or shots<1 or shots*self.n>10_000_000:raise ResourceLimitExceeded("DAG sampling budget")
        mass=[]
        for node in self.nodes:
            if node[0]=="leaf":mass.append(float(abs(np.frombuffer(node[1],dtype="<c16")[0])**2))
            else:mass.append(mass[node[1]]+mass[node[2]])
        if not np.isclose(mass[self.root],1,atol=1e-8):raise ValidationError("DAG state not normalized")
        rng=np.random.default_rng(seed);counts={}
        for _ in range(shots):
            k=self.root;bits=[]
            for j in range(self.n):
                _,l,r=self.nodes[k];b=int(rng.random()<mass[r]/mass[k]);bits.append(str(b));k=(l,r)[b]
            s=''.join(bits);counts[s]=counts.get(s,0)+1
        return counts
