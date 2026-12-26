"""Validated small-code stabilizer algebra and ideal syndrome experiments.

Pauli words omit global phase (symplectic binary representation). The decoder
enumerates errors up to a configurable weight, not MWPM or a production decoder.
"""
from __future__ import annotations
from itertools import combinations,product
from math import comb
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .qec import StabilizerCode,get_code,_parse_pauli_term
from .quantum.circuit_ir import CircuitIR

def masks(word):
    x=z=0
    if not word or set(word)-set("IXYZ"):raise ValidationError("invalid Pauli word")
    for q,p in enumerate(reversed(word)):
        if p in "XY":x|=1<<q
        if p in "ZY":z|=1<<q
    return x,z

def _term(term,n):
    w=["I"]*n
    for p,q in _parse_pauli_term(term):
        if not 0<=q<n or w[n-1-q]!="I":raise ValidationError("invalid stabilizer term")
        w[n-1-q]=p
    return masks("".join(w))

def word(error,n):
    x,z=error
    if not 0<=x<1<<n or not 0<=z<1<<n:raise ValidationError("invalid masks")
    return "".join("IXZY"[((x>>q)&1)+2*((z>>q)&1)] for q in reversed(range(n)))

def anticommutes(a,b):return ((a[0]&b[1]).bit_count()+(a[1]&b[0]).bit_count())&1

def _rank(rows):
    piv={}
    for a in rows:
        while a:
            j=a.bit_length()-1
            if j in piv:a^=piv[j]
            else:piv[j]=a;break
    return len(piv)

class SmallCode:
    def __init__(self,code):
        c=get_code(code) if isinstance(code,str) else code
        if not isinstance(c,StabilizerCode) or c.k!=1 or not 1<=c.n<=32:raise ValidationError("bounded single-logical stabilizer code required")
        self.code=c;self.n=c.n;self.checks=tuple(_term(w,c.n) for w in c.stabilizers)
        self.lx=_term(c.logical_x,c.n);self.lz=_term(c.logical_z,c.n)
        if any(anticommutes(a,b) for a in self.checks for b in self.checks) or _rank([x|(z<<c.n) for x,z in self.checks])!=c.n-1 or not anticommutes(self.lx,self.lz) or any(anticommutes(a,l) for a in self.checks for l in (self.lx,self.lz)):raise ValidationError("inconsistent stabilizer code")
    def syndrome(self,error):
        if isinstance(error,str):
            if len(error)!=self.n:raise ValidationError("error width mismatch")
            error=masks(error)
        word(error,self.n)
        return tuple(anticommutes(error,s) for s in self.checks)
    def logical(self,error):
        if any(self.syndrome(error)):raise ValidationError("residual has nonzero syndrome")
        return "IXZY"[anticommutes(error,self.lz)+2*anticommutes(error,self.lx)]
    def table(self,max_weight=1,*,max_candidates=200000):
        if type(max_weight)!=int or not 0<=max_weight<=self.n:raise ValidationError("invalid decoder weight")
        if sum(comb(self.n,w)*3**w for w in range(max_weight+1))>max_candidates:raise ResourceLimitExceeded("decoder enumeration budget")
        table={}
        for w in range(max_weight+1):
            for qs in combinations(range(self.n),w):
                for ps in product("XYZ",repeat=w):
                    x=z=0
                    for q,p in zip(qs,ps):
                        if p in "XY":x|=1<<q
                        if p in "ZY":z|=1<<q
                    table.setdefault(self.syndrome((x,z)),(x,z))
        return table
    def correct(self,error,table):
        if isinstance(error,str):
            if len(error)!=self.n:raise ValidationError("error width mismatch")
            error=masks(error)
        syn=self.syndrome(error);corr=table.get(syn)
        if corr is None:return {"syndrome":syn,"decoded":False,"logical":None}
        residual=(error[0]^corr[0],error[1]^corr[1])
        return {"syndrome":syn,"decoded":True,"correction":word(corr,self.n),"logical":self.logical(residual)}
    def experiment(self,p,*,trials=10000,seed=0,max_weight=1):
        if not np.isfinite(p) or not 0<=p<=1 or type(trials)!=int or not 1<=trials<=200000 or trials*self.n>5000000:raise ValidationError("invalid experiment budget")
        rng=np.random.default_rng(seed);table=self.table(max_weight);fail=unknown=0
        for row in rng.choice(4,size=(trials,self.n),p=[1-p,p/3,p/3,p/3]):
            out=self.correct("".join("IXYZ"[v] for v in row),table)
            fail+=out["logical"]!="I";unknown+=not out["decoded"]
        phat=fail/trials;z=1.95996398454;den=1+z*z/trials;center=(phat+z*z/(2*trials))/den;rad=z*np.sqrt(phat*(1-phat)/trials+z*z/(4*trials**2))/den
        return {"code":self.code.name,"logical_failures":fail,"unresolved":unknown,"trials":trials,"failure_rate":phat,"wilson_95":[max(0.,center-rad),min(1.,center+rad)],"seed":seed,"noise":"independent depolarizing data errors; perfect syndrome"}
    def syndrome_circuit(self,rounds=1):
        """Ideal stabilizer measurement, ancilla reused with reset each check."""
        if type(rounds)!=int or not 1<=rounds<=100 or rounds*len(self.checks)>10000:raise ResourceLimitExceeded("syndrome round budget")
        anc=self.n;c=CircuitIR(self.n+1,rounds*len(self.checks))
        for r in range(rounds):
            for j,s in enumerate(self.checks):
                c.reset(anc).h(anc)
                for q,p in enumerate(reversed(word(s,self.n))):
                    if p!="I":c.append({"X":"CNOT","Y":"CY","Z":"CZ"}[p],(anc,q))
                c.h(anc).measure(anc,r*len(self.checks)+j)
        return c

def detectors(syndromes,*,initial=None):
    a=np.asarray(syndromes)
    if a.ndim!=2 or not a.size or not np.isin(a,[0,1]).all():raise ValidationError("binary syndrome rounds required")
    first=np.zeros(a.shape[1],int) if initial is None else np.asarray(initial)
    if first.shape!=(a.shape[1],) or not np.isin(first,[0,1]).all():raise ValidationError("invalid initial syndrome")
    b=a.astype(np.uint8);return b^np.vstack([first,b[:-1]]).astype(np.uint8)

def distance_estimate(physical_error,threshold,operations,target_failure,*,prefactor=.1,max_distance=99):
    """User-supplied phenomenological scaling model, not calibrated hardware."""
    if not all(np.isfinite(x) for x in (physical_error,threshold,target_failure,prefactor)) or not 0<=physical_error<threshold<=1 or not 0<target_failure<1 or prefactor<=0 or type(operations)!=int or operations<1 or type(max_distance)!=int or max_distance<3:raise ValidationError("invalid resource model")
    for d in range(3,max_distance+1,2):
        p=prefactor*(physical_error/threshold)**((d+1)/2);bound=min(1.,operations*p)
        if bound<=target_failure:return {"distance":d,"per_operation_model":p,"union_bound":bound,"illustrative_patch_qubits":2*d*d-1,"model":"caller-parameterized scaling; no routing/factories/hardware validation"}
    raise ResourceLimitExceeded("no code distance within budget")
