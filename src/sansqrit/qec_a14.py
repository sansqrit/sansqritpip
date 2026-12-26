"""Bounded exact stabilizer distance, quantum erasure and degenerate decoding."""
from __future__ import annotations
from itertools import combinations,product
from math import comb
from collections import defaultdict
import math,time
from .qec_research import SmallCode,word,anticommutes
from .errors import ValidationError,ResourceLimitExceeded

def _errors(n,qs=None):
    qs=tuple(range(n)) if qs is None else tuple(qs)
    for p in product(range(4),repeat=len(qs)):
        x=z=0
        for q,a in zip(qs,p):
            if a&1:x|=1<<q
            if a&2:z|=1<<q
        yield x,z

def distance(code,*,max_weight=5,max_candidates=250000):
    """Find minimum nontrivial zero-syndrome Pauli. Returns lower bound if truncated."""
    s=SmallCode(code); examined=0
    if type(max_weight)!=int or max_weight<1:raise ValidationError("invalid weight")
    for w in range(1,min(max_weight,s.n)+1):
        for qs in combinations(range(s.n),w):
            for x,z in _errors(s.n,qs):
                if (x|z).bit_count()!=w:continue
                examined+=1
                if examined>max_candidates:raise ResourceLimitExceeded("distance search budget")
                if not any(s.syndrome((x,z))) and s.logical((x,z))!="I":
                    return {"distance":w,"witness":word((x,z),s.n),"examined":examined,"exact":True,"code":s.code.name}
    return {"distance":None,"lower_bound":min(max_weight,s.n)+1,"examined":examined,"exact":False,"code":s.code.name}

def erasure_check(code,erased,*,max_erasures=8):
    """Quantum erasure is correctable iff no nontrivial logical Pauli is supported there."""
    s=SmallCode(code);qs=tuple(erased)
    if len(qs)>max_erasures or max_erasures>10:raise ResourceLimitExceeded("erasure search budget")
    if len(set(qs))!=len(qs) or any(type(q)!=int or not 0<=q<s.n for q in qs):raise ValidationError("invalid erased wires")
    for e in _errors(s.n,qs):
        if not any(s.syndrome(e)) and s.logical(e)!="I":return {"correctable":False,"logical_witness":word(e,s.n),"erased":qs,"exact":True}
    return {"correctable":True,"logical_witness":None,"erased":qs,"exact":True}

def degenerate_decoder(code,probability,*,max_qubits=9,max_candidates=262144):
    """Exact iid depolarizing coset MAP decoder, ideal syndrome only.
    Sum over equivalent errors, not maximum probability of one physical error.
    """
    s=SmallCode(code)
    if not math.isfinite(probability) or not 0<=probability<=1:raise ValidationError("invalid probability")
    if s.n>max_qubits or 4**s.n>max_candidates or max_qubits>10:raise ResourceLimitExceeded("exact decoder enumeration budget")
    t=time.perf_counter();mass=defaultdict(lambda:[0.,0.,0.,0.]);reference={};representatives={}
    weights=[(1-probability)**(s.n-w)*(probability/3)**w for w in range(s.n+1)]
    for e in _errors(s.n):
        syn=s.syndrome(e);r=reference.setdefault(syn,e);x,z=e[0]^r[0],e[1]^r[1]
        label=anticommutes((x,z),s.lz)+2*anticommutes((x,z),s.lx)
        mass[syn][label]+=weights[(e[0]|e[1]).bit_count()]
        representatives.setdefault((syn,label),e)
    table={syn:representatives[syn,max(range(4),key=lambda j:(v[j],-j))] for syn,v in mass.items()}
    total=sum(sum(v) for v in mass.values());success=sum(max(v) for v in mass.values())
    if not math.isclose(total,1,abs_tol=1e-8):raise ValidationError("decoder probability not normalized")
    return {"table":table,"failure_probability":max(0.,1-success/total),"syndromes":len(table),"enumerated_errors":4**s.n,"build_seconds":time.perf_counter()-t,"scope":"ideal-syndrome independent depolarizing coset MAP, exponential reference"}
