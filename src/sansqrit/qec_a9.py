"""Weighted graphlike syndrome decoding and bounded logical circuit reference."""
from functools import lru_cache
from heapq import heappush,heappop
from math import sqrt
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .qec_a7 import binary_matrix,solve_gf2
from .qec_a8 import toric_code
from .quantum.circuit_ir import CircuitIR

def weighted_decode(checks,syndrome,weights=None,*,max_defects=18):
    h=binary_matrix(checks);s=np.asarray(syndrome)
    if s.shape!=(len(h),) or not np.isin(s,[0,1]).all():raise ValidationError("invalid syndrome")
    w=np.ones(h.shape[1]) if weights is None else np.asarray(weights,float)
    if w.shape!=(h.shape[1],) or np.any(w<0) or not np.isfinite(w).all() or np.any(h.sum(0)!=2):raise ValidationError("two-endpoint checks and nonnegative finite weights required")
    ds=list(map(int,np.flatnonzero(s)));m=len(ds)
    if m%2:raise ValidationError("odd syndrome")
    if not 0<=max_defects<=20 or m>max_defects:raise ResourceLimitExceeded("weighted defect budget")
    adj=[[] for _ in h]
    for j in range(h.shape[1]):
        a,b=map(int,np.flatnonzero(h[:,j]));adj[a].append((b,j));adj[b].append((a,j))
    paths={}
    for i,a in enumerate(ds):
        dist={a:0.};prev={};heap=[(0.,a)]
        while heap:
            cost,u=heappop(heap)
            if cost!=dist[u]:continue
            for v,j in adj[u]:
                z=cost+w[j]
                if z<dist.get(v,float('inf')):dist[v]=z;prev[v]=(u,j);heappush(heap,(z,v))
        for k,b in enumerate(ds[i+1:],i+1):
            if b not in dist:continue
            path=[];v=b
            while v!=a:v,j=prev[v];path.append(j)
            paths[i,k]=(dist[b],path)
    @lru_cache(None)
    def match(mask):
        if not mask:return 0.,()
        i=(mask&-mask).bit_length()-1;rest=mask^(1<<i);best=(float('inf'),())
        for k in range(i+1,m):
            if rest>>k&1 and (i,k) in paths:
                c,p=match(rest^(1<<k));c+=paths[i,k][0]
                if c<best[0]:best=(c,((i,k),)+p)
        return best
    cost,pairs=match((1<<m)-1)
    if not np.isfinite(cost):raise ValidationError("unreachable syndrome")
    e=np.zeros(h.shape[1],np.uint8)
    for pair in pairs:
        for j in paths[pair][1]:e[j]^=1
    return {'correction':e,'weight':float(w@e),'matching_cost':cost,'pairs':[(ds[a],ds[b]) for a,b in pairs]}

def wilson(failures,trials):
    if not 0<=failures<=trials or trials<=0:raise ValidationError("invalid binomial counts")
    z=1.95996398454;p=failures/trials;den=1+z*z/trials;mid=(p+z*z/(2*trials))/den;half=z*sqrt((p*(1-p)+z*z/(4*trials))/trials)/den
    return max(0.,mid-half),min(1.,mid+half)

def adaptive_toric(distance,probabilities,*,min_trials=100,max_trials=1000,target_halfwidth=.03,seed=0,max_defects=18):
    code=toric_code(distance);hx,hz=code['hx'],code['hz'];n=hx.shape[1]
    p=np.broadcast_to(np.asarray(probabilities,float),(n,))
    if not np.isfinite(p).all() or np.any(p<=0) or np.any(p>=.5) or not 1<=min_trials<=max_trials<=10000 or not 0<target_halfwidth<1:raise ValidationError("invalid experiment")
    if max_trials*hx.size>30_000_000:raise ResourceLimitExceeded("experiment budget")
    w=np.log((1-p)/p);rng=np.random.default_rng(seed);fail=0;history=[]
    for i in range(1,max_trials+1):
        e=(rng.random(n)<p).astype(np.uint8);corr=weighted_decode(hz,hz@e%2,w,max_defects=max_defects)['correction'];fail+=solve_gf2(hx.T,e^corr) is None
        if i>=min_trials and (i%min_trials==0 or i==max_trials):
            lo,hi=wilson(fail,i);history.append((i,fail,lo,hi))
            if (hi-lo)/2<=target_halfwidth:break
    return {'trials':i,'logical_failures':fail,'rate':fail/i,'wilson95_descriptive':wilson(fail,i),'history':history,'stopped_early':i<max_trials,'model':'perfect syndrome independent X; adaptive interval not anytime-valid'}

def repetition_encode(logical,distance=3):
    """Encode static logical X/Z/CNOT circuits in bit-flip repetition code.
    Transversal X and CNOT, representative Z on first physical wire; not universal FT.
    """
    if type(distance)!=int or not 3<=distance<=31 or distance%2==0:raise ValidationError("odd distance 3..31 required")
    if logical.n_qubits*distance>500:raise ResourceLimitExceeded("logical width budget")
    out=CircuitIR(logical.n_qubits*distance);out.global_phase=logical.global_phase
    for i in logical:
        if i.condition is not None or i.name not in {'X','Z','CNOT','I','barrier'}:raise ValidationError("unsupported logical operation")
        if i.name in {'I','barrier'}:continue
        if i.name=='X':
            for j in range(distance):out.x(i.qubits[0]*distance+j)
        elif i.name=='Z':out.z(i.qubits[0]*distance)
        else:
            for j in range(distance):out.cx(i.qubits[0]*distance+j,i.qubits[1]*distance+j)
    return out

def repetition_syndrome(bits):
    a=np.asarray(bits)
    if a.ndim!=1 or len(a)<3 or len(a)%2==0 or not np.isin(a,[0,1]).all():raise ValidationError("odd binary repetition block required")
    return (a[:-1].astype(int)^a[1:].astype(int)).tolist()

def repetition_decode(syndrome):
    s=np.asarray(syndrome)
    if s.ndim!=1 or len(s)<2 or len(s)%2 or not np.isin(s,[0,1]).all():raise ValidationError("invalid repetition syndrome")
    e=np.r_[0,np.cumsum(s.astype(int))%2]
    return (e if e.sum()<len(e)/2 else 1-e).astype(np.uint8)

class DecoderRegistry:
    def __init__(self):self._decoders={'weighted':weighted_decode}
    def register(self,name,fn):
        if not name or name in self._decoders or not callable(fn):raise ValidationError("invalid decoder registration")
        self._decoders[name]=fn
    def decode(self,name,checks,syndrome,**kw):
        if name not in self._decoders:raise ValidationError("unknown decoder")
        h=binary_matrix(checks);s=np.asarray(syndrome);r=self._decoders[name](h,s,**kw);e=np.asarray(r['correction'])
        if e.shape!=(h.shape[1],) or not np.isin(e,[0,1]).all() or not np.array_equal(h@e%2,s):raise ValidationError("decoder returned invalid correction")
        return r
