"""Perfect-syndrome toric CSS experiments and bounded exact graph matching."""
from collections import deque
from functools import lru_cache
from math import sqrt
import numpy as np
from .errors import ValidationError, ResourceLimitExceeded
from .qec_a7 import binary_matrix, solve_gf2

def toric_code(distance):
    if type(distance)!=int or distance<2: raise ValidationError("distance must be integer >=2")
    if distance>20: raise ResourceLimitExceeded("dense check matrix reference limited to distance 20")
    d=distance; n=2*d*d
    def e(x,y,orientation): return 2*((y%d)*d+x%d)+orientation
    hx=np.zeros((d*d,n),np.uint8);hz=hx.copy()
    for y in range(d):
        for x in range(d):
            row=y*d+x
            hx[row,[e(x,y,0),e(x-1,y,0),e(x,y,1),e(x,y-1,1)]]=1
            hz[row,[e(x,y,0),e(x,y+1,0),e(x,y,1),e(x+1,y,1)]]=1
    return {'hx':hx,'hz':hz,'physical_qubits':n,'logical_qubits':2,'distance':d}

def graph_matching(checks, syndrome, *, max_defects=16):
    """Exact minimum cardinality correction for two-endpoint columns; no boundary nodes."""
    h=binary_matrix(checks);s=np.asarray(syndrome)
    if s.shape!=(len(h),) or not np.isin(s,[0,1]).all() or np.any(h.sum(0)!=2): raise ValidationError("need binary syndrome and two-endpoint checks")
    defect=list(map(int,np.flatnonzero(s)));m=len(defect)
    if not 0<=max_defects<=20: raise ValidationError("max_defects must be 0..20")
    if m%2: raise ValidationError("odd syndrome has no graphlike correction")
    if m>max_defects: raise ResourceLimitExceeded("matching defect budget")
    adj=[[] for _ in h]
    for j in range(h.shape[1]):
        a,b=np.flatnonzero(h[:,j]);adj[a].append((b,j));adj[b].append((a,j))
    paths={}
    for i,a in enumerate(defect):
        prev={a:None};queue=deque([a])
        while queue:
            u=queue.popleft()
            for v,j in adj[u]:
                if v not in prev: prev[v]=(u,j);queue.append(v)
        for k,b in enumerate(defect[i+1:],i+1):
            if b not in prev: continue
            path=[];v=b
            while v!=a:
                v,j=prev[v];path.append(j)
            paths[i,k]=path
    @lru_cache(None)
    def best(mask):
        if not mask:return 0,()
        i=(mask&-mask).bit_length()-1; rest=mask^(1<<i); answer=(float('inf'),())
        for j in range(i+1,m):
            if rest>>j&1 and (i,j) in paths:
                cost,pairs=best(rest^(1<<j)); v=cost+len(paths[i,j])
                if v<answer[0]:answer=(v,((i,j),)+pairs)
        return answer
    cost,pairs=best((1<<m)-1)
    if not np.isfinite(cost):raise ValidationError("syndrome disconnected")
    out=np.zeros(h.shape[1],np.uint8)
    for pair in pairs:
        for j in paths[pair]:out[j]^=1
    return {'correction':out,'weight':int(out.sum()),'matching_cost':int(cost),'pairs':[(defect[a],defect[b]) for a,b in pairs]}

def toric_experiment(distance, probability, *, trials=100, seed=0, max_defects=16):
    """Independent X errors, perfect syndrome, Wilson 95% binomial interval."""
    if not 0<=probability<=1 or type(trials)!=int or not 1<=trials<=10000:raise ValidationError("invalid experiment parameters")
    code=toric_code(distance); hx,hz=code['hx'],code['hz'];n=code['physical_qubits']
    if trials*n*len(hz)>20_000_000:raise ResourceLimitExceeded("experiment work limit")
    rng=np.random.default_rng(seed); failures=0
    for _ in range(trials):
        error=(rng.random(n)<probability).astype(np.uint8)
        correction=graph_matching(hz,(hz@error)%2,max_defects=max_defects)['correction']
        residual=error^correction
        failures+=solve_gf2(hx.T,residual) is None
    p=failures/trials;z=1.959963984540054;den=1+z*z/trials
    mid=(p+z*z/(2*trials))/den; half=z*sqrt((p*(1-p)+z*z/(4*trials))/trials)/den
    return {'trials':trials,'logical_failures':failures,'rate':p,'wilson95':(max(0,mid-half),min(1,mid+half)),'distance':distance,'physical_error_rate':probability,'model':'independent X, perfect syndrome, unit edge weights'}
