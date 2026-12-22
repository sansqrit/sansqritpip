"""Reproducible small-code logical error benchmarks; ideal syndrome, not QPU."""
from itertools import combinations,product
from functools import lru_cache
from heapq import heappush,heappop
from math import comb
from time import perf_counter
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .qec_research import SmallCode,word,masks
from .qec_a14 import distance,erasure_check,degenerate_decoder
from .qec_a9 import wilson,repetition_decode,repetition_syndrome
from .qec_a7 import binary_matrix

def _run_settings(trials,seed):
    if type(trials)!=int or not 1<=trials<=50000 or type(seed)!=int or seed<0:raise ValidationError("fixed trial budget or seed invalid")

def _latencies(values):
    return {k:float(np.percentile(values,p)) for k,p in (("p50",50),("p95",95),("p99",99))}

def stabilizer_benchmark(code,p,*,trials=4000,seed=0):
    """Enumerated coset MAP, independently sampled faults, and erasure witnesses."""
    _run_settings(trials,seed);s=SmallCode(code)
    d=distance(code);dec=degenerate_decoder(code,p);tab=dec["table"]
    known=[]
    for q in range(s.n):
        for a in "XYZ":
            w=["I"]*s.n;w[s.n-1-q]=a;w="".join(w)
            result=s.correct(w,tab)
            known.append({"fault":w,"logical":result["logical"]})
    erasures=[]
    if d["exact"] and d["distance"]<=3:
        for qs in combinations(range(s.n),d["distance"]-1):
            erasures.append(erasure_check(code,qs)["correctable"])
        x,z=masks(d["witness"]);bad=erasure_check(code,[q for q in range(s.n) if (x|z)>>q&1])
    else:bad=None
    rng=np.random.default_rng(seed);fails=0;times=[]
    for row in rng.choice(4,size=(trials,s.n),p=[1-p,p/3,p/3,p/3]):
        w="".join("IXYZ"[i] for i in row)
        t=perf_counter();r=s.correct(w,tab);times.append(perf_counter()-t)
        fails+=r["logical"]!="I"
    return {"code":s.code.name,"distance":d,"single_faults":known,"single_fault_successes":sum(r["logical"]=="I" for r in known),
        "erasure_cases":len(erasures),"correctable_erasures":sum(erasures),"uncorrectable_erasure":bad,
        "decoder_build_seconds":dec["build_seconds"],"decoder_seconds_quantiles":_latencies(times),
        "trials":trials,"seed":seed,"physical_probability":p,"logical_failures":fails,"logical_rate":fails/trials,
        "wilson95":wilson(fails,trials),"exact_logical_rate":dec["failure_probability"],
        "scope":"one-logical small stabilizer ideal-syndrome independent depolarizing data noise; no circuit noise"}

def repetition_benchmark(d,p,*,trials=4000,seed=0):
    _run_settings(trials,seed)
    if type(d)!=int or d%2!=1 or not 3<=d<=101 or not np.isfinite(p) or not 0<=p<=1:raise ValidationError("odd repetition distance, valid error rate")
    rng=np.random.default_rng(seed);fails=0;times=[]
    for row in (rng.random((trials,d))<p).astype(np.uint8):
        t=perf_counter();corr=repetition_decode(repetition_syndrome(row));times.append(perf_counter()-t)
        fails+=bool(np.any(corr^row))
    exact=sum(comb(d,k)*p**k*(1-p)**(d-k) for k in range(d//2+1,d+1))
    return {"distance":d,"physical_probability":p,"trials":trials,"seed":seed,"logical_failures":fails,
        "logical_rate":fails/trials,"exact_logical_rate":exact,"wilson95":wilson(fails,trials),
        "decoder_seconds_quantiles":_latencies(times),"scope":"independent bit flips, perfect syndrome; does not protect phase errors"}

def repetition_distance(p,operations,target_failure,*,max_distance=101):
    if not 0<=p<.5 or type(operations)!=int or operations<1 or not 0<target_failure<1 or type(max_distance)!=int or not 3<=max_distance<=101:raise ValidationError("invalid reliability inputs")
    for d in range(3,max_distance+1,2):
        prob=sum(comb(d,k)*p**k*(1-p)**(d-k) for k in range(d//2+1,d+1))
        if operations*prob<=target_failure:return {"distance":d,"per_operation_exact":prob,"union_bound":operations*prob,"physical_qubits":d,"scope":"independent X error blocks, perfect syndrome"}
    raise ResourceLimitExceeded("repetition distance budget exhausted")

def boundary_matching(checks,syndrome,weights=None,*,max_defects=18):
    """Exact bounded graphlike MWPM, allowing single-detector boundary edges.
    Nonnegative weights only. Reject hyperedges; verify returned syndrome."""
    h=binary_matrix(checks);s=np.asarray(syndrome);n,m=h.shape;ds=list(map(int,np.flatnonzero(s)))
    w=np.ones(m) if weights is None else np.asarray(weights,float)
    if s.shape!=(n,) or not np.isin(s,[0,1]).all() or w.shape!=(m,) or not np.isfinite(w).all() or np.any(w<0) or not np.isin(h.sum(0),[1,2]).all():raise ValidationError("graphlike checks, syndrome, nonnegative weights required")
    if type(max_defects)!=int or not 1<=max_defects<=20 or len(ds)>max_defects or n>10000 or m>40000:raise ResourceLimitExceeded("matching budget")
    adj=[[] for _ in range(n+1)]
    for j in range(m):
        endpoints=list(map(int,np.flatnonzero(h[:,j])));a=endpoints[0];b=endpoints[1] if len(endpoints)==2 else n
        adj[a].append((b,j));adj[b].append((a,j))
    paths={}
    for i,a in enumerate(ds):
        dist={a:0.};prev={};heap=[(0.,a)]
        while heap:
            val,u=heappop(heap)
            if val!=dist[u]:continue
            if u==n:continue # boundary is terminal, not a defect-pair transit
            for v,j in adj[u]:
                z=val+w[j]
                if z<dist.get(v,float("inf")):dist[v]=z;prev[v]=(u,j);heappush(heap,(z,v))
        for k,b in [(k,ds[k]) for k in range(i+1,len(ds))]+[(-1,n)]:
            if b not in dist:continue
            path=[];v=b
            while v!=a:v,j=prev[v];path.append(j)
            paths[i,k]=(dist[b],path)
    @lru_cache(None)
    def match(mask):
        if not mask:return 0.,()
        i=(mask&-mask).bit_length()-1;rest=mask^(1<<i);best=(float("inf"),())
        for k in [-1]+list(range(i+1,len(ds))):
            if (i,k) not in paths or (k>=0 and not rest>>k&1):continue
            val,pairs=match(rest if k<0 else rest^(1<<k));val+=paths[i,k][0]
            if val<best[0]:best=(val,((i,k),)+pairs)
        return best
    val,pairs=match((1<<len(ds))-1)
    if not np.isfinite(val):raise ValidationError("unreachable syndrome")
    e=np.zeros(m,np.uint8)
    for pair in pairs:
        for j in paths[pair][1]:e[j]^=1
    if not np.array_equal(h@e%2,s):raise ValidationError("matching syndrome disagreement")
    return {"correction":e,"weight":float(w@e),"matching_cost":float(val),
        "pairs":[(ds[i],None if k<0 else ds[k]) for i,k in pairs],"scope":"exact graphlike bounded defects; no correlated hyperedges"}

def matching_benchmark(d,p,*,trials=1000,seed=0):
    """Graphlike repetition checks, exhaustive weighted match validation plus trials."""
    _run_settings(trials,seed)
    if type(d)!=int or not 3<=d<=11 or d%2!=1 or not 0<p<.5:raise ValidationError("invalid small repetition fixture")
    h=np.zeros((d-1,d),np.uint8)
    for i in range(d-1):h[i,i:i+2]=1
    rng=np.random.default_rng(seed);probs=rng.uniform(p*.7,p*1.3,d);probs=np.minimum(probs,.499);w=np.log((1-probs)/probs)
    best={}
    for bits in product(range(2),repeat=d):
        a=np.array(bits,np.uint8);syn=tuple(h@a%2);best[syn]=min(best.get(syn,float("inf")),float(w@a))
    for syn,v in best.items():
        if not np.isclose(boundary_matching(h,syn,w)["weight"],v):raise ValidationError("matching differs from exhaustive reference")
    failures=0;times=[]
    for a in (rng.random((trials,d))<probs).astype(np.uint8):
        t=perf_counter();r=boundary_matching(h,h@a%2,w);times.append(perf_counter()-t);failures+=bool(np.any(a^r["correction"]))
    return {"distance":d,"seed":seed,"trials":trials,"exact_syndromes_checked":len(best),"logical_failures":failures,
        "logical_rate":failures/trials,"wilson95":wilson(failures,trials),"decoder_seconds_quantiles":_latencies(times),
        "physical_probabilities":probs.tolist(),"scope":"weighted independent-X repetition syndrome graph with boundaries"}

def compare_decoders(d=5,p=.12,*,trials=1000,seed=0):
    """Same seeded independent-X fault dataset for exact weighted matching and
    binary BP. Nonconvergence counted as a failure; no fallback masquerades as BP."""
    from .qec_a7 import belief_propagation
    from .qec_a9 import DecoderRegistry
    _run_settings(trials,seed)
    if type(d)!=int or not 3<=d<=11 or d%2!=1 or not 0<p<.5:raise ValidationError("small ideal repetition benchmark")
    h=np.zeros((d-1,d),np.uint8)
    for i in range(d-1):h[i,i:i+2]=1
    rng=np.random.default_rng(seed);ps=np.clip(rng.uniform(.8*p,1.2*p,d),1e-6,.499);w=np.log((1-ps)/ps)
    data=np.vstack([np.eye(d,dtype=np.uint8),(rng.random((trials,d))<ps).astype(np.uint8)])
    reg=DecoderRegistry();reg.register("boundary",boundary_matching)
    outputs={}
    for name in ("matching","bp"):
        times=[];fail=unknown=known=0
        for i,a in enumerate(data):
            s=h@a%2;t=perf_counter()
            if name=="matching":
                r=reg.decode("boundary",h,s,weights=w);ok=True
            else:
                r=belief_propagation(h,s,ps,iterations=2*d);ok=r["converged"] and np.array_equal(h@r["correction"]%2,s)
            duration=perf_counter()-t;correct=ok and np.array_equal(a,r["correction"])
            if i<d:known+=correct;continue
            times.append(duration);fail+=not correct;unknown+=not ok
        outputs[name]={"known_single_fault_successes":int(known),"known_single_faults":d,"failures":int(fail),"unresolved":int(unknown),"failure_rate":fail/trials,"wilson95":wilson(fail,trials),"seconds_quantiles":_latencies(times)}
    return {"decoders":outputs,"trials":trials,"seed":seed,"distance":d,"probabilities":ps.tolist(),"scope":"same ideal repetition fault dataset; BP nonconvergence counted as error; no general QEC decoder comparison"}
