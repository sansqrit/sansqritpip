"""Strict local detector-model interchange and graphlike shortest logical fault witness."""
from __future__ import annotations
import heapq,math,json
from .errors import ValidationError,ResourceLimitExceeded
def validate_dem(model):
    if not isinstance(model,dict) or set(model)!={"schema","detectors","observables","faults"} or model["schema"]!="sansqrit.dem/1":raise ValidationError("DEM schema")
    n,m=model["detectors"],model["observables"];faults=model["faults"]
    if type(n)!=int or type(m)!=int or not 1<=n<=64 or not 1<=m<=8 or not isinstance(faults,list) or len(faults)>4096:raise ValidationError("DEM bounds")
    for r in faults:
        if not isinstance(r,dict) or set(r)!={"detectors","observables","probability"}:raise ValidationError("fault schema")
        a,b,p=r["detectors"],r["observables"],r["probability"]
        if not isinstance(a,list) or not isinstance(b,list) or len(set(a))!=len(a) or len(set(b))!=len(b) or any(type(q)!=int or not 0<=q<n for q in a) or any(type(q)!=int or not 0<=q<m for q in b) or type(p) not in (int,float) or not math.isfinite(p) or not 0<p<.5:raise ValidationError("invalid fault")
    return model

def graphlike_logical_error(model,*,max_states=200000,weight="count"):
    """Dijkstra on detector syndrome + logical mask; a witness with zero
    syndrome and nonzero logical mask. Assumes independent graphlike faults.
    """
    d=validate_dem(model);n=d["detectors"]
    if n>18 or d["observables"]>4 or not 1<=max_states<=1000000 or weight not in ("count","log_odds"):raise ResourceLimitExceeded("search bounds")
    edges=[]
    for r in d["faults"]:
        if len(r["detectors"])>2:raise ValidationError("correlated hyperedge unsupported")
        mask=sum(1<<q for q in r["detectors"])|(sum(1<<q for q in r["observables"])<<n)
        if mask:edges.append((mask,1. if weight=="count" else math.log((1-r["probability"])/r["probability"])))
        else:edges.append((0,1.))
    best={0:0.};parents={};queue=[(0.,0)];expanded=0
    while queue:
        cost,s=heapq.heappop(queue)
        if cost!=best[s]:continue
        expanded+=1
        if s and s&((1<<n)-1)==0:
            x=s;witness=[]
            while x:prev,j=parents[x];witness.append(j);x=prev
            return {"found":True,"fault_indices":list(reversed(witness)),"weight":cost,"logical_mask":s>>n,"expanded":expanded,"method":"exact bounded syndrome-state shortest path"}
        for j,(mask,w) in enumerate(edges):
            if not mask:continue
            t=s^mask;new=cost+w
            if new<best.get(t,math.inf):
                best[t]=new;parents[t]=(s,j);heapq.heappush(queue,(new,t))
                if len(best)>max_states:raise ResourceLimitExceeded("syndrome search budget")
    return {"found":False,"expanded":expanded,"method":"bounded exhaustive graphlike state search"}

def dem_json(model):
    return json.dumps(validate_dem(model),sort_keys=True,separators=(",",":"),allow_nan=False)
def parse_dem(text):
    if not isinstance(text,str) or len(text)>1<<20:raise ResourceLimitExceeded("DEM input")
    try:m=json.loads(text)
    except (ValueError,RecursionError) as e:raise ValidationError("invalid DEM JSON") from e
    return validate_dem(m)
