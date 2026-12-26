"""Bounded deterministic multi-heuristic contraction order search."""
from __future__ import annotations
from itertools import combinations
import random,time
from .tensor_a9 import TensorPlan,_labels,_digest,topology,plan,execute
from .errors import ValidationError,ResourceLimitExceeded

def _search(labels,strategy,seed,max_elements,max_live_elements,max_pair_checks):
    rng=random.Random(seed);nodes=dict(enumerate(labels));nxt=len(nodes);steps=[]
    live=sum(1<<len(x) for x in labels);peak=max(1<<len(x) for x in labels);peak_live=live;work=checks=0
    if peak>max_elements or live>max_live_elements:raise ResourceLimitExceeded("tensor input budget")
    while nodes:
        candidates=[]
        for a,b in combinations(sorted(nodes),2):
            checks+=1
            if checks>max_pair_checks:raise ResourceLimitExceeded("tensor search pair-check budget")
            la,lb=nodes[a],nodes[b];common=set(la)&set(lb)
            if not common:continue
            lo=tuple(x for x in la+lb if x not in common);out=1<<len(lo);flops=out*(1<<len(common))
            if out>max_elements or live+out>max_live_elements:continue
            delta=out-(1<<len(la))-(1<<len(lb))
            scores={"rank":(out,flops,delta),"flops":(flops,out,delta),"memory":(delta,out,flops),"random":(max(0,len(lo)+rng.randint(-1,1)),flops,delta)}
            candidates.append((scores[strategy],a,b,lo,out,flops))
        if not candidates:raise ResourceLimitExceeded("no admissible next contraction")
        _,a,b,lo,out,flops=min(candidates);la,lb=nodes.pop(a),nodes.pop(b)
        peak=max(peak,out);peak_live=max(peak_live,live+out);work+=flops;live-=(1<<len(la))+(1<<len(lb))
        steps.append((a,b,nxt if lo else -1))
        if lo:nodes[nxt]=lo;nxt+=1;live+=out
    return steps,peak,work,peak_live,checks

def optimize_plan(c,*,max_elements=1<<20,max_live_elements=1<<24,trials=4,seed=0,max_tensors=96,max_pair_checks=1_000_000,objective="work"):
    """Retain the best feasible plan across baseline and multiple distinct heuristics.
    Small tensor network search only, does not claim global optimality.
    """
    if type(trials)!=int or not 0<=trials<=16 or objective not in ("work","peak_live"):raise ValidationError("invalid contraction options")
    if any(not i.is_gate and i.name!="barrier" or i.condition for i in c):raise ValidationError("static topology required")
    if type(max_tensors)!=int or not 1<=max_tensors<=128 or 2*c.n_qubits+len(c)>max_tensors:raise ResourceLimitExceeded("multi-heuristic network size")
    labels=_labels(c)
    if len(labels)>max_tensors:raise ResourceLimitExceeded("multi-heuristic network size")
    candidates=[];failures=[];start=time.perf_counter()
    try:candidates.append(("baseline",plan(c,max_elements,max_live_elements),0))
    except ResourceLimitExceeded as e:failures.append({"name":"baseline","reason":str(e)})
    signature=_digest(topology(c))
    for k,strategy in enumerate(["rank","flops","memory"]+["random"]*trials):
        name=f"{strategy}-{k}"
        try:
            steps,peak,work,live,checks=_search(labels,strategy,seed+k,max_elements,max_live_elements,max_pair_checks)
            candidates.append((name,TensorPlan(signature,tuple(steps),peak,work,len(labels),live),checks))
        except ResourceLimitExceeded as e:failures.append({"name":name,"reason":str(e)})
    if not candidates:raise ResourceLimitExceeded("all tensor planners refused")
    name,p,_=min(candidates,key=lambda item:(item[1].work,item[1].peak_live_elements,item[1].peak) if objective=="work" else (item[1].peak_live_elements,item[1].work,item[1].peak))
    return {"plan":p,"selected":name,"candidates":[{"name":n,"estimated_work":x.work,"peak_elements":x.peak,"peak_live_elements":x.peak_live_elements,"pair_checks":z} for n,x,z in candidates],"refused":failures,"planner_seconds":time.perf_counter()-start,"scope":"modeled tensor arithmetic and live elements, not RSS/GPU measurement"}

def optimized_amplitude(c,basis=0,**options):
    r=optimize_plan(c,**options)
    x=execute(c,basis,contraction_plan=r["plan"],max_elements=options.get("max_elements",1<<20),max_live_elements=options.get("max_live_elements",1<<24))
    if x.estimated_multiplications!=r["plan"].work or x.peak_tensor_elements!=r["plan"].peak:raise ValidationError("contraction plan cost disagrees with actual operation shapes")
    return {**r,"result":x}
