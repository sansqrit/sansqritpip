"""Auditable bounded business optimization, input grouping and scenario evaluation."""
from __future__ import annotations
import hashlib,json,math
from itertools import product
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .problem.ir import ProblemIR

def _digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def grouped_split(rows,*,feature_keys,group_key=None,test_fraction=.2,seed=0,max_rows=100000):
    """Keep exact duplicate feature records and explicit group IDs in the same split.
    Transitive closure prevents bridges across duplicate and group relationships.
    No near-duplicate or time leakage guarantee. Labels must not be feature keys.
    """
    if not 0<test_fraction<1 or not feature_keys or len(set(feature_keys))!=len(feature_keys):raise ValidationError("invalid split configuration")
    from itertools import islice
    rows=list(islice(iter(rows),max_rows+1));n=len(rows)
    if not 2<=n<=max_rows:raise ResourceLimitExceeded("split row budget")
    parent=list(range(n));seen={};fingerprints=[]
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def join(i,j):
        a,b=root(i),root(j)
        if a!=b:parent[max(a,b)]=min(a,b)
    for i,r in enumerate(rows):
        if not isinstance(r,dict) or any(k not in r for k in feature_keys) or (group_key is not None and group_key not in r):raise ValidationError("missing split field")
        f=_digest([r[k] for k in feature_keys]);fingerprints.append(f);keys=[("features",f)]
        if group_key is not None:keys.append(("group",_digest(r[group_key])))
        for key in keys:
            if key in seen:join(i,seen[key])
            else:seen[key]=i
    clusters={}
    for i in range(n):clusters.setdefault(root(i),[]).append(i)
    if len(clusters)<2:raise ValidationError("cannot partition one connected duplicate/group component")
    items=list(clusters.values());np.random.default_rng(seed).shuffle(items)
    target=max(1,round(n*test_fraction));test=[]
    for g in items[:-1]:
        if len(test)>=target:break
        test.extend(g)
    test=set(test);train=sorted(set(range(n))-test);test=sorted(test)
    return {"train":train,"test":test,"unique_features":len(set(fingerprints)),"groups":len(clusters),"seed":seed,"feature_digest":_digest(fingerprints),"actual_test_fraction":len(test)/n,"exact_duplicate_overlap":len({fingerprints[i] for i in train}&{fingerprints[i] for i in test})}

def _assignments(p,max_assignments):
    if not isinstance(p,ProblemIR) or not p.names or any(not c.hard for c in p.constraints):raise ValidationError("hard finite integer problem required")
    ranges=[]
    for k in p.names:
        v=p.variables[k]
        if v.vtype not in ("binary","integer") or not math.isfinite(v.lb) or not math.isfinite(v.ub):raise ValidationError("finite integer variables required")
        ranges.append(range(math.ceil(v.lb),math.floor(v.ub)+1))
    if math.prod(len(r) for r in ranges)>max_assignments:raise ResourceLimitExceeded("assignment budget")
    for v in product(*ranges):
        x=dict(zip(p.names,v))
        if p.check(x).feasible:yield x

def pareto_exact(problem,objectives,*,max_assignments=4096,max_frontier=1024):
    """Exact finite-integer Pareto front (minimize each signed objective).
    objectives: sequence of (sense, coefficient mapping). Equal points retain one witness.
    """
    if not 2<=len(objectives)<=8:raise ValidationError("need 2–8 objectives")
    for sense,coeffs in objectives:
        if sense not in ("min","max") or set(coeffs)-set(problem.names) or any(not math.isfinite(v) for v in coeffs.values()):raise ValidationError("invalid objective")
    front=[];feasible=0
    for x in _assignments(problem,max_assignments):
        feasible+=1;raw=tuple(sum(v*x[k] for k,v in cs.items()) for _,cs in objectives)
        z=tuple(v if s=="min" else -v for v,(s,_) in zip(raw,objectives))
        if any(all(a<=b for a,b in zip(old,z)) for old,_,_ in front):continue
        front=[(old,vals,w) for old,vals,w in front if not all(a<=b for a,b in zip(z,old))]
        front.append((z,raw,x))
        if len(front)>max_frontier:raise ResourceLimitExceeded("Pareto frontier budget")
    return {"points":[{"objectives":list(vals),"assignment":x} for _,vals,x in sorted(front,key=lambda t:t[0])],"feasible_assignments":feasible,"exact":True,"scope":"bounded finite integer problem"}

def scenario_exact(problem,scenarios,*,mode="worst",probabilities=None,max_assignments=4096):
    """Common first-stage assignment feasible under all same-domain scenarios.
    Optimize worst-case or expected original objective. No recourse.
    """
    scenarios=tuple(scenarios)
    if not 1<=len(scenarios)<=64 or mode not in ("worst","expected"):raise ValidationError("invalid scenarios")
    if any(p.names!=problem.names or p.sense!=problem.sense or any(p.variables[k]!=problem.variables[k] for k in problem.names) or any(not c.hard for c in p.constraints) for p in scenarios):raise ValidationError("scenario domains/objective direction mismatch")
    probs=np.ones(len(scenarios))/len(scenarios) if probabilities is None else np.asarray(probabilities,float)
    if probs.shape!=(len(scenarios),) or not np.isfinite(probs).all() or (probs<0).any() or not np.isclose(probs.sum(),1):raise ValidationError("probabilities must sum to one")
    best=None;sign=1 if problem.sense=="min" else -1;feasible=0
    for x in _assignments(problem,max_assignments):
        checks=[p.check(x) for p in scenarios]
        if not all(c.feasible for c in checks):continue
        vals=[c.objective for c in checks];z=max(sign*v for v in vals) if mode=="worst" else sign*float(probs@vals)
        feasible+=1
        if best is None or z<best[0]:best=(z,x,vals)
    return {"status":"optimal" if best else "infeasible","mode":mode,"feasible_assignments":feasible,"solution":None if best is None else best[1],"objective":None if best is None else sign*best[0],"scenario_objectives":None if best is None else best[2],"scope":"exact bounded shared decision; no adaptive recourse"}

def repair_override(problem,previous,overrides,*,max_assignments=4096):
    """Minimize number of changed prior assignments subject to forced human overrides."""
    if set(previous)!=set(problem.names) or set(overrides)-set(problem.names) or any(not math.isfinite(v) for v in list(previous.values())+list(overrides.values())):raise ValidationError("invalid prior assignment or override")
    best=None;sign=1 if problem.sense=="min" else -1
    for x in _assignments(problem,max_assignments):
        if any(x[k]!=v for k,v in overrides.items()):continue
        z=(sum(v!=previous[k] for k,v in x.items()),sign*problem.objective_value(x))
        if best is None or z<best[0]:best=(z,x)
    return {"status":"optimal" if best else "infeasible","overrides":dict(overrides),"solution":None if not best else best[1],"changed_count":None if not best else best[0][0],"objective":None if not best else sign*best[0][1],"verified":bool(best and problem.check(best[1]).feasible)}

def business_kpi(*,baseline_cost,new_cost,implementation_cost=0,periods=1,currency="USD"):
    """Simple undiscounted comparison; caller supplies all monetary assumptions."""
    if type(periods)!=int or not 1<=periods<=1200 or any(not math.isfinite(v) or v<0 for v in (baseline_cost,new_cost,implementation_cost)) or not isinstance(currency,str) or not currency:raise ValidationError("invalid cost assumptions")
    gross=(baseline_cost-new_cost)*periods;net=gross-implementation_cost
    return {"currency":currency,"periods":periods,"gross_savings":gross,"net_savings":net,"roi":None if implementation_cost==0 else net/implementation_cost,"payback_periods":None if baseline_cost<=new_cost else implementation_cost/(baseline_cost-new_cost),"scope":"undiscounted scenario estimate, not proof of quantum advantage"}

def readiness(answers):
    """Explainable readiness checklist, not a prediction of quantum advantage."""
    keys=("objective_defined","constraints_defined","data_available","baseline_measured","validation_plan","resource_budget","privacy_review")
    if set(answers)!=set(keys) or any(type(v)!=bool for v in answers.values()):raise ValidationError("explicit boolean answer for each readiness question")
    missing=[k for k in keys if not answers[k]]
    return {"score":round(100*(len(keys)-len(missing))/len(keys),1),"missing":missing,"ready_for_bounded_pilot":not missing,"scope":"self-assessment checklist; no quantum advantage claim"}
