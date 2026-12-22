"""Auditable exhaustive binary uncertainty and multiobjective baselines.
Small verification references complement solver-backed business_a13 APIs.
"""
from __future__ import annotations
from itertools import product,islice
import math,time
from .errors import ValidationError,ResourceLimitExceeded
from .problem.ir import ProblemIR
from .business_a13 import common_decision,epsilon_frontier

def _models(models,max_bits):
    models=list(islice(iter(models),33))
    if not 1<=len(models)<=32 or not 1<=max_bits<=18:raise ValidationError("model budget")
    p=models[0]
    if not isinstance(p,ProblemIR) or not p.is_binary() or not 1<=p.n_variables<=max_bits or any(not isinstance(m,ProblemIR) or m.variables!=p.variables or m.sense!=p.sense or not m.is_linear() or any(not c.hard for c in m.constraints) for m in models):raise ValidationError("same hard linear binary domains required")
    if (1<<p.n_variables)*sum(len(m.constraints)+1 for m in models)>5_000_000:raise ResourceLimitExceeded("enumeration work budget")
    return models

def verified_scenarios(models,*,probabilities=None,max_bits=14):
    models=_models(models,max_bits);p=models[0]
    weights=[1/len(models)]*len(models) if probabilities is None else list(probabilities)
    if len(weights)!=len(models) or any(not math.isfinite(w) or w<0 for w in weights) or not math.isclose(sum(weights),1,abs_tol=1e-9):raise ValidationError("scenario probabilities")
    sign=1 if p.sense=="min" else -1;best={"worst":None,"expected":None};feasible=0
    t=time.perf_counter()
    for bits in product((0,1),repeat=p.n_variables):
        x=dict(zip(p.names,bits));checks=[m.check(x) for m in models]
        if not all(k.feasible for k in checks):continue
        feasible+=1;v=[k.objective for k in checks]
        scores={"worst":sign*max(sign*z for z in v),"expected":sum(w*z for w,z in zip(weights,v))}
        for k,s in scores.items():
            if best[k] is None or sign*s<sign*best[k]:best[k]=s
    elapsed=time.perf_counter()-t;results={}
    for mode in best:
        r=common_decision(models,mode=mode,probabilities=weights)
        if best[mode] is None:
            if r["status"]!="infeasible":raise ValidationError("scenario infeasibility mismatch")
        elif r["status"]!="optimal" or not math.isclose(r["objective"],best[mode],abs_tol=1e-6,rel_tol=1e-7):raise ValidationError("scenario objective mismatch")
        results[mode]={**r,"reference_objective":best[mode],"objective_gap":None if best[mode] is None else abs(r["objective"]-best[mode])}
    return {"results":results,"enumerated":1<<p.n_variables,"feasible":feasible,"reference_seconds":elapsed,"uncertainty":"finite declared scenarios; shared decision only"}

def exact_frontier(problem,secondary,*,secondary_sense="min",max_bits=12):
    p=_models([problem],max_bits)[0]
    if secondary_sense not in ("min","max") or any(k not in p.variables or not math.isfinite(v) for k,v in secondary.items()):raise ValidationError("secondary objective")
    s1=1 if p.sense=="min" else -1;s2=1 if secondary_sense=="min" else -1
    rows=[]
    for bits in product((0,1),repeat=p.n_variables):
        x=dict(zip(p.names,bits));r=p.check(x)
        if r.feasible:rows.append((s1*r.objective,s2*sum(x[k]*v for k,v in secondary.items()),x))
    rows.sort(key=lambda r:r[:2]);best=math.inf;pareto=[]
    for a,b,x in rows:
        if b<best-1e-9:
            pareto.append({"primary":s1*a,"secondary":s2*b,"solution":x});best=b
    # Independently solve each nondominated epsilon slice through MILP.
    if len(pareto)>64:raise ResourceLimitExceeded("frontier verification slice limit")
    if pareto:
        ref=epsilon_frontier(p,secondary,[r["secondary"] for r in pareto],secondary_sense=secondary_sense)
        if ref["unresolved"] or len(ref["candidates"])!=len(pareto) or any(not any(math.isclose(r["primary"],v["primary"],abs_tol=1e-6) and math.isclose(r["secondary"],v["secondary"],abs_tol=1e-6) for v in ref["candidates"]) for r in pareto):raise ValidationError("frontier solver disagreement")
    return {"candidates":pareto,"feasible_assignments":len(rows),"enumerated":1<<p.n_variables,"verified":True,"scope":"complete finite binary objective frontier; ties represented once"}
