"""Solver-backed common-decision scenario optimization and epsilon frontiers."""
from __future__ import annotations
import math
from .problem.ir import ProblemIR
from .solvers.highs import solve_highs
from .errors import ValidationError,ResourceLimitExceeded

def common_decision(scenarios,*,mode="worst",probabilities=None,time_limit=10):
    """Exact formulation for finite hard-linear shared decisions; no recourse.
    All scenarios may have different constraints and objectives, same variables.
    """
    from itertools import islice
    scenarios=list(islice(iter(scenarios),33))
    if not 1<=len(scenarios)<=32 or mode not in ("worst","expected") or not 0<time_limit<=60:raise ValidationError("scenario limits")
    first=scenarios[0]
    if not isinstance(first,ProblemIR):raise ValidationError("expected ProblemIR")
    if first.n_variables>2000 or sum(len(p.constraints) for p in scenarios)>20000:raise ResourceLimitExceeded("scenario model budget")
    for p in scenarios:
        if p.sense!=first.sense or p.variables!=first.variables or not p.is_linear() or any(not c.hard for c in p.constraints):raise ValidationError("same domains/sense, hard linear models required")
    weights=[1/len(scenarios)]*len(scenarios) if probabilities is None else list(probabilities)
    if len(weights)!=len(scenarios) or any(not math.isfinite(w) or w<0 for w in weights) or not math.isclose(sum(weights),1,abs_tol=1e-9):raise ValidationError("probabilities must sum to one")
    base=ProblemIR.from_dict(first.to_dict());base.constraints=[]
    for j,p in enumerate(scenarios):
        for i,c in enumerate(p.constraints):base.add_constraint(f"sc_{j}_{i}",c.coeffs,c.sense,c.rhs)
    if mode=="expected":
        base.set_objective({k:sum(w*p.linear.get(k,0) for w,p in zip(weights,scenarios)) for k in first.names},constant=sum(w*p.constant for w,p in zip(weights,scenarios)))
    else:
        z="__scenario_worst"
        if z in base.variables:raise ValidationError("reserved name")
        base.add_variable(z,lb=-math.inf,ub=math.inf)
        for j,p in enumerate(scenarios):
            # z >= objective for minimization, z <= objective for maximization
            base.add_constraint(f"worst_{j}",{z:1,**{k:-v for k,v in p.linear.items()}},">=" if first.sense=="min" else "<=",p.constant)
        base.set_objective({z:1})
    r=solve_highs(base,time_limit=time_limit)
    out={"status":r.status,"mode":mode,"runtime":r.runtime,"scenario_count":len(scenarios),"scope":"common first-stage decision, no scenario-dependent recourse"}
    if r.ok:
        x={k:r.x[k] for k in first.names};checks=[p.check(x) for p in scenarios]
        if not all(c.feasible for c in checks) or not base.check(r.x).feasible:raise ValidationError("scenario verification failed")
        values=[c.objective for c in checks];objective=sum(w*v for w,v in zip(weights,values)) if mode=="expected" else (max(values) if first.sense=="min" else min(values))
        if not math.isclose(objective,r.objective,abs_tol=1e-6,rel_tol=1e-6):raise ValidationError("scenario objective mismatch")
        out.update(solution=x,values=values,objective=objective,verified=True)
    return out

def epsilon_frontier(problem,secondary,epsilons,*,secondary_sense="min",time_limit=5):
    """Sample a 2-objective frontier with epsilon constraints and lexicographic tie break.
    Returns verified nondominated candidates among sampled thresholds, not a complete frontier.
    """
    from itertools import islice
    E=list(islice(iter(epsilons),65))
    if not 1<=len(E)<=64 or any(not math.isfinite(e) for e in E) or secondary_sense not in ("min","max") or not 0<time_limit<=60:raise ValidationError("epsilon budget")
    if not problem.is_linear() or any(not c.hard for c in problem.constraints) or any(k not in problem.variables or not math.isfinite(v) for k,v in secondary.items()):raise ValidationError("hard linear objectives required")
    rows=[];errors=[];sign1=1 if problem.sense=="min" else -1;sign2=1 if secondary_sense=="min" else -1
    for e in E:
        p=ProblemIR.from_dict(problem.to_dict());p.add_constraint("__epsilon",secondary,"<=" if sign2==1 else ">=",e)
        r=solve_highs(p,time_limit=time_limit)
        if r.status!="optimal":errors.append({"epsilon":e,"status":r.status});continue
        p.add_constraint("__primary_opt",problem.linear,"<=" if sign1==1 else ">=",r.objective-problem.constant+sign1*1e-7)
        p.sense=secondary_sense;p.set_objective(secondary);s=solve_highs(p,time_limit=time_limit)
        if s.status!="optimal":errors.append({"epsilon":e,"status":s.status});continue
        chk=problem.check(s.x)
        if not chk.feasible or not p.check(s.x).feasible:raise ValidationError("frontier feasibility verification failed")
        rows.append({"epsilon":e,"primary":chk.objective,"secondary":s.objective,"solution":s.x})
    def dominates(a,b):
        x=sign1*(a["primary"]-b["primary"]);y=sign2*(a["secondary"]-b["secondary"])
        return x<=1e-7 and y<=1e-7 and min(x,y)<-1e-7
    results=[]
    for a in rows:
        if not any(dominates(b,a) for b in rows) and not any(math.isclose(a["primary"],b["primary"],abs_tol=1e-7) and math.isclose(a["secondary"],b["secondary"],abs_tol=1e-7) for b in results):results.append(a)
    return {"candidates":results,"unresolved":errors,"verified":True,"scope":"sampled epsilon frontier, not exhaustive"}
