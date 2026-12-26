"""Bounded exact enumerative binary optimizer for robust/Pareto/repair fixtures."""
from __future__ import annotations
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded

def binary_frontier(objectives,*,A=None,b=None,fixed=None,max_variables=20,max_candidates=1000000):
    """Minimize multiple linear objectives over binary feasible assignments.

    Returns nondominated unique objective vectors, with one representative
    assignment each. Exponential reference solver; refuses oversized requests.
    """
    c=np.asarray(objectives,float)
    if c.ndim!=2 or not c.size or not np.isfinite(c).all():raise ValidationError("objective matrix required")
    n=c.shape[1];fixed=dict(fixed or {})
    if n>min(max_variables,22) or any(type(k)!=int or not 0<=k<n or v not in (0,1) for k,v in fixed.items()):raise ResourceLimitExceeded("binary frontier size/fixed decisions")
    free=[j for j in range(n) if j not in fixed]
    if 1<<len(free)>max_candidates:raise ResourceLimitExceeded("candidate budget")
    if A is None:
        if b is not None:raise ValidationError("missing constraints")
        a=np.empty((0,n));rhs=np.empty(0)
    else:
        a=np.asarray(A,float);rhs=np.asarray(b,float)
        if a.ndim!=2 or a.shape[1]!=n or rhs.shape!=(len(a),) or not np.isfinite(a).all() or not np.isfinite(rhs).all():raise ValidationError("invalid constraints")
    frontier=[];feasible=0
    for k in range(1<<len(free)):
        x=np.zeros(n,int)
        for j,v in fixed.items():x[j]=v
        for i,j in enumerate(free):x[j]=(k>>i)&1
        if np.any(a@x>rhs+1e-9):continue
        feasible+=1;y=c@x
        if any(np.all(v<=y) for _,v in frontier):continue
        frontier=[(z,v) for z,v in frontier if not np.all(y<=v)]
        frontier.append((x,y))
        if len(frontier)>2000:raise ResourceLimitExceeded("frontier budget")
    return {"frontier":[{"assignment":x.tolist(),"objectives":y.tolist()} for x,y in sorted(frontier,key=lambda z:tuple(z[1]))],"feasible_candidates":feasible,"enumerated":1<<len(free),"method":"exact enumeration"}

def robust_binary(scenarios,**kwargs):
    """Minimax linear scenario cost; robust constraints may be stacked by caller."""
    result=binary_frontier(scenarios,**kwargs)
    if not result["frontier"]:return {"status":"infeasible",**result}
    best=min(result["frontier"],key=lambda x:max(x["objectives"]))
    return {"status":"optimal","assignment":best["assignment"],"worst_cost":max(best["objectives"]),**result}

def repair_binary(cost,previous,*,A=None,b=None,fixed=None):
    """Lexicographically minimize overrides from previous plan, then cost."""
    prev=np.asarray(previous);cost=np.asarray(cost,float)
    if prev.shape!=cost.shape or prev.ndim!=1 or not np.isin(prev,[0,1]).all():raise ValidationError("invalid previous plan")
    r=binary_frontier([1-2*prev,cost],A=A,b=b,fixed=fixed)
    if not r["frontier"]:return {"status":"infeasible",**r}
    best=r["frontier"][0]
    return {"status":"optimal","assignment":best["assignment"],"changes":int(np.count_nonzero(prev!=best["assignment"])),"cost":best["objectives"][1],**r}

def neighborhood_search(cost,previous,*,A=None,b=None,fixed=None,neighborhood=8,iterations=20,seed=0):
    """Seeded incumbent-preserving local exact binary neighborhoods.

    Requires feasible incumbent under the new constraints and fixed decisions.
    Not a global optimum certificate or solver-level warm-start API.
    """
    c=np.asarray(cost,float);x=np.asarray(previous);fixed=dict(fixed or {})
    if c.ndim!=1 or not 1<=len(c)<=300 or x.shape!=c.shape or not np.isfinite(c).all() or not np.isin(x,[0,1]).all() or any(type(k)!=int or not 0<=k<len(c) or v not in (0,1) for k,v in fixed.items()) or not 1<=neighborhood<=16 or not 1<=iterations<=200:raise ValidationError("invalid neighborhood options")
    a=np.asarray(A if A is not None else np.empty((0,len(c))),float);rhs=np.asarray(b if b is not None else [],float)
    if a.ndim!=2 or a.shape[1]!=len(c) or rhs.shape!=(len(a),) or not np.isfinite(a).all() or not np.isfinite(rhs).all():raise ValidationError("invalid constraints")
    x=x.astype(int)
    if any(x[k]!=v for k,v in fixed.items()) or np.any(a@x>rhs+1e-9):raise ValidationError("incumbent infeasible; repair before warm-start search")
    rng=np.random.default_rng(seed);history=[float(c@x)];free=[i for i in range(len(c)) if i not in fixed]
    for _ in range(iterations):
        if not free:break
        active=np.sort(rng.choice(free,size=min(neighborhood,len(free)),replace=False))
        base=x.copy();base[active]=0;subrhs=rhs-a@base
        r=binary_frontier([c[active]],A=a[:,active],b=subrhs,max_variables=16,max_candidates=1<<16)
        if r["frontier"]:
            candidate=base.copy();candidate[active]=r["frontier"][0]["assignment"]
            if np.any(a@candidate>rhs+1e-9):raise ValidationError("neighborhood verification failure")
            if c@candidate<c@x-1e-10:x=candidate
        history.append(float(c@x))
    return {"assignment":x.tolist(),"objective":float(c@x),"history":history,"seed":seed,"status":"feasible_heuristic","fixed":fixed}

def stochastic_binary(scenario_costs,probabilities,**kwargs):
    """Finite-scenario expected-cost binary reference; shared here-and-now decision."""
    c=np.asarray(scenario_costs,float);p=np.asarray(probabilities,float)
    if c.ndim!=2 or p.shape!=(len(c),) or not np.isfinite(c).all() or not np.isfinite(p).all() or np.any(p<0) or not np.isclose(p.sum(),1):raise ValidationError("invalid stochastic scenarios")
    r=binary_frontier([p@c],**kwargs)
    if not r["frontier"]:return {"status":"infeasible",**r}
    x=r["frontier"][0]["assignment"]
    return {"status":"optimal","assignment":x,"expected_cost":float(p@c@x),"scenario_costs":(c@x).tolist(),**r}
