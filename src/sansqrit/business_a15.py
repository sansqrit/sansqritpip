"""Verified feasibility explanations, binary repair and explicit cost comparisons."""
from __future__ import annotations
import math,time
import numpy as np
from scipy.optimize import linprog
from .problem.ir import ProblemIR
from .solvers.highs import solve_highs
from .errors import ValidationError,ResourceLimitExceeded,FeatureNotAvailableError

def _hard_linear(p,limit=200):
    if not isinstance(p,ProblemIR) or not p.is_linear() or any(not c.hard for c in p.constraints):raise FeatureNotAvailableError("hard linear ProblemIR required")
    if not 1<=p.n_variables<=limit or len(p.constraints)>4*limit:raise ResourceLimitExceeded("problem analysis size")
    return ProblemIR.from_dict(p.to_dict())

def infeasibility_certificate(problem,*,tol=1e-8):
    """Farkas witness for the LP relaxation including variable bounds.
    A.T @ y=0, y>=0, b.T @ y<0 for A x<=b, verified numerically.
    Refuses integer-only infeasibility as no such LP witness exists.
    """
    if not isinstance(tol,(float,int)) or not math.isfinite(tol) or tol<=0:raise ValidationError("invalid certificate tolerance")
    p=_hard_linear(problem);n=p.n_variables;idx={x:i for i,x in enumerate(p.names)}
    A=[];b=[];labels=[]
    def add(row,rhs,label):
        A.append(row);b.append(rhs);labels.append(label)
    for c in p.constraints:
        a=np.zeros(n)
        for k,v in c.coeffs.items():a[idx[k]]=v
        if c.sense in ("<=","=="):add(a,c.rhs,c.name+":upper")
        if c.sense in (">=","=="):add(-a,-c.rhs,c.name+":lower")
    for k,v in p.variables.items():
        a=np.zeros(n);a[idx[k]]=1
        if math.isfinite(v.ub):add(a,v.ub,k+":bound_upper")
        if math.isfinite(v.lb):add(-a,-v.lb,k+":bound_lower")
    if not A:return {"certified":False,"reason":"no inequalities"}
    A=np.array(A);b=np.array(b)
    if not np.isfinite(A).all() or not np.isfinite(b).all():raise ValidationError("nonfinite constraint")
    # Normalized certificate; min b^T y over simplex and A^T y=0.
    r=linprog(b,A_eq=np.vstack([A.T,np.ones(len(b))]),b_eq=np.r_[np.zeros(n),1.],bounds=(0,None),method="highs")
    if not r.success:return {"certified":False,"reason":"no normalized Farkas witness"}
    y=np.asarray(r.x);residual=float(np.max(abs(A.T@y)));rhs=float(b@y)
    ok=bool(y.min()>=-tol and residual<=tol and rhs<-tol and abs(y.sum()-1)<=tol)
    return {"certified":ok,"multipliers":[{"row":label,"weight":float(v)} for label,v in zip(labels,y) if v>0.],"weighted_rhs":rhs,"residual_inf":residual,"tolerance":tol,"scope":"numerically verified LP-relaxation Farkas witness; no integer-only contradiction certificate"}

def conflict_rows(problem,*,max_checks=100,time_limit=10):
    """Deletion-minimal infeasible set of named hard rows, with original bounds.
    Uses MILP oracle for integer models; returns inconclusive on nondecisive status.
    """
    if type(max_checks)!=int or max_checks<1 or not math.isfinite(time_limit) or time_limit<=0:raise ValidationError("invalid conflict budget")
    p=_hard_linear(problem);p.set_objective({});start=time.monotonic();checks=0
    def status():
        nonlocal checks
        left=time_limit-(time.monotonic()-start)
        if checks>=max_checks or left<=0:raise ResourceLimitExceeded("conflict search budget")
        checks+=1;return solve_highs(p,time_limit=left).status
    s=status()
    if s!="infeasible":return {"status":s,"conflict":[],"minimal":False,"checks":checks}
    original=p.constraints.copy()
    for c in original:
        before=p.constraints.copy();p.constraints=[x for x in before if x is not c]
        s=status()
        if s=="infeasible":continue
        p.constraints=before
        if s!="optimal":return {"status":"inconclusive","conflict":[x.name for x in p.constraints],"minimal":False,"checks":checks}
    return {"status":"infeasible","conflict":[x.name for x in p.constraints],"minimal":True,"checks":checks,"scope":"deletion minimal, not minimum-cardinality; bounds remain fixed"}

def repair_binary(problem,proposed,*,pins=None,time_limit=10):
    """Find minimum Hamming distance feasible binary solution, then optimize
    the original objective at that fixed distance. No overriding hard constraints.
    """
    if not math.isfinite(time_limit) or time_limit<=0:raise ValidationError("invalid repair deadline")
    p=_hard_linear(problem)
    if not p.is_binary() or set(proposed)!=set(p.names) or any(v not in (0,1) for v in proposed.values()):raise ValidationError("complete binary assignment required")
    pins=dict(pins or {})
    if set(pins)-set(p.names) or any(v not in (0,1) for v in pins.values()):raise ValidationError("invalid pins")
    existing={c.name for c in p.constraints}
    def unique(prefix):
        j=0
        while f"{prefix}{j}" in existing:j+=1
        name=f"{prefix}{j}";existing.add(name);return name
    for k,v in pins.items():p.add_constraint(unique("_pin_"),{k:1},"==",v)
    original=problem.check(proposed);coeff={k:1-2*int(v) for k,v in proposed.items()};const=sum(proposed.values())
    p.sense="min";p.set_objective(coeff,constant=const)
    start=time.monotonic();r=solve_highs(p,time_limit=time_limit,mip_rel_gap=0)
    if r.status!="optimal":return {"status":r.status,"solution":None,"minimum_distance_proven":False}
    distance=int(round(r.objective));p.add_constraint(unique("_distance_"),coeff,"==",distance-const)
    p.sense=problem.sense;p.set_objective(problem.linear,constant=problem.constant)
    remain=time_limit-(time.monotonic()-start)
    if remain<=0:raise ResourceLimitExceeded("repair tie-break deadline")
    s=solve_highs(p,time_limit=remain,mip_rel_gap=0)
    if s.status!="optimal":return {"status":s.status,"solution":None,"minimum_distance_proven":True,"distance":distance}
    chk=problem.check(s.x)
    if not chk.feasible or any(round(s.x[k])!=v for k,v in pins.items()) or sum(round(s.x[k])!=v for k,v in proposed.items())!=distance:raise ValidationError("repair solution verification failed")
    return {"status":"optimal","solution":s.x,"distance":distance,"minimum_distance_proven":True,"pre_feasible":original.feasible,"post_feasible":chk.feasible,"original_objective":chk.objective,"pinned":pins}

def cost_comparison(*,incumbent_unit_cost,candidate_unit_cost,volume,implementation_cost,annual_maintenance,annual_compute,years):
    """Undiscounted explicit total cost comparison; not a realized value or investment recommendation."""
    vals=(incumbent_unit_cost,candidate_unit_cost,volume,implementation_cost,annual_maintenance,annual_compute)
    if any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in vals) or type(years)!=int or not 1<=years<=30:raise ValidationError("nonnegative finite cost inputs and 1..30 years")
    base=years*volume*incumbent_unit_cost;candidate=implementation_cost+years*(volume*candidate_unit_cost+annual_maintenance+annual_compute)
    annual=volume*(incumbent_unit_cost-candidate_unit_cost)-annual_maintenance-annual_compute
    return {"incumbent_total":base,"candidate_total":candidate,"net_difference":base-candidate,"candidate_cost_break_even_years":implementation_cost/annual if annual>0 else None,"years":years,"scope":"caller-supplied forecast; undiscounted, taxes and financing excluded; no realized value"}
