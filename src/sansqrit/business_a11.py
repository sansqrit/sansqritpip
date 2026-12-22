"""Bounded conflict diagnosis and frozen-decision rolling optimization."""
from __future__ import annotations
import time,hashlib
from .problem.ir import ProblemIR
from .solvers.highs import solve_highs
from .errors import ValidationError,ResourceLimitExceeded

def _digest(p):return hashlib.sha256(p.to_json().encode()).hexdigest()

def minimal_conflict(problem,*,max_calls=64,time_limit=5.0):
    """Deletion-filter irreducible set of hard constraints against fixed domains.

    This is a solver-backed diagnosis, not a Farkas certificate or minimum-cardinality
    IIS. The domain/bounds remain active for each subproblem. Unknown solver status
    yields unknown, never an unjustified infeasibility conclusion.
    """
    if not isinstance(problem,ProblemIR) or not 1<=problem.n_variables<=1000 or len(problem.constraints)>max_calls-2 or not 1<=max_calls<=256 or not 0<time_limit<=60:
        raise ResourceLimitExceeded("conflict search limits")
    hard=[i for i,c in enumerate(problem.constraints) if c.hard];calls=[]
    def check(indices):
        if len(calls)>=max_calls:raise ResourceLimitExceeded("conflict solver call budget")
        p=ProblemIR.from_dict(problem.to_dict());p.constraints=[p.constraints[i] for i in indices];p.set_objective({})
        r=solve_highs(p,time_limit=time_limit)
        status=r.status
        if status in ("optimal","feasible") and not p.check(r.x).feasible:status="unknown"
        calls.append({"indices":list(indices),"status":status,"seconds":r.runtime})
        return status
    status=check(hard)
    if status!="infeasible":return {"status":"feasible" if status in ("optimal","feasible") else "unknown","calls":calls,"fingerprint":_digest(problem)}
    retained=hard[:]
    for idx in hard:
        subset=[j for j in retained if j!=idx];st=check(subset)
        if st=="infeasible":retained=subset
        elif st not in ("optimal","feasible"):
            return {"status":"infeasible_conflict_unverified","retained":retained,"calls":calls,"fingerprint":_digest(problem)}
    return {"status":"infeasible","irreducible_with_fixed_domains":True,"constraints":[{"index":i,"name":problem.constraints[i].name} for i in retained],"domains_always_active":True,"calls":calls,"fingerprint":_digest(problem)}

def rolling_solve(problem,previous,*,frozen=(),time_limit=10.0):
    """Optimize changed linear problem with previously committed decisions frozen.
    No claim of solver-native warm-start; previous values are audited, not reused blindly.
    """
    if not isinstance(problem,ProblemIR) or not problem.is_linear() or not 0<time_limit<=60 or not 1<=problem.n_variables<=10000:raise ValidationError("bounded linear problem required")
    from math import isfinite
    frozen=tuple(frozen)
    if len(set(frozen))!=len(frozen) or any(k not in previous or k not in problem.variables for k in frozen):raise ValidationError("frozen decision missing or duplicate")
    p=ProblemIR.from_dict(problem.to_dict())
    for i,k in enumerate(frozen):
        value=float(previous[k])
        if not isfinite(value):raise ValidationError("invalid frozen value")
        p.add_constraint(f"__frozen_{i}",{k:1},"==",value)
    r=solve_highs(p,time_limit=time_limit)
    out={"status":r.status,"frozen":{k:float(previous[k]) for k in frozen},"fingerprint":_digest(problem),"seconds":r.runtime,"method":"reoptimization with fixed constraints, not solver-native warm start"}
    if r.status in ("optimal","feasible"):
        if not p.check(r.x).feasible or not problem.check(r.x).feasible:raise ValidationError("rolling plan failed constraint verification")
        out.update(solution=r.x,objective=problem.objective_value(r.x),frozen_verified=True,changed=[k for k in previous if k in r.x and abs(float(previous[k])-r.x[k])>1e-6])
    return out
