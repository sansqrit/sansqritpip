"""Verified bounded large-neighborhood and rolling-horizon binary optimization."""
from __future__ import annotations
from itertools import combinations
import math,time
from .errors import ValidationError,ResourceLimitExceeded
from .problem.ir import ProblemIR
from .solvers.highs import solve_highs
from .business_a15 import repair_binary

def neighborhood(problem,initial,*,block_size=4,rounds=4,max_neighborhoods=128,time_limit=10.):
    if not isinstance(problem,ProblemIR) or not problem.is_binary() or problem.quadratic or any(not c.hard for c in problem.constraints) or not 1<=len(problem.names)<=64 or not problem.check(initial).feasible or type(block_size)!=int or not 1<=block_size<=len(problem.names) or type(rounds)!=int or not 1<=rounds<=32 or not 1<=max_neighborhoods<=1000 or not math.isfinite(time_limit) or time_limit<=0:raise ValidationError("bounded feasible hard-linear binary problem required")
    current={k:int(round(initial[k])) for k in problem.names};sense=1 if problem.sense=="min" else -1
    start=time.monotonic();trace=[];tested=0
    # Deterministic contiguous blocks and rotated offsets, not exhaustive neighborhoods.
    for r in range(rounds):
        improved=False
        offset=r%block_size;names=problem.names[offset:]+problem.names[:offset]
        for k in range(0,len(names),block_size):
            if tested>=max_neighborhoods or time.monotonic()-start>=time_limit:break
            free=set(names[k:k+block_size]);p=ProblemIR.from_dict(problem.to_dict())
            existing={x.name for x in p.constraints}
            for j,name in enumerate(problem.names):
                if name not in free:
                    tag=f"_lns_pin_{j}"
                    while tag in existing:tag+="_"
                    p.add_constraint(tag,{name:1},"==",current[name]);existing.add(tag)
            result=solve_highs(p,time_limit=max(.001,time_limit-(time.monotonic()-start)),mip_rel_gap=0);tested+=1
            if result.status!="optimal":continue
            chk=problem.check(result.x)
            if not chk.feasible:raise ValidationError("neighborhood infeasible output")
            prev=problem.objective_value(current)
            if sense*(chk.objective-prev)<-1e-9:
                current={k:int(round(result.x[k])) for k in problem.names};improved=True
                trace.append({"round":r,"free":sorted(free),"before":prev,"after":chk.objective})
        if not improved and r>=block_size:break
    return {"solution":current,"objective":problem.objective_value(current),"verified":problem.check(current).feasible,"trace":trace,"neighborhoods":tested,"seconds":time.monotonic()-start,"scope":"local block reoptimization; no global optimality claim"}

def rolling_reoptimize(problems,*,initial=None,block_size=4,rounds=4):
    """Same-domain successive binary models, repair previous decisions if
    constraints changed, warm assignment followed by local reoptimization.
    No claim of solver-native warm-start or recourse.
    """
    if not isinstance(problems,(list,tuple)) or not 1<=len(problems)<=32:raise ValidationError("rolling model count")
    records=[];last=initial
    for p in problems:
        if last is not None and set(last)!=set(p.names):raise ValidationError("rolling domains mismatch")
        start=time.perf_counter();baseline=solve_highs(p,mip_rel_gap=0);baseline_sec=time.perf_counter()-start
        if baseline.status!="optimal":raise ValidationError("reference baseline not optimal")
        if last is None:last={k:int(round(v)) for k,v in baseline.x.items()}
        if not p.check(last).feasible:
            rep=repair_binary(p,last)
            if rep["status"]!="optimal":raise ValidationError("repair could not prove feasibility")
            last={k:int(round(v)) for k,v in rep["solution"].items()}
        row=neighborhood(p,last,block_size=min(block_size,len(p.names)),rounds=rounds)
        row.update({"baseline":baseline.objective,"baseline_seconds":baseline_sec,"absolute_gap":abs(baseline.objective-row["objective"]),"changed":sum(row["solution"][k]!=last[k] for k in p.names)})
        last=row["solution"];records.append(row)
    return records
