"""Seeded out-of-fixture objective perturbation comparisons.
Synthetic variations are not real client or public held-out datasets.
"""
from __future__ import annotations
import time,math
import numpy as np
from .industry_a10 import fixture_catalog,enumerated_reference
from .industry_a13 import compare_binary
from .problem.ir import ProblemIR
from .errors import SansqritError,ValidationError,ResourceLimitExceeded
from .solvers.highs import solve_highs

def benchmark_variants(name,*,seeds=(103,207,419),max_assignments=4096,max_qubo_bits=14,hourly_cost=None):
    from .registry import REGISTRY
    from .decision.industry_models import IndustryModel
    seeds=tuple(seeds)
    if not 2<=len(seeds)<=8 or any(type(s)!=int or s<0 for s in seeds) or len(set(seeds))!=len(seeds) or not 1<=max_assignments<=16384 or not 1<=max_qubo_bits<=16:raise ValidationError("variant benchmark limits")
    if hourly_cost is not None and (not math.isfinite(hourly_cost) or hourly_cost<0):raise ValidationError("invalid modeled rate")
    f=fixture_catalog()[name];fn=REGISTRY._resolve(name)
    if not isinstance(fn,IndustryModel):raise ValidationError("scoped industry model required")
    rows=[]
    for seed in seeds:
        t=time.perf_counter();original,_=fn.builder(f["inputs"]);p=ProblemIR.from_dict(original.to_dict())
        if not p.is_linear():raise ValidationError("linear model required")
        rng=np.random.default_rng(seed);scales={k:float(v) for k,v in zip(sorted(p.linear),rng.uniform(.9,1.1,len(p.linear)))}
        p.set_objective({k:v*scales[k] for k,v in p.linear.items()},constant=p.constant)
        build=time.perf_counter()-t
        t=time.perf_counter()
        try:ref=enumerated_reference(p,max_assignments=max_assignments)
        except ResourceLimitExceeded as exc:
            rows.append({"seed":seed,"status":"unsupported","reason":str(exc)});continue
        ref_sec=time.perf_counter()-t
        t=time.perf_counter();r=solve_highs(p);solve=time.perf_counter()-t
        if ref["status"]!="optimal" or r.status!="optimal" or not p.check(r.x).feasible or not np.isclose(r.objective,ref["objective"],atol=1e-7,rtol=1e-7):raise ValidationError("variant reference disagreement")
        q=None;qt=time.perf_counter()
        try:
            q=compare_binary(p,max_bits=max_qubo_bits)
        except (SansqritError,ValueError) as exc:q={"status":"unsupported_or_failed","reason":str(exc)}
        qsec=time.perf_counter()-qt
        rows.append({"seed":seed,"status":"verified","objective":r.objective,"reference_objective":ref["objective"],"absolute_gap":abs(r.objective-ref["objective"]),"constraint_violations":p.check(r.x).violations,"variables":p.n_variables,"constraints":len(p.constraints),"scales":scales,"build_seconds":build,"milp_seconds":solve,"end_to_end_classical_seconds":build+solve,"reference_seconds":ref_sec,"qubo_comparison_seconds_including_validation":qsec,"qubo":q,"modeled_classical_cost":None if hourly_cost is None else (build+solve)*hourly_cost/3600})
    good=[r for r in rows if r["status"]=="verified"]
    v=[r["end_to_end_classical_seconds"] for r in good]
    return {"id":f["id"],"name":name,"variants":rows,"verified_cases":len(good),"exact_qubo_cases":sum(bool(r["qubo"].get("exact_verified")) for r in good),"median_classical_seconds":float(np.median(v)) if v else None,"classical_seconds_range":[min(v),max(v)] if v else None,"rate_per_hour":hourly_cost,"scope":"seeded synthetic objective perturbations on fixed scoped constraints; observed timing range, not statistical real-world uncertainty, no QPU or monetary advantage"}
