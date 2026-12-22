"""Certified small binary QUBO conversion and original-constraint comparator."""
from __future__ import annotations
from fractions import Fraction
from math import lcm,isfinite
from .errors import ValidationError,ResourceLimitExceeded,FeatureNotAvailableError
from .problem.ir import ProblemIR
from .industry_a10 import fixture_catalog,enumerated_reference

def normalized_binary(problem,*,max_bits=16,max_scale=10000,max_coeff=100000):
    """Integerize exact decimal rational rows, remove universally satisfied rows.
    Refuse mixed/continuous, soft constraints, approximated scaling and oversized QUBOs.
    """
    if not isinstance(problem,ProblemIR) or not 1<=problem.n_variables<=max_bits<=20:raise ResourceLimitExceeded("binary model size")
    if not problem.is_binary() or any(not c.hard for c in problem.constraints):raise FeatureNotAvailableError("hard binary variables required")
    p=ProblemIR.from_dict(problem.to_dict());p.constraints=[];n=p.n_variables;removed=0;scale_report=[]
    def rational(v):
        f=Fraction(str(v))
        if f.denominator>max_scale:raise FeatureNotAvailableError("constraint decimal scale exceeds exact budget")
        return f
    for i,c in enumerate(problem.constraints):
        vals={k:rational(v) for k,v in c.coeffs.items() if v};rhs=rational(c.rhs)
        scale=lcm(rhs.denominator,*(v.denominator for v in vals.values()))
        if scale>max_scale:raise ResourceLimitExceeded("row scale budget")
        a={k:int(v*scale) for k,v in vals.items()};b=int(rhs*scale)
        if max([abs(b),*(abs(v) for v in a.values())])>max_coeff:raise ResourceLimitExceeded("row coefficient budget")
        lo=sum(min(0,v) for v in a.values());hi=sum(max(0,v) for v in a.values())
        if c.sense=="<=" and hi<=b or c.sense==">=" and lo>=b or c.sense=="==" and lo==hi==b:
            removed+=1;continue
        if c.sense=="<=" and lo>b or c.sense==">=" and hi<b or c.sense=="==" and not lo<=b<=hi:raise ValidationError("row infeasible in binary domain")
        if c.sense!="==":n+=(b-lo if c.sense=="<=" else hi-b).bit_length()
        if n>max_bits:raise ResourceLimitExceeded("QUBO including slack exceeds bit budget")
        # names generated independently of original user-supplied constraints.
        name=f"a13_{i}"
        if any(k.startswith("_slack_"+name+"_") for k in p.names):raise ValidationError("reserved slack variable collision")
        p.add_constraint(name,a,c.sense,b)
        scale_report.append({"row":c.name,"scale":scale})
    return p,{"bits":n,"removed_redundant_rows":removed,"scales":scale_report}

def compare_binary(problem,*,max_bits=16,qaoa=False,seed=0,shots=256):
    from time import perf_counter
    from .solvers.highs import solve_highs
    from .solvers.qubo_solvers import solve_qubo_qaoa
    import numpy as np
    p,report=normalized_binary(problem,max_bits=max_bits)
    t=perf_counter();q=p.to_qubo();bits,energy=q.brute_force(max_vars=max_bits);elapsed=perf_counter()-t
    ref=enumerated_reference(problem,max_assignments=1<<max_bits)
    observed=problem.check(q.decode(bits))
    match=ref["status"]=="optimal" and observed.feasible and np.isclose(observed.objective,ref["objective"],atol=1e-7,rtol=1e-7)
    if not match:raise ValidationError("exact QUBO differs from original reference")
    t=perf_counter();milp=solve_highs(problem);milp_time=perf_counter()-t
    if not milp.ok or not problem.check(milp.x).feasible or not np.isclose(milp.objective,observed.objective):raise ValidationError("classical solver disagreement")
    output={**report,"qubo_energy":energy,"qubo_objective":observed.objective,"milp_objective":milp.objective,"enumeration_objective":ref["objective"],"exact_verified":True,"qubo_seconds":elapsed,"milp_seconds":milp_time,"qaoa":{"status":"not_requested"},"scope":"synthetic small binary comparison; no hardware or advantage claim"}
    if qaoa:
        if q.n>10:output["qaoa"]={"status":"unsupported","reason":"QAOA limited to 10 bits"}
        else:
            if type(shots)!=int or not 1<=shots<=4096:raise ValidationError("shot budget")
            r=solve_qubo_qaoa(q,p=1,shots=shots,restarts=1,seed=seed,max_qubits=10)
            check=problem.check(q.decode([r.x[k] for k in q.names]))
            output["qaoa"]={"status":"executed","feasible":check.feasible,"objective":check.objective if check.feasible else None,"violations":check.violations,"shots":shots,"seed":seed,"runtime_seconds":r.runtime}
    return output

def compare_fixture(name,**options):
    from .registry import REGISTRY
    from .decision.industry_models import IndustryModel
    f=fixture_catalog()[name];fn=REGISTRY._resolve(name)
    if not isinstance(fn,IndustryModel):raise FeatureNotAvailableError("not an IndustryModel")
    p,_=fn.builder(f["inputs"])
    return {"id":f["id"],"name":name,**compare_binary(p,**options)}
