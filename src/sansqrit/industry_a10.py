"""Independent bounded reference comparison for scoped industry LP/MILP models."""
from itertools import product
from importlib.resources import files
from hashlib import sha256
from time import perf_counter
import json,math,copy
import numpy as np
from scipy.optimize import linprog
from .errors import ValidationError,ResourceLimitExceeded

def enumerated_reference(p,*,max_assignments=4096):
    """Enumerate integer assignments, solve residual LP via HiGHS dual simplex.
    Pure binary problems checked without optimizer. Mixed/continuous references
    share HiGHS solver family for LP, so independence is limited.
    """
    if p.quadratic or any(not c.hard for c in p.constraints):raise ValidationError("only hard linear models supported")
    m=p.to_matrices();names=p.names;idx=[i for i,v in enumerate(m['integrality']) if v];ranges=[]
    for i in idx:
        v=p.variables[names[i]]
        if not math.isfinite(v.lb) or not math.isfinite(v.ub):raise ResourceLimitExceeded("unbounded integer variable")
        lo,hi=math.ceil(v.lb),math.floor(v.ub);ranges.append(range(lo,hi+1))
    count=math.prod(len(x) for x in ranges)
    if count>max_assignments:raise ResourceLimitExceeded("enumeration budget")
    best=None;feasible=0
    for vals in product(*ranges):
        if len(idx)==len(names):x=dict(zip(names,vals))
        else:
            bounds=list(m['bounds'])
            for i,v in zip(idx,vals):bounds[i]=(v,v)
            r=linprog(m['c'],A_ub=m['A_ub'],b_ub=m['b_ub'],A_eq=m['A_eq'],b_eq=m['b_eq'],bounds=bounds,method='highs-ds')
            if r.status==2:continue
            if r.status!=0:raise ValidationError("reference LP failed: "+r.message)
            x=dict(zip(names,r.x))
        report=p.check(x)
        if not report.feasible:continue
        feasible+=1
        if best is None or m['sign']*report.objective<m['sign']*best['objective']-1e-10:best={'objective':report.objective,'assignment':x,'violations':report.violations}
    return {'status':'optimal' if best is not None else 'infeasible','objective':None if best is None else best['objective'],'assignment':None if best is None else best['assignment'],'enumerated_assignments':count,'feasible_assignments':feasible,'reference':'integer enumeration + residual LP highs-ds' if len(idx)<len(names) else 'constraint enumeration'}

def fixture_catalog():
    return json.loads(files('sansqrit').joinpath('data/a10_industry_fixtures.json').read_text())

def benchmark_case(name,inputs,*,compare_quantum=False,seed=0):
    from .registry import REGISTRY
    from .decision.industry_models import IndustryModel
    fn=REGISTRY._resolve(name)
    if not isinstance(fn,IndustryModel):raise ValidationError("not a scoped LP/MILP IndustryModel")
    t=perf_counter();p,decode=fn.builder(inputs);build=perf_counter()-t
    t=perf_counter();reference=enumerated_reference(p);reference_time=perf_counter()-t
    t=perf_counter();r=REGISTRY.run(name,**inputs);elapsed=perf_counter()-t
    if reference['status']!='optimal':raise ValidationError("fixture has no feasible reference")
    if not r.feasible or not np.isclose(r.objective,reference['objective'],atol=1e-7,rtol=1e-7):raise ValidationError("reference mismatch")
    quantum={'status':'not_requested'}
    if compare_quantum:
        from .errors import ExecutionModeError,FeatureNotAvailableError
        try:
            t=perf_counter();q=REGISTRY.run(name,compare_quantum=True,seed=seed,**inputs)
            quantum={'status':'executed','elapsed_seconds':perf_counter()-t,'comparison':q.quantum,'original_objective':q.objective}
        except (ExecutionModeError,FeatureNotAvailableError,ResourceLimitExceeded) as e:quantum={'status':'unsupported','reason':str(e)}
    payload=json.dumps(inputs,sort_keys=True,separators=(',',':'))
    return {'name':name,'input_digest':sha256(payload.encode()).hexdigest(),'inputs':copy.deepcopy(inputs),'model_build_seconds':build,'end_to_end_seconds':elapsed,'reference_seconds':reference_time,'objective':r.objective,'reference_objective':reference['objective'],'reference_method':reference['reference'],'enumerated_assignments':reference['enumerated_assignments'],'variables':p.n_variables,'constraints':len(p.constraints),'verified':bool(r.feasible and r.passport.verified),'quantum':quantum,'scope':'synthetic scoped mathematical model, not domain dataset or hardware validation'}

def benchmark_catalog(*,compare_quantum=False,seed=0,names=None):
    fixtures=fixture_catalog();names=list(fixtures) if names is None else names
    rows=[]
    for name in names:
        f=fixtures[name];r=benchmark_case(name,f['inputs'],compare_quantum=compare_quantum,seed=seed);r['id']=f['id'];rows.append(r)
    return rows
