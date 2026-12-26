"""Scoped industry LP/MILP functions with native input schemas and verified results.

These are classical decision-support models, not validated quantum advantage or
industry-specific production certification. Every solver result is checked against
the generated constraints and objective.
"""
from __future__ import annotations
import numpy as np
import math
from ..errors import ValidationError, ResourceLimitExceeded, InfeasibleProblemError, ExecutionModeError
from ..contracts import ExecutionMode
from ..problem.ir import ProblemIR
from ..preflight import estimate_problem_resources
from ..registry import DecisionFunction,register
from ..solvers.highs import solve_highs
from ._common import assemble,make_plan,manifest,spec
from .optimization import _problem_checks

def vec(x,n=None,nonnegative=True):
    a=np.asarray(x,dtype=float)
    if a.ndim!=1 or not a.size or a.size>300 or (n is not None and len(a)!=n) or not np.isfinite(a).all() or (nonnegative and (a<0).any()):raise ValidationError("invalid vector")
    return a

def mat(x,cols=None,nonnegative=True):
    a=np.asarray(x,dtype=float)
    if a.ndim!=2 or min(a.shape)<1 or a.size>20000 or (cols is not None and a.shape[1]!=cols) or not np.isfinite(a).all() or (nonnegative and (a<0).any()):raise ValidationError("invalid matrix")
    return a

def problem(c,*,ub=(),rhs=(),eq=(),erhs=(),bounds=None,integer=None,sense="min"):
    n=len(c)
    if n>1000 or (len(ub)+len(eq))*n>2_000_000:raise ResourceLimitExceeded("industry model size exceeds budget")
    return ProblemIR.from_arrays(c,A_ub=list(ub) or None,b_ub=list(rhs) or None,A_eq=list(eq) or None,b_eq=list(erhs) or None,
          bounds=bounds,integrality=integer,sense=sense,names=[f"x{i}" for i in range(n)])

def selection(d):
    v=vec(d["values"],nonnegative=False);w=mat(d["resource_use"],len(v));caps=vec(d["capacities"],len(w))
    return problem(v,ub=w,rhs=caps,bounds=[(0,1)]*len(v),integer=[1]*len(v),sense="max"),lambda x:{"selected":[i for i,a in enumerate(x) if a>.5],"resource_used":(w@x).tolist()}

def assignment(d):
    cost=mat(d["costs"]);n,m=cost.shape
    if n*m>1000:raise ResourceLimitExceeded("assignment too large")
    demand=vec(d["task_load"],m);cap=vec(d["worker_capacity"],n)
    allowed=np.asarray(d.get("allowed",np.ones_like(cost)),float)
    if allowed.shape!=cost.shape or not np.isin(allowed,[0,1]).all():raise ValidationError("allowed mask must be binary")
    eq=np.zeros((m,n*m));ub=np.zeros((n,n*m))
    for j in range(m):eq[j,j::m]=1
    for i in range(n):ub[i,i*m:(i+1)*m]=demand
    return problem(cost.ravel(),ub=ub,rhs=cap,eq=eq,erhs=np.ones(m),bounds=[(0,float(a)) for a in allowed.ravel()],integer=[1]*(n*m)),lambda x:{"assignment":x.reshape(n,m).round().astype(int).tolist(),"worker_load":(x.reshape(n,m)@demand).tolist()}

def blend(d):
    cost=vec(d["costs"]);n=len(cost);q=mat(d["quality"],n);lo=vec(d["quality_min"],len(q),False);hi=vec(d["quality_max"],len(q),False)
    total=float(d["total"]);caps=vec(d["available"],n)
    if not np.isfinite(total) or total<=0 or (lo>hi).any():raise ValidationError("invalid blend bounds")
    return problem(cost,ub=np.vstack([q,-q]),rhs=np.r_[hi*total,-lo*total],eq=[np.ones(n)],erhs=[total],bounds=[(0,float(x)) for x in caps]),lambda x:{"quantities":x.tolist(),"quality":(q@x/total).tolist(),"total":float(x.sum())}

def coverage(d):
    a=mat(d["coverage"]);n,m=a.shape
    if not np.isin(a,[0,1]).all() or n+m>1000:raise ValidationError("binary coverage matrix required")
    cost=vec(d["costs"],m);weights=vec(d["weights"],n)
    budget=float(d["budget"])
    if not np.isfinite(budget) or budget<0:raise ValidationError("invalid budget")
    # y_i <= sum_j a_ij x_j
    ub=np.vstack([np.c_[ -a,np.eye(n)], np.r_[cost,np.zeros(n)]])
    return problem(np.r_[np.zeros(m),weights],ub=ub,rhs=np.r_[np.zeros(n),budget],bounds=[(0,1)]*(m+n),integer=[1]*(m+n),sense="max"),lambda x:{"selected_sites":[i for i,v in enumerate(x[:m]) if v>.5],"covered":[i for i,v in enumerate(a@x[:m]) if v>.5],"cost":float(cost@x[:m])}

def lot(d):
    demand=vec(d["demand"]);n=len(demand);unit=vec(d["unit_cost"],n);hold=vec(d["holding_cost"],n);cap=vec(d["capacity"],n);setup=vec(d["setup_cost"],n)
    initial=float(d.get("initial_inventory",0))
    if initial<0 or not np.isfinite(initial):raise ValidationError("invalid initial inventory")
    eq=np.zeros((n,3*n));ub=np.zeros((n,3*n))
    for t in range(n):
        eq[t,t]=1;eq[t,n+t]=-1
        if t:eq[t,n+t-1]=1
        ub[t,t]=1;ub[t,2*n+t]=-cap[t]
    rhs=demand.copy();rhs[0]-=initial
    return problem(np.r_[unit,hold,setup],ub=ub,rhs=np.zeros(n),eq=eq,erhs=rhs,bounds=[(0,float(v)) for v in cap]+[(0,None)]*n+[(0,1)]*n,integer=[0]*(2*n)+[1]*n),lambda x:{"production":x[:n].tolist(),"inventory":x[n:2*n].tolist(),"setup":x[2*n:].round().astype(int).tolist()}

def storage(d):
    prices=vec(d["prices"],nonnegative=False);n=len(prices);cap=float(d["capacity"]);power=float(d["power_limit"]);initial=float(d["initial_energy"]);eff=float(d.get("efficiency",1.))
    if not np.isfinite([cap,power,initial,eff]).all() or cap<=0 or power<=0 or not 0<=initial<=cap or not 0<eff<=1:raise ValidationError("invalid battery limits")
    # binary charge/discharge mode avoids simultaneous charge and discharge
    eq=np.zeros((n+1,4*n));ub=np.zeros((2*n,4*n));rhs=np.zeros(n+1);rhs[0]=-initial;rhs[-1]=initial
    for t in range(n):
        eq[t,t]=eff;eq[t,n+t]=-1/eff;eq[t,2*n+t]=-1
        if t:eq[t,2*n+t-1]=1
        ub[2*t,t]=1;ub[2*t,3*n+t]=-power
        ub[2*t+1,n+t]=1;ub[2*t+1,3*n+t]=power
    eq[-1,3*n-1]=1
    return problem(np.r_[-prices,prices,np.zeros(2*n)],ub=ub,rhs=np.tile([0,power],n),eq=eq,erhs=rhs,bounds=[(0,power)]*(2*n)+[(0,cap)]*n+[(0,1)]*n,integer=[0]*(3*n)+[1]*n,sense="max"),lambda x:{"charge":x[:n].tolist(),"discharge":x[n:2*n].tolist(),"energy":x[2*n:3*n].tolist()}

def coloring(d):
    n=int(d["vertices"]);k=int(d["channels"]);edges=d["interference_edges"];values=mat(d["channel_values"],k)
    if n<1 or k<1 or n*k>1000 or len(values)!=n:raise ValidationError("invalid graph dimensions")
    if len(edges)*k*n*k>2_000_000:raise ResourceLimitExceeded("interference graph too large")
    eq=np.zeros((n,n*k));ub=[]
    for i in range(n):eq[i,i*k:(i+1)*k]=1
    for a,b in edges:
        if not 0<=a<n or not 0<=b<n or a==b:raise ValidationError("invalid interference edge")
        for j in range(k):
            row=np.zeros(n*k);row[a*k+j]=row[b*k+j]=1;ub.append(row)
    return problem(values.ravel(),ub=ub,rhs=np.ones(len(ub)),eq=eq,erhs=np.ones(n),bounds=[(0,1)]*(n*k),integer=[1]*(n*k),sense="max"),lambda x:{"channels":np.argmax(x.reshape(n,k),axis=1).tolist()}

MODELS=[
("retail.assortment_optimization","IND-071","Select products by value and resource-capacity constraints",selection,["values","resource_use","capacities"]),
("retail.shelf_allocation","IND-074","Select product displays under shelf and budget constraints",selection,["values","resource_use","capacities"]),
("climate.emissions_abatement_portfolio","IND-106","Select abatement measures under resource constraints",selection,["values","resource_use","capacities"]),
("manufacturing.robot_task_assignment","IND-062","Assign robot tasks subject to workload and eligibility",assignment,["costs","task_load","worker_capacity","allowed"]),
("retail.fulfillment_assignment","IND-075","Assign orders to fulfillment nodes with capacity and eligibility",assignment,["costs","task_load","worker_capacity","allowed"]),
("technology.cloud_workload_placement","IND-107","Assign workloads to hosts with one capacity dimension and eligibility",assignment,["costs","task_load","worker_capacity","allowed"]),
("energy.refinery_blending","IND-048","Cost-minimal linear blend with quality intervals",blend,["costs","quality","quality_min","quality_max","total","available"]),
("agriculture.food_formulation","IND-089","Cost-minimal ingredient mix with nutrition constraints",blend,["costs","quality","quality_min","quality_max","total","available"]),
("public.emergency_resource_placement","IND-092","Budget-constrained weighted response coverage",coverage,["coverage","costs","weights","budget"]),
("construction.facility_allocation","IND-098","Budget-constrained facility coverage",coverage,["coverage","costs","weights","budget"]),
("climate.environmental_sensor_placement","IND-105","Budget-constrained weighted sensor coverage",coverage,["coverage","costs","weights","budget"]),
("manufacturing.production_lot_sizing","IND-061","Capacity, inventory, setup and production cost model",lot,["demand","unit_cost","holding_cost","capacity","setup_cost","initial_inventory"]),
("energy.storage_dispatch","IND-040","Finite-horizon storage arbitrage with terminal state and efficiency",storage,["prices","capacity","power_limit","initial_energy","efficiency"]),
("telecom.spectrum_assignment","IND-076","Assign interference-compatible channels maximizing weighted throughput",coloring,["vertices","channels","interference_edges","channel_values"]),
]

class IndustryModel(DecisionFunction):
    def __init__(self,name,rid,summary,builder,fields):
        self.builder=builder
        self.manifest=manifest(name,summary,summary,domain=name.split(".")[0],
           inputs=[spec(k,"list[str] | list[int]" if k=="product_group" else "number or array",required=k not in {"allowed","initial_inventory","efficiency"}) for k in fields],
           outputs=["decision","objective","verification"],solvers=["highs"],register_ids=[rid],keywords=name.replace(".","_").split("_"),
           example=f'sq.describe("{name}")',limitations="Simplified deterministic LP/MILP; optional QAOA reference only for small bounded integer-coefficient binary models; not production-certified",modes=(ExecutionMode.CLASSICAL,))
    def validate(self,inputs):
        p,decode=self.builder(inputs)
        return {"problem":p,"decode":decode}
    def takes_time_limit(self,options):
        return not options.get("compare_quantum")
    def plan(self,inputs,request):
        p=inputs["problem"];resources=estimate_problem_resources(p);path=None
        if request.compare_quantum:
            if request.time_limit is not None:raise ExecutionModeError("QAOA reference cannot enforce a global wall time")
            if not p.is_binary():raise ExecutionModeError("QAOA comparator requires all binary variables")
            # Count slack qubits before allocating dense QUBO.
            n=p.n_variables
            for c in p.constraints:
                if any(abs(x-round(x))>1e-9 for x in [*c.coeffs.values(),c.rhs]):raise ExecutionModeError("QAOA comparator requires integer constraint coefficients")
                if c.sense!="==":
                    sign=1 if c.sense=="<=" else -1
                    span=sign*c.rhs-sum(min(0,sign*v) for v in c.coeffs.values())
                    if span<0:raise ValidationError("binary row infeasible")
                    n+=int(span).bit_length()
                if n>10:raise ResourceLimitExceeded("industry QAOA comparison limited to ten qubits including slack")
            if n>10:raise ResourceLimitExceeded("industry QAOA comparison limited to ten qubits including slack")
            q=p.to_qubo();inputs["qubo"]=q;resources.qubits=q.n;resources.memory_bytes+=256*(1<<q.n)+32*q.n*q.n;resources.exact=False
            path="QAOA statevector and exact QUBO enumeration; verify original constraints"
        return make_plan(self.manifest,request,solver="highs",baseline=None,resources=resources,reasons=["deterministic classical LP/MILP; domain-scoped constraints"],quantum_path=path)
    def execute(self,inputs,request,plan):
        p=inputs["problem"];o=solve_highs(p,time_limit=request.time_limit)
        if not o.ok:raise InfeasibleProblemError(f"solver returned {o.status}: {o.message}")
        x=np.array([o.x[f"x{k}"] for k in range(p.n_variables)])
        quant=None;checks=_problem_checks(p,o.x,o.objective)
        if request.compare_quantum:
            from ..solvers.qubo_solvers import solve_qubo_exact,solve_qubo_qaoa
            from ..evidence import Check
            q=inputs["qubo"];exact=solve_qubo_exact(q,max_vars=10);qe=solve_qubo_qaoa(q,p=1,shots=512,restarts=1,seed=request.seed or 0,max_qubits=10)
            def decode(result):return q.decode([int(round(result.x[nm])) for nm in q.names])
            ref=p.check(decode(exact));sample=p.check(decode(qe))
            checks.append(Check("exact QUBO decode matches MILP",ref.feasible and abs(ref.objective-o.objective)<=1e-6*max(1,abs(o.objective))))
            quant={"ran":True,"method":"QAOA local simulator","qubits":q.n,"feasible":sample.feasible,"objective":sample.objective if sample.feasible else None,"exact_qubo_objective":ref.objective,"violations":sample.violations,"shots":512,"runtime_seconds":qe.runtime,"advantage_claim":False}
        return assemble(self.manifest,plan,outcome=o,solution=inputs["decode"](x),objective=o.objective,checks=checks,sense=p.sense,report={"model":"deterministic classical","variables":p.n_variables,"constraints":len(p.constraints),"quantum_comparison":quant is not None},quantum=quant)

for args in MODELS:register(IndustryModel(*args))
