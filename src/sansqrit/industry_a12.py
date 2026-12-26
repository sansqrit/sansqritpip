"""Seeded synthetic perturbations of scoped A10 industry scenarios."""
from __future__ import annotations
import copy
import numpy as np
from .industry_a10 import fixture_catalog,benchmark_case
from .errors import ValidationError
# Objective coefficients only: deliberately avoid changing feasibility constraints.
KEYS={"values","value","prices","channel_values","profit_per_area","price","cost_per_participant","incremental_value","benefit_per_unit","unit_cost","opening_cost","holding_cost","setup_cost","running_cost","startup_cost","variable_cost","slot_cost","extraction_cost","priority","start_cost","position_cost","edge_cost","candidate_cost","weights"}
def synthetic_cases(name,*,seed=0,cases=2):
    fixtures=fixture_catalog()
    if name not in fixtures or not 1<=cases<=8:raise ValidationError("unknown fixture or invalid case budget")
    f=fixtures[name];base=f["inputs"];rng=np.random.default_rng(seed);keys=set(base)&KEYS
    # Costs appear in both objectives and constraints for budgeted coverage;
    # vary weights only, not costs, where budget is a feasibility constraint.
    if "costs" in base and "budget" not in base:keys.add("costs")
    if "campaign_cost" in base:keys.discard("campaign_cost")
    if not keys and name!="finance.settlement_netting":return []
    result=[]
    for i in range(cases):
        data=copy.deepcopy(base)
        if name=="finance.settlement_netting":
            # Change payment amounts while preserving account indices.
            for row in data["payments"]:row[2]*=float(rng.uniform(.75,1.25))
        for k in sorted(keys):
            arr=np.asarray(data[k],dtype=float);v=arr*rng.uniform(.75,1.25,arr.shape)
            data[k]=v.tolist()
        report=benchmark_case(name,data,seed=seed+i)
        report.update(id=f["id"],scenario=i,seed=seed,changed_fields=sorted(keys) if keys else ["payments.amount"],scope="seeded synthetic objective perturbation, not independently collected commercial data")
        result.append(report)
    return result

def cvrp_reference(distance,demands,capacities):
    """Exhaustive small depot-return CVRP (no time windows), including empty vehicles."""
    import itertools,math
    D=np.asarray(distance,float);n=len(demands);v=len(capacities)
    if not 2<=n<=8 or not 1<=v<=4 or D.shape!=(n,n) or not np.isfinite(D).all() or (D<0).any() or demands[0]!=0 or any(not math.isfinite(x) or x<0 for x in list(demands)+list(capacities)):raise ValidationError("invalid or oversized reference CVRP")
    best=None
    for order in itertools.permutations(range(1,n)):
        for cuts in itertools.combinations_with_replacement(range(n),v-1):
            bounds=(0,*cuts,n-1);routes=[order[bounds[i]:bounds[i+1]] for i in range(v)]
            if any(sum(demands[j] for j in r)>cap+1e-9 for r,cap in zip(routes,capacities)):continue
            total=sum(sum(D[a,b] for a,b in zip((0,*r),(*r,0))) for r in routes)
            if best is None or total<best[0]:best=(float(total),routes)
    return {"objective":None if best is None else best[0],"routes":None if best is None else [[0,*r,0] for r in best[1]],"reference":"enumerated permutations and capacity-respecting partitions"}

def cvrp_cases(seed=123,cases=2):
    from .registry import REGISTRY
    if not 1<=cases<=8:raise ValidationError("invalid case budget")
    rng=np.random.default_rng(seed);out=[]
    for i in range(cases):
        pts=rng.integers(0,10,size=(5,2));D=np.linalg.norm(pts[:,None,:]-pts[None,:,:],axis=-1);d=[0,1,2,1,1];cap=[3,3]
        ref=cvrp_reference(D,d,cap)
        r=REGISTRY.run("logistics.vehicle_routing",distance_matrix=D.tolist(),demands=d,vehicles=cap,solver="highs")
        if not r.feasible or not np.isclose(r.objective,ref["objective"],atol=1e-6):raise ValidationError("CVRP reference mismatch")
        out.append({"scenario":i,"distance_matrix":D.tolist(),"demands":d,"capacities":cap,"objective":r.objective,"reference_objective":ref["objective"],"verified":True,"scope":"synthetic CVRP, independent enumeration; no OR-Tools/QUBO comparison"})
    return out
