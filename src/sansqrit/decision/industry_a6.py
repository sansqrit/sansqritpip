"""New deterministic domain models with verified constraints; no quantum advantage claims."""
import numpy as np
from ..errors import ValidationError,ResourceLimitExceeded
from ..registry import register
from .industry_models import vec,mat,problem,IndustryModel

def unit_commitment(d):
    demand=vec(d["demand"]);t=len(demand);pmax=vec(d["max_output"]);n=len(pmax);pmin=vec(d["min_output"],n);running=vec(d["running_cost"],n);startup=vec(d["startup_cost"],n);variable=vec(d["variable_cost"],n);initial=vec(d["initial_on"],n)
    if np.any(pmin>pmax) or not np.isin(initial,[0,1]).all() or 3*n*t>1000:raise ValidationError("invalid generation limits")
    m=n*t;eq=np.zeros((t,3*m));ub=[];rhs=[]
    def row(entries,limit):
        a=np.zeros(3*m)
        for k,v in entries:a[k]=v
        ub.append(a);rhs.append(limit)
    for j in range(t):eq[j,j:m:t]=1
    for i in range(n):
        for j in range(t):
            k=i*t+j;row([(k,1),(m+k,-pmax[i])],0);row([(k,-1),(m+k,pmin[i])],0)
            if j:row([(m+k,1),(m+k-1,-1),(2*m+k,-1)],0)
            else:row([(m+k,1),(2*m+k,-1)],initial[i])
    p=problem(np.r_[np.repeat(variable,t),np.repeat(running,t),np.repeat(startup,t)],ub=ub,rhs=rhs,eq=eq,erhs=demand,bounds=[(0,float(x)) for x in np.repeat(pmax,t)]+[(0,1)]*(2*m),integer=[0]*m+[1]*(2*m))
    return p,lambda x:{"power":x[:m].reshape(n,t).tolist(),"commitment":x[m:2*m].reshape(n,t).round().astype(int).tolist(),"startup":x[2*m:].reshape(n,t).round().astype(int).tolist()}

def promotion(d):
    lift=vec(d["incremental_value"],nonnegative=False);n=len(lift);cost=vec(d["campaign_cost"],n);budget=float(d["budget"]);groups=d["product_group"]
    if len(groups)!=n or not np.isfinite(budget) or budget<0 or any(not isinstance(g,str) for g in groups):raise ValidationError("invalid campaign options")
    a=[cost]+[[int(g==k) for g in groups] for k in sorted(set(groups))]
    return problem(lift,ub=a,rhs=[budget]+[1]*(len(a)-1),bounds=[(0,1)]*n,integer=[1]*n,sense="max"),lambda x:{"selected":np.flatnonzero(x>.5).tolist(),"spend":float(cost@x)}

def irrigation(d):
    benefits=mat(d["benefit_per_unit"],nonnegative=False);n,t=benefits.shape;available=vec(d["water_available"],t);minimum=vec(d["min_water"],n);maximum=mat(d["max_water"],t);capacity=float(d["total_water"])
    if maximum.shape!=benefits.shape or n*t>1000 or not np.isfinite(capacity) or capacity<0:raise ValidationError("invalid irrigation inputs")
    a=np.zeros((t+n+1,n*t))
    for j in range(t):a[j,j::t]=1
    for i in range(n):a[t+i,i*t:(i+1)*t]=-1
    a[-1]=1
    return problem(benefits.ravel(),ub=a,rhs=np.r_[available,-minimum,capacity],bounds=[(0,float(v)) for v in maximum.ravel()],sense="max"),lambda x:{"water":x.reshape(n,t).tolist(),"total_water":float(x.sum())}

def collateral(d):
    inventory=vec(d["asset_inventory"]);n=len(inventory);obligation=vec(d["required_value"]);m=len(obligation);haircut=mat(d["eligible_value"],m);cost=mat(d["unit_cost"],m)
    if haircut.shape!=(n,m) or cost.shape!=(n,m) or n*m>1000:raise ValidationError("invalid collateral dimensions")
    ub=np.zeros((n+m,n*m))
    for i in range(n):ub[i,i*m:(i+1)*m]=1
    for j in range(m):ub[n+j,j::m]=-haircut[:,j]
    bounds=[(0,0 if haircut[i,j]==0 else float(inventory[i])) for i in range(n) for j in range(m)]
    return problem(cost.ravel(),ub=ub,rhs=np.r_[inventory,-obligation],bounds=bounds),lambda x:{"allocation":x.reshape(n,m).tolist(),"covered_value":(x.reshape(n,m)*haircut).sum(0).tolist()}

def fixed_charge_transport(d):
    demand=vec(d["demand"]);m=len(demand);capacity=vec(d["site_capacity"]);n=len(capacity);cost=mat(d["unit_cost"],m);fixed=vec(d["opening_cost"],n)
    if cost.shape!=(n,m) or n*m+n>1000:raise ValidationError("invalid network dimensions")
    k=n*m;ub=np.zeros((n,k+n));eq=np.zeros((m,k+n))
    for i in range(n):ub[i,i*m:(i+1)*m]=1;ub[i,k+i]=-capacity[i]
    for j in range(m):eq[j,j:k:m]=1
    return problem(np.r_[cost.ravel(),fixed],ub=ub,rhs=np.zeros(n),eq=eq,erhs=demand,bounds=[(0,None)]*k+[(0,1)]*n,integer=[0]*k+[1]*n),lambda x:{"shipments":x[:k].reshape(n,m).tolist(),"open_sites":np.flatnonzero(x[k:]>.5).tolist()}

def task_slots(d):
    duration=vec(d["duration"]);n=len(duration);cost=mat(d["slot_cost"]);h=len(cost[0]);cap=vec(d["slot_capacity"],h)
    if len(cost)!=n or n*h>1000 or not np.equal(duration,np.floor(duration)).all() or np.any(duration<1):raise ValidationError("invalid time-slot scheduling dimensions")
    earliest=vec(d["earliest_start"],n);latest=vec(d["latest_finish"],n)
    if not np.equal(earliest,np.floor(earliest)).all() or not np.equal(latest,np.floor(latest)).all() or np.any(latest>h):raise ValidationError("invalid task windows")
    eq=np.zeros((n,n*h));ub=np.zeros((h,n*h));bounds=[]
    for i in range(n):
        eq[i,i*h:(i+1)*h]=1
        for t in range(h):
            finish=t+int(duration[i]);allowed=earliest[i]<=t and finish<=latest[i]
            bounds.append((0,1 if allowed else 0))
            if finish<=h:ub[t:finish,i*h+t]=1
    return problem(cost.ravel(),ub=ub,rhs=cap,eq=eq,erhs=np.ones(n),bounds=bounds,integer=[1]*(n*h)),lambda x:{"start_slots":np.argmax(x.reshape(n,h),axis=1).tolist(),"slot_load":(ub@x).tolist()}

MODELS=[
("energy.unit_commitment","IND-037","Aggregate generation dispatch with binary on/startup; excludes reserve/ramping/grid physics",unit_commitment,["demand","max_output","min_output","running_cost","startup_cost","variable_cost","initial_on"]),
("retail.promotion_planning","IND-072","Select at most one campaign per product under budget",promotion,["incremental_value","campaign_cost","budget","product_group"]),
("agriculture.irrigation_scheduling","IND-090","Allocate water across crop/time with total budget and minimum needs",irrigation,["benefit_per_unit","water_available","min_water","max_water","total_water"]),
("finance.collateral_allocation","IND-005","Linear collateral allocation with caller-supplied eligible values and inventory; planning reference",collateral,["asset_inventory","required_value","eligible_value","unit_cost"]),
("logistics.network_design","IND-068","Fixed-charge facility opening and transportation",fixed_charge_transport,["demand","site_capacity","unit_cost","opening_cost"]),
("aerospace.maintenance_planning","IND-058","Time-slot maintenance tasks with durations, windows and shared capacity; scheduling reference only",task_slots,["duration","slot_cost","slot_capacity","earliest_start","latest_finish"]),
("security.pqc_migration_planning","IND-100","Schedule migration tasks within windows and team capacity; no cryptographic implementation",task_slots,["duration","slot_cost","slot_capacity","earliest_start","latest_finish"]),
]
for args in MODELS:register(IndustryModel(*args))
