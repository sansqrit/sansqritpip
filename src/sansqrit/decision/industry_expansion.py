"""Additional limited deterministic business models, registered as scoped LP/MILP."""
import numpy as np
from ..errors import ValidationError,ResourceLimitExceeded
from .industry_models import vec,mat,problem,IndustryModel

def crop(d):
    profit=vec(d["profit_per_area"],nonnegative=False);n=len(profit)
    area=vec(d["max_area"],n);water=vec(d["water_per_area"],n);labor=vec(d["labor_per_area"],n)
    caps=vec([d["land"],d["water"],d["labor"]],3)
    return problem(profit,ub=[np.ones(n),water,labor],rhs=caps,bounds=[(0,float(a)) for a in area],sense="max"),lambda x:{"area":x.tolist(),"water_used":float(water@x),"labor_used":float(labor@x)}

def charge(d):
    price=vec(d["price"],nonnegative=False);t=len(price);demand=vec(d["energy_required"]);n=len(demand)
    power=mat(d["available_energy"],t);cap=vec(d["site_capacity"],t)
    if power.shape!=(n,t) or n*t>1000:raise ResourceLimitExceeded("charging problem too large or inconsistent")
    eq=np.zeros((n,n*t));ub=np.zeros((t,n*t))
    for i in range(n):eq[i,i*t:(i+1)*t]=1
    for j in range(t):ub[j,j::t]=1
    return problem(np.tile(price,n),ub=ub,rhs=cap,eq=eq,erhs=demand,bounds=[(0,float(a)) for a in power.ravel()]),lambda x:{"schedule_energy":x.reshape(n,t).tolist(),"site_load":x.reshape(n,t).sum(0).tolist()}

def trial(d):
    setup=vec(d["setup_cost"]);n=len(setup);cost=vec(d["cost_per_participant"],n);capacity=vec(d["site_capacity"],n);minimum=vec(d["min_enrollment"],n)
    target=float(d["total_enrollment"])
    if not np.isfinite(target) or target<0 or target!=int(target) or np.any(capacity<minimum) or not np.equal(capacity,np.floor(capacity)).all() or not np.equal(minimum,np.floor(minimum)).all():raise ValidationError("invalid site enrollment")
    ub=np.vstack([np.c_[np.eye(n),-np.diag(capacity)],np.c_[-np.eye(n),np.diag(minimum)]])
    return problem(np.r_[cost,setup],ub=ub,rhs=np.zeros(2*n),eq=[np.r_[np.ones(n),np.zeros(n)]],erhs=[target],bounds=[(0,float(x)) for x in capacity]+[(0,1)]*n,integer=[1]*(2*n)),lambda x:{"enrollment":x[:n].round().astype(int).tolist(),"open_sites":np.flatnonzero(x[n:]>.5).tolist()}

def cargo(d):
    value=vec(d["value"],nonnegative=False);n=len(value)
    mass=vec(d["mass"],n);volume=vec(d["volume"],n);cap=vec([d["mass_capacity"],d["volume_capacity"]],2)
    return problem(value,ub=[mass,volume],rhs=cap,bounds=[(0,1)]*n,integer=[1]*n,sense="max"),lambda x:{"selected":np.flatnonzero(x>.5).tolist(),"mass":float(mass@x),"volume":float(volume@x)}

def ad(d):
    returns=vec(d["return_per_spend"],nonnegative=False);n=len(returns);low=vec(d["min_spend"],n);high=vec(d["max_spend"],n);budget=float(d["budget"])
    if not np.isfinite(budget) or budget<0 or np.any(low>high):raise ValidationError("invalid spend bounds")
    return problem(returns,ub=[np.ones(n)],rhs=[budget],bounds=list(zip(low,high)),sense="max"),lambda x:{"spend":x.tolist(),"total_spend":float(x.sum())}

from ..registry import register
MODELS=[
("agriculture.crop_planning","IND-086","Allocate crop area under land, water and labor bounds",crop,["profit_per_area","max_area","water_per_area","labor_per_area","land","water","labor"]),
("mobility.charging_coordination","IND-052","Allocate charging energy across slots subject to available energy, demand and feeder caps",charge,["price","energy_required","available_energy","site_capacity"]),
("health.clinical_trial_site_allocation","IND-025","Allocate integer enrollment with site opening cost and bounds; administrative model only",trial,["setup_cost","cost_per_participant","site_capacity","min_enrollment","total_enrollment"]),
("aerospace.aircraft_cargo_loading","IND-054","Select packages subject to aggregate mass and volume; not aircraft load certification",cargo,["value","mass","volume","mass_capacity","volume_capacity"]),
("technology.advertising_allocation","IND-110","Linear expected return with channel spend ranges and total budget",ad,["return_per_spend","min_spend","max_spend","budget"]),
]
for args in MODELS:register(IndustryModel(*args))
