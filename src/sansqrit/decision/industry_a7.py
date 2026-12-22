"""More domain-scoped decision models. All coefficients are caller supplied.
These models solve explicitly documented simplified mathematical problems, not operational certification."""
from __future__ import annotations
import numpy as np
from ..errors import ValidationError,ResourceLimitExceeded
from ..registry import register
from .industry_models import vec,mat,problem,IndustryModel,assignment,coverage,blend
from .industry_a6 import fixed_charge_transport

def size(n,rows):
    if n>1000 or n*rows>2_000_000:raise ResourceLimitExceeded("industry model size budget")

def scalar(v,*,minimum=0):
    v=float(v)
    if not np.isfinite(v) or v<minimum:raise ValidationError("invalid scalar")
    return v

def settlement(d):
    payments=mat(d["payments"],3); balances=vec(d["opening_cash"]);n=len(payments);m=len(balances)
    send=payments[:,0];receive=payments[:,1];amount=payments[:,2]
    if not np.equal(payments[:,:2],np.floor(payments[:,:2])).all() or np.any(send>=m) or np.any(receive>=m) or np.any(send==receive):raise ValidationError("invalid account indices")
    size(n,m);a=np.zeros((m,n))
    for k,(i,j,v) in enumerate(payments):a[int(i),k]=v;a[int(j),k]=-v
    return problem(amount,ub=a,rhs=balances,bounds=[(0,1)]*n,integer=[1]*n,sense="max"),lambda x:{"settled":np.flatnonzero(x>.5).tolist(),"closing_cash":(balances-a@x).tolist()}

def resource_schedule(d):
    duration=vec(d["duration"]);n=len(duration);cost=mat(d["start_cost"],nonnegative=False);h=cost.shape[1]
    cap=mat(d["resource_capacity"],h);r=len(cap);use=mat(d["resource_use"],r)
    earliest=vec(d["earliest"],n);latest=vec(d["latest_finish"],n);edges=d["precedence"]
    if cost.shape[0]!=n or use.shape[0]!=n or any(not np.equal(v,np.floor(v)).all() for v in (duration,earliest,latest)) or np.any(duration<1) or np.any(latest>h):raise ValidationError("invalid task data")
    size(n*h,r*h+n+len(edges));eq=np.zeros((n,n*h));ub=np.zeros((r*h+len(edges),n*h));bounds=[];rhs=np.r_[cap.ravel(),np.zeros(len(edges))]
    for i in range(n):
        eq[i,i*h:(i+1)*h]=1
        for t in range(h):
            end=t+int(duration[i]);allowed=earliest[i]<=t and end<=latest[i]
            bounds.append((0,1 if allowed else 0))
            if end<=h:
                for j in range(r):ub[j*h+t:j*h+end,i*h+t]=use[i,j]
    for k,e in enumerate(edges):
        if len(e)!=2 or any(type(j)!=int or not 0<=j<n for j in e) or e[0]==e[1]:raise ValidationError("invalid precedence")
        i,j=e;ub[r*h+k,i*h:(i+1)*h]=np.arange(h)+duration[i];ub[r*h+k,j*h:(j+1)*h]=-np.arange(h)
    return problem(cost.ravel(),ub=ub,rhs=rhs,eq=eq,erhs=np.ones(n),bounds=bounds,integer=[1]*(n*h)),lambda x:{"start_slots":np.argmax(x.reshape(n,h),axis=1).tolist(),"resource_load":(ub[:r*h]@x).reshape(r,h).tolist()}

def sequence(d):
    cost=mat(d["position_cost"],nonnegative=False);n=len(cost);edges=d["precedence"]
    if cost.shape!=(n,n):raise ValidationError("position_cost must be square")
    size(n*n,2*n+len(edges));eq=np.zeros((2*n,n*n));ub=np.zeros((len(edges),n*n))
    for j in range(n):eq[j,j*n:(j+1)*n]=1;eq[n+j,j::n]=1
    for k,e in enumerate(edges):
        if len(e)!=2 or any(type(j)!=int or not 0<=j<n for j in e) or e[0]==e[1]:raise ValidationError("invalid precedence")
        a,b=e;ub[k,a*n:(a+1)*n]=np.arange(n);ub[k,b*n:(b+1)*n]=-np.arange(n)
    return problem(cost.ravel(),ub=ub,rhs=-np.ones(len(edges)),eq=eq,erhs=np.ones(2*n),bounds=[(0,1)]*(n*n),integer=[1]*(n*n)),lambda x:{"order":np.argmax(x.reshape(n,n),axis=0).tolist()}

def multi_flow(d):
    """Directed splittable commodities, shared edge capacities and conservation."""
    nodes=d["nodes"];edges=d["edges"];cap=vec(d["capacity"]);cost=vec(d["edge_cost"],len(cap));orders=mat(d["commodities"],3);m=len(cap);k=len(orders)
    if type(nodes)!=int or not 2<=nodes<=200 or len(edges)!=m:raise ValidationError("invalid graph")
    size(k*m,k*nodes+m);inc=np.zeros((nodes,m));rhs=np.zeros((k,nodes))
    for j,e in enumerate(edges):
        if len(e)!=2 or any(type(i)!=int or not 0<=i<nodes for i in e) or e[0]==e[1]:raise ValidationError("invalid edge")
        a,b=e;inc[a,j]=1;inc[b,j]=-1
    for i,(a,b,q) in enumerate(orders):
        if a!=int(a) or b!=int(b) or not 0<=a<nodes or not 0<=b<nodes or a==b:raise ValidationError("invalid commodity")
        rhs[i,int(a)]=q;rhs[i,int(b)]=-q
    eq=np.kron(np.eye(k),inc);ub=np.tile(np.eye(m),(1,k))
    return problem(np.tile(cost,k),ub=ub,rhs=cap,eq=eq,erhs=rhs.ravel()),lambda x:{"flows":x.reshape(k,m).tolist(),"edge_load":x.reshape(k,m).sum(0).tolist()}

def restoration(d):
    nodes=d["nodes"];edges=d["edges"];cap=vec(d["capacity"]);m=len(cap);cost=vec(d["repair_cost"],m);demand=vec(d["demand"],nodes);priority=vec(d["priority"],nodes);source=d["source"];budget=scalar(d["budget"]);available=scalar(d["supply"])
    if type(nodes)!=int or not 2<=nodes<=200 or type(source)!=int or not 0<=source<nodes or len(edges)!=m:raise ValidationError("invalid graph")
    size(2*m+nodes+1,nodes+m+1);eq=np.zeros((nodes,2*m+nodes+1));ub=np.zeros((m+1,2*m+nodes+1))
    for j,e in enumerate(edges):
        if len(e)!=2 or any(type(i)!=int or not 0<=i<nodes for i in e) or e[0]==e[1]:raise ValidationError("invalid edge")
        a,b=e;eq[a,j]=1;eq[b,j]=-1;ub[j,j]=1;ub[j,m+j]=-cap[j]
    eq[:,2*m:2*m+nodes]=np.eye(nodes);eq[source,-1]=-1;ub[-1,m:2*m]=cost
    return problem(np.r_[np.zeros(2*m),priority,0],ub=ub,rhs=np.r_[np.zeros(m),budget],eq=eq,erhs=np.zeros(nodes),bounds=[(0,float(c)) for c in cap]+[(0,1)]*m+[(0,float(v)) for v in demand]+[(0,available)],integer=[0]*m+[1]*m+[0]*(nodes+1),sense="max"),lambda x:{"restored_edges":np.flatnonzero(x[m:2*m]>.5).tolist(),"served_load":x[2*m:2*m+nodes].tolist(),"edge_flow":x[:m].tolist()}

def trade(d):
    price=vec(d["unit_cost"],nonnegative=False);n=len(price);cap=vec(d["volume_capacity"],n);q=scalar(d["quantity"]);risk=vec(d["inventory_cost"],n)
    # holding cost on unexecuted inventory: sum_t risk[t]*(q-sum_{j<=t} x[j])
    coef=price-np.cumsum(risk[::-1])[::-1]
    return problem(coef,eq=[np.ones(n)],erhs=[q],bounds=[(0,float(v)) for v in cap]),lambda x:{"execution":x.tolist(),"remaining":(q-np.cumsum(x)).tolist(),"total_cost_including_constant":float(coef@x+q*risk.sum()),"omitted_objective_constant":float(q*risk.sum())}

def stock(d):
    demands=mat(d["scenario_demand"]);s,n=demands.shape;probs=vec(d["scenario_probability"],s);cost=vec(d["unit_cost"],n);penalty=vec(d["shortage_cost"],n);cap=vec(d["capacity"],n);budget=scalar(d["budget"])
    if not np.isclose(probs.sum(),1):raise ValidationError("scenario probabilities must sum to one")
    size(n+s*n,s*n+1);a=np.zeros((s*n+1,n+s*n))
    for j in range(s):
        for i in range(n):a[j*n+i,i]=-1;a[j*n+i,n+j*n+i]=-1
    a[-1,:n]=cost
    return problem(np.r_[cost,(probs[:,None]*penalty).ravel()],ub=a,rhs=np.r_[-demands.ravel(),budget],bounds=[(0,float(v)) for v in cap]+[(0,None)]*(s*n)),lambda x:{"initial_inventory":x[:n].tolist(),"scenario_shortfall":x[n:].reshape(s,n).tolist()}

def thermal(d):
    ambient=vec(d["ambient"],nonnegative=False);n=len(ambient);price=vec(d["unit_price"],n);load=vec(d["heat_load"],n);cap=vec(d["cooling_capacity"],n);lo=vec(d["min_temperature"],n,False);hi=vec(d["max_temperature"],n,False)
    a=scalar(d["retention"]);b=scalar(d["cooling_effect"]);initial=float(d["initial_temperature"])
    if a>1 or b<=0 or not np.isfinite(initial) or np.any(lo>hi):raise ValidationError("invalid thermal coefficients")
    eq=np.zeros((n,2*n));rhs=(1-a)*ambient+load;rhs[0]+=a*initial
    for t in range(n):
        eq[t,t]=b;eq[t,n+t]=1
        if t:eq[t,n+t-1]=-a
    return problem(np.r_[price,np.zeros(n)],eq=eq,erhs=rhs,bounds=[(0,float(v)) for v in cap]+list(zip(lo,hi))),lambda x:{"cooling":x[:n].tolist(),"temperature":x[n:].tolist()}

def stowage(d):
    cost=mat(d["slot_cost"]);n,m=cost.shape;mass=vec(d["mass"],n);cap=vec(d["slot_mass_limit"],m);moment=vec(d["slot_lever_arm"],m,False);limit=scalar(d["max_abs_moment"]);allowed=mat(d["allowed"],m)
    if allowed.shape!=(n,m) or not np.isin(allowed,[0,1]).all():raise ValidationError("invalid stowage mask")
    size(n*m,n+m+2);eq=np.zeros((n,n*m));ub=np.zeros((m+2,n*m))
    for i in range(n):eq[i,i*m:(i+1)*m]=1
    for j in range(m):ub[j,j::m]=1
    ub[-2]=(mass[:,None]*moment).ravel();ub[-1]=-ub[-2]
    bounds=[(0,int(allowed[i,j] and mass[i]<=cap[j])) for i in range(n) for j in range(m)]
    return problem(cost.ravel(),ub=ub,rhs=np.r_[np.ones(m),limit,limit],eq=eq,erhs=np.ones(n),bounds=bounds,integer=[1]*(n*m)),lambda x:{"slot_per_container":np.argmax(x.reshape(n,m),axis=1).tolist(),"moment":float(ub[-2]@x)}

def mine(d):
    grade=vec(d["ore_grade"]);n=len(grade);demand=vec(d["period_output"]);t=len(demand);cost=mat(d["extraction_cost"],t);cap=mat(d["extraction_capacity"],t);res=vec(d["ore_reserve"],n);minimum=vec(d["min_grade"],t)
    if cost.shape!=cap.shape or cost.shape!=(n,t):raise ValidationError("invalid mining data")
    size(n*t,n+2*t);eq=np.zeros((t,n*t));ub=np.zeros((n+t,n*t))
    for i in range(n):ub[i,i*t:(i+1)*t]=1
    for j in range(t):eq[j,j::t]=1;ub[n+j,j::t]=-grade
    return problem(cost.ravel(),ub=ub,rhs=np.r_[res,-minimum*demand],eq=eq,erhs=demand,bounds=[(0,float(v)) for v in cap.ravel()]),lambda x:{"extraction":x.reshape(n,t).tolist(),"grade_mass":(x.reshape(n,t)*grade[:,None]).sum(0).tolist()}

def set_partition(d):
    """Enumerated candidate shifts, tours, or crews. Exact cover, resource limits."""
    covers=mat(d["covers"]);n,m=covers.shape;cost=vec(d["candidate_cost"],m);cap=vec(d["resource_limits"]);usage=mat(d["resource_usage"],m)
    if not np.isin(covers,[0,1]).all() or len(usage)!=len(cap):raise ValidationError("invalid set partition data")
    size(m,n+len(cap))
    return problem(cost,ub=usage,rhs=cap,eq=covers,erhs=np.ones(n),bounds=[(0,1)]*m,integer=[1]*m),lambda x:{"selected_candidates":np.flatnonzero(x>.5).tolist(),"coverage":(covers@x).tolist(),"resource_used":(usage@x).tolist()}

def minimax_reinsurance(d):
    """Finite scenario ceded loss allocation; minimize premiums plus worst retained loss."""
    losses=mat(d["scenario_loss"]);s,n=losses.shape;cost=vec(d["premium_per_fraction"],n);max_share=vec(d["max_share"],n);budget=scalar(d["premium_budget"])
    if np.any(max_share>1):raise ValidationError("share exceeds 1")
    a=np.vstack([np.c_[-losses,-np.ones(s)],np.r_[cost,0]])
    return problem(np.r_[cost,1],ub=a,rhs=np.r_[-losses.sum(1),budget],bounds=[(0,float(v)) for v in max_share]+[(0,None)]),lambda x:{"ceded_fraction":x[:n].tolist(),"retained_losses":(losses@(1-x[:n])).tolist(),"max_retained":float(x[-1])}

F={
"schedule":(resource_schedule,["duration","start_cost","resource_capacity","resource_use","earliest","latest_finish","precedence"]),
"sequence":(sequence,["position_cost","precedence"]),
"flow":(multi_flow,["nodes","edges","capacity","edge_cost","commodities"]),
"partition":(set_partition,["covers","candidate_cost","resource_limits","resource_usage"]),
"blend":(blend,["costs","quality","quality_min","quality_max","total","available"]),
"transport":(fixed_charge_transport,["demand","site_capacity","unit_cost","opening_cost"]),
"coverage":(coverage,["coverage","costs","weights","budget"]),
"assignment":(assignment,["costs","task_load","worker_capacity","allowed"]),
"thermal":(thermal,["ambient","unit_price","heat_load","cooling_capacity","min_temperature","max_temperature","retention","cooling_effect","initial_temperature"]),
}
MODELS=[
("finance.settlement_netting","IND-006","Select indivisible payments under simultaneous net liquidity constraints",settlement,["payments","opening_cash"]),
("finance.trade_execution","IND-008","Execute fixed quantity across bounded slots with supplied linear execution and inventory costs",trade,["unit_cost","volume_capacity","quantity","inventory_cost"]),
("insurance.reinsurance_allocation","IND-011","Finite-scenario proportional cession under premium budget; no actuarial certification",minimax_reinsurance,["scenario_loss","premium_per_fraction","max_share","premium_budget"]),
("materials.mine_production_scheduling","IND-035","Multi-period ore extraction with reserve, capacity and grade constraint",mine,["ore_grade","period_output","extraction_cost","extraction_capacity","ore_reserve","min_grade"]),
("energy.grid_restoration","IND-041","Budgeted directed network edge restoration and weighted served load; not AC power flow",restoration,["nodes","edges","capacity","repair_cost","demand","priority","source","budget","supply"]),
("logistics.container_stowage","IND-066","One container per slot, eligibility, mass and aggregate moment bound; no vessel certification",stowage,["slot_cost","mass","slot_mass_limit","slot_lever_arm","max_abs_moment","allowed"]),
("logistics.inventory_positioning","IND-069","Scenario inventory and shortage recourse with finite distribution and budget",stock,["scenario_demand","scenario_probability","unit_cost","shortage_cost","capacity","budget"]),
]
for name,rid,summary,key in [
("health.operating_room_scheduling","IND-022","Administrative time-slot room/staff resource scheduling; no patient-specific clinical assessment","schedule"),
("construction.project_scheduling","IND-095","Project activity scheduling with precedence and time-varying resource capacities","schedule"),
("public.transit_timetabling","IND-091","Schedule trips as bounded-duration jobs within fleet capacity, windows and precedence","schedule"),
("mobility.assembly_sequencing","IND-050","Position-dependent assembly order minimizing supplied costs subject to precedence","sequence"),
("telecom.network_routing","IND-077","Directed multi-commodity capacitated splittable network flow","flow"),
("energy.pipeline_scheduling","IND-046","Steady-state segment capacity and flow planning; no transient pressures or time dynamics","flow"),
("public.water_distribution","IND-094","Directed flow balance and capacities only; not hydraulic pressure or safe design","flow"),
("semiconductor.routing","IND-082","Capacitated directed abstract interconnect routing; splittable relaxation, no DRC","flow"),
("aerospace.crew_scheduling","IND-057","Exact cover of caller-enumerated legal duty candidates with resource limits","partition"),
("logistics.last_mile_batching","IND-070","Exact-cover selection of caller-enumerated feasible batches","partition"),
("logistics.warehouse_picking","IND-067","Exact-cover selection of precomputed candidate pick tours","partition"),
("agriculture.cold_chain_routing","IND-088","Select prevalidated refrigerated-route candidates; no temperature physics","partition"),
("public.waste_collection","IND-093","Select prevalidated collection-route candidates with fleet resource limits","partition"),
("telecom.cell_placement","IND-078","Maximum weighted coverage under installation budget","coverage"),
("energy.carbon_capture_network","IND-044","Fixed-charge facility and shipment network; no CO2 pressure/transient model","transport"),
("construction.site_logistics","IND-097","Fixed-charge staging site and demand allocation; no physical site safety","transport"),
("chemistry.drug_formulation","IND-020","Synthetic blend cost/quality intervals only; not a medically valid formulation or dose","blend"),
("chemistry.polymer_formulation","IND-030","Linear constituent mix with supplied quality bounds","blend"),
("materials.mineral_processing","IND-036","Linear feed blend with user-supplied quality limits","blend"),
("construction.building_energy_control","IND-096","Linear one-zone finite-horizon cooling and temperature constraints; no building certification","thermal"),
("technology.data_center_cooling","IND-108","Linear lumped cooling model with operating limits; no CFD or live control","thermal"),
]:
    fn,fields=F[key];MODELS.append((name,rid,summary,fn,fields))

for args in MODELS:register(IndustryModel(*args))

def flowsheet(d):
    # Caller supplies stoichiometric/net material gains per unit of process activity.
    gain=mat(d["net_material"],nonnegative=False);m,n=gain.shape;c=vec(d["unit_cost"],n);cap=vec(d["process_capacity"],n);feed=vec(d["feed_available"],m);required=vec(d["product_required"],m)
    size(n,m)
    return problem(c,ub=-gain,rhs=feed-required,bounds=[(0,float(v)) for v in cap]),lambda x:{"activity":x.tolist(),"net_material":(feed+gain@x).tolist()}

def inverse_fit(d):
    # L1 residual regression with L1 distance to prior, constrained parameter box.
    a=mat(d["response"],nonnegative=False);m,n=a.shape;obs=vec(d["observations"],m,False);prior=vec(d["prior"],n,False);lo=vec(d["lower"],n,False);hi=vec(d["upper"],n,False);weight=scalar(d["regularization"])
    if np.any(lo>hi):raise ValidationError("invalid parameter bounds")
    size(2*n+m,2*(m+n));u=np.vstack([np.c_[a,-np.eye(m),np.zeros((m,n))],np.c_[-a,-np.eye(m),np.zeros((m,n))],np.c_[np.eye(n),np.zeros((n,m)),-np.eye(n)],np.c_[-np.eye(n),np.zeros((n,m)),-np.eye(n)]])
    return problem(np.r_[np.zeros(n),np.ones(m),np.full(n,weight)],ub=u,rhs=np.r_[obs,-obs,prior,-prior],bounds=list(zip(lo,hi))+[(0,None)]*(m+n)),lambda x:{"parameters":x[:n].tolist(),"predicted":(a@x[:n]).tolist(),"residual_l1":float(np.sum(np.abs(a@x[:n]-obs)))}

def dose_synthetic(d):
    # Generic synthetic bounded linear inverse problem; deliberately no patient/medical defaults.
    a=mat(d["influence"]);m,n=a.shape;lo=vec(d["min_output"],m);hi=vec(d["max_output"],m);cap=vec(d["max_intensity"],n);cost=vec(d["unit_cost"],n)
    if np.any(lo>hi):raise ValidationError("invalid output bounds")
    return problem(cost,ub=np.vstack([a,-a]),rhs=np.r_[hi,-lo],bounds=[(0,float(v)) for v in cap]),lambda x:{"synthetic_intensities":x.tolist(),"synthetic_outputs":(a@x).tolist()}

def choose_candidate(d):
    props=mat(d["candidate_properties"],nonnegative=False);n,m=props.shape;c=vec(d["candidate_cost"],n,False);lo=vec(d["property_min"],m,False);hi=vec(d["property_max"],m,False)
    if np.any(lo>hi):raise ValidationError("invalid property range")
    ok=np.all((props>=lo)&(props<=hi),axis=1)
    return problem(c,eq=[np.ones(n)],erhs=[1],bounds=[(0,int(k)) for k in ok],integer=[1]*n),lambda x:{"selected_candidate":int(np.argmax(x)),"properties":(x@props).tolist()}

def quadratic_layout(d):
    """Exact small quadratic assignment via linearized binary products."""
    flow=mat(d["interaction"]);n=len(flow);distance=mat(d["distance"]);cost=mat(d["placement_cost"],n)
    if n>6 or flow.shape!=(n,n) or distance.shape!=(n,n) or cost.shape!=(n,n):raise ValidationError("bounded square layout <=6 elements")
    # Pair variables only for distinct objects and distinct locations, both directions included in coefficient.
    pairs=[(i,j,k,l) for i in range(n) for j in range(i+1,n) for k in range(n) for l in range(n) if k!=l]
    N=n*n+len(pairs);size(N,2*n+3*len(pairs));a=np.zeros((3*len(pairs),N));rhs=np.tile([0,0,1],len(pairs));eq=np.zeros((2*n,N))
    for i in range(n):eq[i,i*n:(i+1)*n]=1;eq[n+i,i:n*n:n]=1
    obj=np.r_[cost.ravel()+np.outer(np.diag(flow),np.diag(distance)).ravel(),np.zeros(len(pairs))]
    for p,(i,j,k,l) in enumerate(pairs):
        z=n*n+p;x=i*n+k;y=j*n+l
        obj[z]=flow[i,j]*distance[k,l]+flow[j,i]*distance[l,k]
        a[3*p,z]=1;a[3*p,x]=-1;a[3*p+1,z]=1;a[3*p+1,y]=-1;a[3*p+2,x]=1;a[3*p+2,y]=1;a[3*p+2,z]=-1
    return problem(obj,ub=a,rhs=rhs,eq=eq,erhs=np.ones(2*n),bounds=[(0,1)]*N,integer=[1]*(n*n)+[0]*len(pairs)),lambda x:{"location":np.argmax(x[:n*n].reshape(n,n),axis=1).tolist()}

EXTRA=[
("chemistry.process_flowsheet_optimization","IND-031","Linear steady-state material balances with supplied net process yields; no MINLP thermodynamics",flowsheet,["net_material","unit_cost","process_capacity","feed_available","product_required"]),
("health.treatment_resource_planning","IND-023","Administrative staff/resource schedule only, no clinical treatment selection",resource_schedule,F["schedule"][1]),
("health.radiotherapy_planning","IND-026","Educational synthetic linear influence-matrix inverse problem; not for actual treatment or patient data",dose_synthetic,["influence","min_output","max_output","max_intensity","unit_cost"]),
("materials.alloy_design","IND-032","Supplied candidate properties and costs, constrained candidate selection; no CALPHAD predictions",choose_candidate,["candidate_properties","candidate_cost","property_min","property_max"]),
("aerospace.composite_layup","IND-055","Choose among supplied pre-assessed layup candidates; no stress simulation or safety certification",choose_candidate,["candidate_properties","candidate_cost","property_min","property_max"]),
("semiconductor.process_recipe_optimization","IND-083","Choose pre-evaluated recipes under property bounds; no physical process simulation",choose_candidate,["candidate_properties","candidate_cost","property_min","property_max"]),
("chemistry.conformer_search","IND-017","Select minimum supplied-energy pre-generated candidate conformer meeting property bounds; no geometry sampling",choose_candidate,["candidate_properties","candidate_cost","property_min","property_max"]),
("energy.reservoir_history_matching","IND-045","Bounded linearized response calibration with L1 residual and prior",inverse_fit,["response","observations","prior","lower","upper","regularization"]),
("energy.seismic_inversion","IND-047","Linearized inverse response fit, classical LP with prior; no quantum linear solver",inverse_fit,["response","observations","prior","lower","upper","regularization"]),
("aerospace.engine_fluid_simulation","IND-056","Reduced linear system calibration only; no CFD solver or aviation safety prediction",inverse_fit,["response","observations","prior","lower","upper","regularization"]),
("manufacturing.factory_layout","IND-064","Exact small quadratic assignment with pairwise flows and placement costs",quadratic_layout,["interaction","distance","placement_cost"]),
("semiconductor.chip_placement","IND-081","Exact abstract small cell-location quadratic assignment; no physical EDA design rules",quadratic_layout,["interaction","distance","placement_cost"]),
]
for args in EXTRA:register(IndustryModel(*args))
MODELS+=EXTRA
