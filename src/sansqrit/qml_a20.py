"""Leakage-safe chronological experiments, native encoders and Born training."""
from collections import defaultdict
from itertools import islice
import math,time
import numpy as np
from scipy.optimize import minimize
from .errors import ValidationError,ResourceLimitExceeded
from .quantum.circuit_ir import CircuitIR
from .quantum.simulator import StatevectorSimulator,instruction_matrix
from .matrix_a20 import ImplicitGate
from .matrix_a16 import structured_apply
from .qml_a9 import distribution_metrics
from .ml_a10 import regression_metrics,adaptive_z
from .qml_a9 import local_executor

def basis_map(bits):
    b=list(islice(iter(bits),501))
    if not 1<=len(b)<=500 or any(type(x) not in (int,bool) or x not in (0,1) for x in b):raise ValidationError("binary encoding profile")
    c=CircuitIR(len(b))
    for q,v in enumerate(b):
        if v:c.x(q)
    return c

def feature_map(values,*,kind="angle",reps=1,scale=1.):
    """Angle reupload or IQP H-diagonal-H layers with data-driven ZZ phases."""
    v=np.asarray(values)
    if v.ndim!=1 or not 1<=len(v)<=16 or np.iscomplexobj(v) or not np.isfinite(v).all() or type(reps)!=int or not 1<=reps<=20 or not np.isfinite(scale) or scale<=0 or np.max(abs(v))*scale>1e6 or kind not in ("angle","iqp"):raise ValidationError("feature map profile")
    v=v.astype(float)*scale;c=CircuitIR(len(v))
    for _ in range(reps):
        if kind=="angle":
            for q,a in enumerate(v):c.ry(a,q)
            for q in range(len(v)-1):c.cz(q,q+1)
        else:
            for q in range(len(v)):c.h(q)
            for q,a in enumerate(v):c.rz(a,q)
            for q in range(len(v)-1):c.rzz(v[q]*v[q+1],q,q+1)
            for q in range(len(v)):c.h(q)
    return c

def _mcx(c,controls,target):
    if not controls:c.x(target)
    elif len(controls)==1:c.cx(controls[0],target)
    elif len(controls)==2:c.ccx(*controls,target)
    else:c.mcx(controls,target)

def sparse_preparation(width,amplitudes,*,max_support=128,max_gates=100000):
    """Prefix tree conditional Ry synthesis and leaf phase kickback via clean
    ancilla. No dense input allocation. Exact small-system and sparse verification.
    Bound width 32; multi-control gates retained as logical operations."""
    if type(width)!=int or not 1<=width<=32 or type(max_support)!=int or not 1<=max_support<=128 or type(max_gates)!=int or not 1<=max_gates<=100000 or not isinstance(amplitudes,dict) or not 1<=len(amplitudes)<=max_support:raise ValidationError("sparse preparation bounds")
    a={k:complex(v) for k,v in amplitudes.items()}
    if any(type(k)!=int or not 0<=k<1<<width or not v or not np.isfinite(v) for k,v in a.items()) or not np.isclose(sum(abs(v)**2 for v in a.values()),1,atol=1e-12,rtol=0):raise ValidationError("normalized nonzero sparse amplitudes")
    c=CircuitIR(width+1);anc=width
    for q in reversed(range(width)):
        by=defaultdict(lambda:[0.,0.])
        for k,v in a.items():by[k>>(q+1)][(k>>q)&1]+=abs(v)**2
        controls=list(range(q+1,width))
        for prefix,(p0,p1) in sorted(by.items()):
            theta=2*math.atan2(math.sqrt(p1),math.sqrt(p0))
            if theta==0:continue
            zeros=[k for k in controls if not (prefix>>(k-q-1))&1]
            for k in zeros:c.x(k)
            if not controls:c.ry(theta,q)
            else:
                c.ry(theta/2,q);_mcx(c,controls,q);c.ry(-theta/2,q);_mcx(c,controls,q)
            for k in reversed(zeros):c.x(k)
            if len(c)>max_gates:raise ResourceLimitExceeded("state preparation gate budget")
    for index,z in sorted(a.items()):
        angle=float(np.angle(z))
        if not angle:continue
        controls=list(range(width));zeros=[q for q in controls if not index>>q&1]
        for q in zeros:c.x(q)
        _mcx(c,controls,anc);c.p(angle,anc);_mcx(c,controls,anc)
        for q in reversed(zeros):c.x(q)
        if len(c)>max_gates:raise ResourceLimitExceeded("state preparation gate budget")
    # Sparse numerical verification of the actual circuit, tolerating roundoff
    # from cancelled intermediate rotations (record discarded squared norm).
    state={0:1+0j};peak=1;discard=0.;work=0
    for i in c:
        work+=len(state)
        if work>20_000_000:raise ResourceLimitExceeded("sparse verification work")
        if i.name in ("CNOT","Toffoli","MCX"):
            state=structured_apply(width+1,state,kind="flip",wires=[i.qubits[-1]],controls=i.qubits[:-1],max_support=4096)
        else:state=ImplicitGate(width+1,i.qubits,instruction_matrix(i)).apply(state,max_support=4096)
        small=[k for k,v in state.items() if abs(v)<1e-14];discard+=sum(abs(state[k])**2 for k in small)
        for k in small:del state[k]
        peak=max(peak,len(state))
    delta=sum(abs(a.get(k,0)-state.get(k,0))**2 for k in a.keys()|state.keys());fidelity=abs(sum(v.conjugate()*state.get(k,0) for k,v in a.items()))**2
    if delta>1e-18:raise ValidationError("sparse state preparation reference mismatch")
    dense=None
    if width<=8:
        v=StatevectorSimulator(max_qubits=9).statevector(c);ref=np.zeros_like(v)
        for k,z in a.items():ref[k]=z
        dense=float(np.linalg.norm(ref-v))
        if dense>1e-9:raise ValidationError("dense state preparation reference mismatch")
    return {"circuit":c,"fidelity":float(min(1,fidelity)),"l2_error":float(math.sqrt(delta)),"dense_l2_error":dense,"discarded_verification_squared_norm":discard,"depth":c.depth(),"gates":len(c),"peak_sparse_support":peak,"data_width":width,"clean_ancillas":1,"scope":"logical multi-controls, sparse validation with explicit numerical roundoff threshold"}

def chronological_windows(values,*,window=4,horizon=1,train_end,validation_end):
    """Target-time split; every input window ends strictly before its target.
    Forecast is walk-forward with past realized values available at each origin."""
    v=np.asarray(values,float)
    if v.ndim!=1 or not np.isfinite(v).all() or type(window)!=int or type(horizon)!=int or not 1<=window<=64 or not 1<=horizon<=64 or not window+horizon+4<=len(v)<=100000 or type(train_end)!=int or type(validation_end)!=int or not window+horizon<=train_end<validation_end<len(v):raise ValidationError("chronological split")
    target=np.arange(window+horizon-1,len(v));starts=target-window-horizon+1;ends=target-horizon
    X=v[starts[:,None]+np.arange(window)]
    train=target<train_end;val=(target>=train_end)&(target<validation_end);test=target>=validation_end
    if not min(train.sum(),val.sum(),test.sum())>=2:raise ValidationError("at least two targets each partition")
    return {"X":X,"y":v[target],"target_index":target,"window_start":starts,"window_end":ends,"train":np.flatnonzero(train),"validation":np.flatnonzero(val),"test":np.flatnonzero(test)}

def forecast_backtest(values,*,window=4,horizon=1,train_end,validation_end,alphas=(.001,.1,1.)):
    """Train-only preprocessing, validation-only model selection, held-out
    walk-forward test. Linear ridge vs projected quantum-observable ridge."""
    s=chronological_windows(values,window=window,horizon=horizon,train_end=train_end,validation_end=validation_end)
    if window>8 or len(s["X"])>512 or not 1<=len(alphas)<=12 or any(not np.isfinite(x) or x<=0 for x in alphas):raise ResourceLimitExceeded("forecast benchmark limits")
    x=s["X"];y=s["y"];tr,va,te=[s[k] for k in ("train","validation","test")]
    mu=x[tr].mean(0);sigma=np.maximum(x[tr].std(0),1e-10);z=(x-mu)/sigma
    start=time.perf_counter();features=[]
    sim=StatevectorSimulator(max_qubits=8)
    for row in z:
        psi=sim.statevector(feature_map(np.arctan(row),kind="iqp"));p=abs(psi)**2
        features.append([float(np.sum(p*(1-2*((np.arange(len(p))>>q)&1)))) for q in range(window)])
    qf=np.array(features);feature_seconds=time.perf_counter()-start
    def fit(f):
        t=time.perf_counter();f=np.c_[np.ones(len(f)),f];results=[]
        for a in alphas:
            w=np.linalg.solve(f[tr].T@f[tr]+a*np.eye(f.shape[1]),f[tr].T@y[tr]);results.append((float(np.mean((f[va]@w-y[va])**2)),a,w))
        loss,a,w=min(results,key=lambda r:r[0]);prediction=f[te]@w
        # Descriptive validation residual quantile, no exchangeable time series guarantee.
        rad=float(np.quantile(abs(f[va]@w-y[va]),.9));r=regression_metrics(y[te],prediction)
        return {**r,"alpha":float(a),"validation_mse":loss,"validation_abs_residual_90_quantile":rad,"test_interval_coverage_descriptive":float(np.mean(abs(y[te]-prediction)<=rad)),"predictions":prediction.tolist(),"fit_seconds":time.perf_counter()-t}
    return {"linear":fit(z),"quantum":fit(qf),"persistence":regression_metrics(y[te],x[te,-1]),
            "targets":s["target_index"][te].tolist(),"test_actual":y[te].tolist(),"train_target_end":int(s["target_index"][tr[-1]]),"validation_target_end":int(s["target_index"][va[-1]]),"scaler_mean":mu.tolist(),"scaler_std":sigma.tolist(),"quantum_feature_seconds":feature_seconds,"circuit_evaluations":len(x),"shots":0,"scope":"synthetic/local exact statevector, no future inputs, observed residual coverage not calibrated time-series CI"}

def born_train(train_samples,heldout_samples,*,width=2,seed=0,shots=4096,maxiter=100):
    """Train a native conditional-Ry probability tree by maximum likelihood.
    Held-out samples not used in fit. Compare test distribution with classical
    categorical smoothing and independent bit marginals."""
    if type(width)!=int or not 1<=width<=4 or type(shots)!=int or not 2<=shots<=100000 or type(maxiter)!=int or not 1<=maxiter<=300:raise ValidationError("Born training bounds")
    d=1<<width
    def samples(v):
        a=np.asarray(v)
        if a.ndim!=1 or not 2<=len(a)<=100000 or not np.issubdtype(a.dtype,np.integer) or np.any(a<0) or np.any(a>=d):raise ValidationError("integer outcome sample")
        return a
    tr,te=samples(train_samples),samples(heldout_samples);counts=np.bincount(tr,minlength=d);target=np.bincount(te,minlength=d)/len(te)
    rng=np.random.default_rng(seed)
    def build(theta):
        c=CircuitIR(width)
        for q in reversed(range(width)):
            ctr=list(range(q+1,width));offset=(1<<(width-q-1))-1
            for prefix in range(1<<len(ctr)):
                angle=theta[offset+prefix];zeros=[k for k in ctr if not prefix>>(k-q-1)&1]
                for k in zeros:c.x(k)
                if not ctr:c.ry(angle,q)
                else:c.ry(angle/2,q);_mcx(c,ctr,q);c.ry(-angle/2,q);_mcx(c,ctr,q)
                for k in reversed(zeros):c.x(k)
        return c
    sim=StatevectorSimulator(max_qubits=4);evaluations=0;started=time.perf_counter()
    def loss(theta):
        nonlocal evaluations
        evaluations+=1;p=abs(sim.statevector(build(theta)))**2
        return float(-np.sum((counts+.5)*np.log(np.maximum(p,1e-15)))/(len(tr)+.5*d))
    x0=rng.uniform(.6,2.5,d-1);initial=loss(x0)
    r=minimize(loss,x0,method="L-BFGS-B",bounds=[(.0001,np.pi-.0001)]*(d-1),options={"maxiter":maxiter})
    c=build(r.x);p=abs(sim.statevector(c))**2;sampled=rng.multinomial(shots,p/p.sum())/shots
    cat=(counts+.5)/(len(tr)+.5*d);q=np.ones(d)
    for bit in range(width):
        prob=(np.count_nonzero((tr>>bit)&1)+.5)/(len(tr)+1);q*=np.where((np.arange(d)>>bit)&1,prob,1-prob)
    def report(v):
        x=distribution_metrics(v,target)
        if not np.isfinite(x["kl_target_to_model"]):x["kl_target_to_model"]=None;x["kl_status"]="infinite: held-out support missing"
        return x
    return {"initial_loss":initial,"training_loss":float(r.fun),"converged":bool(r.success),"optimizer_message":str(r.message),"quantum_exact":report(p),"quantum_sampled":report(sampled),"classical_categorical":report(cat),"classical_independent_bits":report(q),"probabilities":p.tolist(),"heldout_distribution":target.tolist(),"training_seconds":time.perf_counter()-started,"circuit_evaluations":evaluations+1,"training_shots":0,"evaluation_shots":shots,"seed":seed,"gates":len(c),"depth":c.depth(),"scope":"small exact-state Born MLE; classical categorical comparator is equally expressive, no advantage claim"}

def adaptive_study(*,seeds=(1,2,3,4,5),half_width=.15,max_shots=8000):
    """Independent repetitions on multiple non-eigenstate widths; requests
    either attain certified radius or explicitly report unmet budget."""
    from .quantum.observables import PauliSum
    if not 1<=len(seeds)<=16 or len(set(seeds))!=len(seeds):raise ValidationError("independent seeds")
    rows=[]
    for width in (1,2,4):
        c=CircuitIR(width)
        for q in range(width):c.ry(.37+.19*q,q)
        for q in range(width-1):c.cx(q,q+1)
        label="Z"*width;ref=PauliSum(width,{label:1}).expectation(StatevectorSimulator().statevector(c))
        for seed in seeds:
            r=adaptive_z(local_executor(),c,range(width),half_width=half_width,batch=min(128,max_shots),max_shots=max_shots,seed=seed)
            rows.append({"width":width,"seed":seed,"exact":ref,"absolute_error":abs(ref-r["expectation"]),**r})
    return {"rows":rows,"total_shots":sum(r["shots"] for r in rows),"target_met":sum(bool(r["target_met"]) for r in rows),"empirical_within_requested":sum(r["absolute_error"]<=half_width for r in rows),"scope":"local independent samples, conservative checkpoint union bound"}

def verified_adjoint(c,observable,bindings,*,noise=None):
    """Explicit analytic backend contract; cross-check independent shift."""
    from .science_a16 import gradient_report
    if noise is not None:raise ValidationError("pure-state adjoint does not support noise; use trajectory/shift")
    return gradient_report(c,observable,bindings,method="adjoint",verify=True)

def gradient_benchmark(*,seed=0,rows=8,shots=512):
    """Compare ordered sequential and 2-thread gradient batches with identical
    seed schedule; cold/warm wall time and Python allocation peak (not RSS)."""
    from concurrent.futures import ThreadPoolExecutor
    import tracemalloc
    from .qml_a9 import parameter_shift
    from .ml_a10 import gradient_batch
    if type(rows)!=int or not 2<=rows<=32 or type(shots)!=int or not 2<=shots<=4096:raise ValidationError("gradient benchmark bounds")
    rng=np.random.default_rng(seed);angles=rng.uniform(-np.pi,np.pi,(rows,3))
    def builder(v):return CircuitIR(3).ry(v[0],0).rx(v[1],1).ry(v[2],2).cx(0,1).cx(1,2)
    def sequential():return gradient_batch(local_executor(),builder,angles,qubits=(0,2),shots=shots,seed=seed)["gradients"]
    def single(item):
        i,row=item
        return parameter_shift(local_executor(),builder,row,qubits=(0,2),shots=shots,seed=seed+i*6)["gradient"]
    def parallel():
        with ThreadPoolExecutor(max_workers=2) as pool:return np.stack(list(pool.map(single,enumerate(angles))))
    results={};ref=None
    for name,fn in (("sequential",sequential),("two_threads",parallel)):
        timing=[];peak=[]
        for _ in range(3):
            tracemalloc.start();t=time.perf_counter()
            try:g=fn();timing.append(time.perf_counter()-t);peak.append(tracemalloc.get_traced_memory()[1])
            finally:tracemalloc.stop()
            if ref is None:ref=g
            if not np.array_equal(g,ref):raise ValidationError("gradient batch seed/order mismatch")
        results[name]={"cold_seconds":timing[0],"warm_seconds":timing[1:],"max_python_traced_bytes":max(peak)}
    return {"results":results,"rows":rows,"parameters_per_row":3,"shots_per_circuit":shots,"shots_per_run":rows*6*shots,"circuits_per_run":rows*6,"max_error":0.,"seed":seed,"scope":"identical independent local shot seeds; no speedup claim, thread pool startup included"}

def gradient_variance_study(*,widths=(2,4,6),draws=32,shots=512,seeds=(2,5,7)):
    """Seeded local gradient-variance estimates and bootstrap uncertainty.
    Independent parameter draws; classical tanh derivative comparator on
    same random inputs, not a claim that models have matching expressivity."""
    from .qml_a9 import parameter_shift
    if not 2<=len(widths)<=5 or any(type(n)!=int or not 2<=n<=8 for n in widths) or type(draws)!=int or not 8<=draws<=64 or type(shots)!=int or not 32<=shots<=4096 or not 2<=len(seeds)<=8 or len(set(seeds))!=len(seeds):raise ValidationError("gradient variance study limits")
    reports=[]
    for n in widths:
        # One globally supported Z observable after a chain. Shift one local
        # rotation while other input features are fixed.
        for seed in seeds:
            rng=np.random.default_rng(seed);x=rng.uniform(-np.pi,np.pi,(draws,n));gs=[];exact=[];classical=[];start=time.perf_counter()
            for j,row in enumerate(x):
                def builder(a):
                    c=CircuitIR(n).ry(a[0],0)
                    for q in range(1,n):c.ry(row[q],q)
                    for q in range(n-1):c.cx(q,q+1)
                    return c
                r=parameter_shift(local_executor(),builder,[row[0]],qubits=(n-1,),shots=shots,seed=seed+2*j)
                gs.append(float(r["gradient"][0]));exact.append(float(-np.sin(row[0])*np.prod(np.cos(row[1:]))))
                classical.append(float((1-np.tanh(row.sum()/np.sqrt(n))**2)/np.sqrt(n)))
            gs=np.array(gs);exact=np.array(exact);boot=np.var(gs[rng.integers(draws,size=(256,draws))],axis=1,ddof=1)
            reports.append({"width":n,"seed":seed,"draws":draws,"shot_gradient_variance":float(gs.var(ddof=1)),"exact_gradient_variance":float(exact.var(ddof=1)),"classical_gradient_variance":float(np.var(classical,ddof=1)),"empirical_bootstrap95_variance":[float(v) for v in np.quantile(boot,[.025,.975])],
                            "gradient_rmse":float(np.sqrt(np.mean((gs-exact)**2))),"shots":2*draws*shots,"circuits":2*draws,"seconds":time.perf_counter()-start})
    bywidth={n:float(np.mean([r["exact_gradient_variance"] for r in reports if r["width"]==n])) for n in widths}
    return {"runs":reports,"mean_exact_variance":bywidth,"total_shots":sum(r["shots"] for r in reports),"conclusion":"inconclusive about asymptotic barren plateaus; finite circuit family, variance contains shot noise; bootstrap descriptive"}
