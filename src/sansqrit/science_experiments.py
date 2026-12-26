"""Small reproducible quantum/classical comparator experiments, not domain certification."""
from __future__ import annotations
import math,time
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .ml_tools import Standardizer
from .quantum import StatevectorSimulator,zz_feature_map,PauliSum,vqe
from .quantum.research_algorithms import maximum_likelihood_amplitude
from .ml_tools import amplitude_circuit

def supervised_kernel(train_features,train_labels,test_features,test_labels,*,classification=True,ridge=.05,gamma=1.,reps=1):
    a=np.asarray(train_features,float);b=np.asarray(test_features,float);y=np.asarray(train_labels,float);z=np.asarray(test_labels,float)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or not 1<=a.shape[1]<=8 or not 3<=len(a)<=256 or not 1<=len(b)<=256 or y.shape!=(len(a),) or z.shape!=(len(b),) or not all(np.isfinite(x).all() for x in (a,b,y,z)):raise ValidationError("bounded finite train/test arrays required")
    if not np.isfinite([ridge,gamma]).all() or ridge<=0 or gamma<=0 or type(reps)!=int or not 1<=reps<=3:raise ValidationError("invalid kernel settings")
    if {tuple(x) for x in a}&{tuple(x) for x in b}:raise ValidationError("exact feature overlap between training and held-out rows")
    if classification and (set(y)!={0.,1.} or not np.isin(z,[0,1]).all()):raise ValidationError("binary 0/1 labels required")
    std=Standardizer().fit(a);x=std.transform(a);w=std.transform(b)
    t0=time.perf_counter();fm=zz_feature_map(a.shape[1],reps);sim=StatevectorSimulator(max_qubits=8)
    s=np.array([sim.statevector(fm(r)) for r in x]);t=np.array([sim.statevector(fm(r)) for r in w])
    k=np.abs(s.conj()@s.T)**2;kt=np.abs(t.conj()@s.T)**2
    target=2*y-1 if classification else y
    center=target.mean();alpha=np.linalg.solve(k+ridge*np.eye(len(x)),target-center)
    pred=kt@alpha+center
    qt=time.perf_counter()-t0
    t0=time.perf_counter()
    def rbf(l,r):
        ds=np.maximum(0,np.sum(l*l,axis=1)[:,None]+np.sum(r*r,axis=1)[None,:]-2*l@r.T);return np.exp(-gamma*ds)
    base=rbf(w,x)@np.linalg.solve(rbf(x,x)+ridge*np.eye(len(x)),target-center)+center
    bt=time.perf_counter()-t0
    if classification:
        pred=(pred>=0).astype(int);base=(base>=0).astype(int);qm=float(np.mean(pred==z));bm=float(np.mean(base==z));metric="held_out_accuracy"
    else:
        qm=float(np.sqrt(np.mean((pred-z)**2)));bm=float(np.sqrt(np.mean((base-z)**2)));metric="held_out_rmse"
    return {"predictions":pred.tolist(),"baseline_predictions":base.tolist(),"metric":metric,"quantum_metric":qm,"baseline_metric":bm,
            "train_rows":len(x),"test_rows":len(w),"qubits":x.shape[1],"statevector_evaluations":len(x)+len(w),"kernel_entries":len(x)**2+len(x)*len(w),"scaler":std.to_dict(),"quantum_seconds":qt,"baseline_seconds":bt,"method":"exact statevector fidelity kernel ridge vs classical RBF kernel ridge; caller-defined holdout, no hardware or advantage claim"}

def energy_experiment(terms,*,seed=0,maxiter=60):
    if not isinstance(terms,dict) or not terms or len(terms)>128:raise ValidationError("bounded Pauli terms required")
    if any(not isinstance(k,str) or not k or len(k)>5 or not np.isfinite(float(v)) for k,v in terms.items()):raise ValidationError("invalid Pauli coefficients")
    if type(maxiter)!=int or not 1<=maxiter<=200:raise ValidationError("invalid VQE iteration budget")
    h=PauliSum.from_dict(terms);t0=time.perf_counter();r=vqe(h,maxiter=maxiter,seed=seed);qt=time.perf_counter()-t0
    start=time.perf_counter();exact=float(np.linalg.eigvalsh(h.to_matrix(max_qubits=5))[0]);bt=time.perf_counter()-start
    return {"variational_energy":r.energy,"exact_energy":exact,"absolute_error":abs(r.energy-exact),"converged":bool(r.converged),"parameters":r.parameters,"qubits":h.n_qubits,"quantum_seconds":qt,"baseline_seconds":bt,"method":"statevector VQE vs exact diagonalization of caller-supplied Pauli Hamiltonian"}

def discrete_expectation(values,probability,*,shots=400,seed=0):
    """Amplitude-encode a bounded discrete distribution and normalized payoff.
    Compare sampled Grover likelihood estimate with exact weighted mean and IID MC."""
    v=np.asarray(values,float);p=np.asarray(probability,float)
    if v.ndim!=1 or p.shape!=v.shape or not 1<=len(v)<=16 or not np.isfinite(v).all() or not np.isfinite(p).all() or np.any(p<0) or not np.isclose(p.sum(),1):raise ValidationError("invalid bounded probability/payoff distribution")
    if type(shots)!=int or not 100<=shots<=10000:raise ValidationError("shots between 100 and 10000 required")
    p=p/p.sum();lo=float(v.min());hi=float(v.max());exact=float(p@v)
    if hi==lo:return {"estimate":lo,"exact_mean":exact,"mc_mean":lo,"absolute_error":0.,"shots":0,"grover_queries":0,"method":"constant payoff; no quantum run required"}
    n=1<<(len(v)-1).bit_length();a=np.zeros(2*n)
    a[:len(v)]=np.sqrt(p*(1-(v-lo)/(hi-lo)));a[n:n+len(v)]=np.sqrt(p*((v-lo)/(hi-lo)))
    c=amplitude_circuit(a);r=maximum_likelihood_amplitude(c,range(n,2*n),powers=(0,1,2,4),shots=shots,seed=seed)
    # Equal number of payoff-evaluation shots, not equal query cost; Grover queries listed separately.
    count=4*shots;rng=np.random.default_rng(seed);sample=v[rng.choice(len(v),p=p,size=count)]
    estimate=lo+(hi-lo)*r["probability"]
    return {"estimate":float(estimate),"exact_mean":exact,"mc_mean":float(sample.mean()),"mc_standard_error":float(sample.std(ddof=1)/np.sqrt(count)),"absolute_error":abs(estimate-exact),"shots":count,"grover_queries":r["grover_queries"],"counts":r["counts"],"method":"amplitude likelihood from simulated prepared states vs exact weighted mean and IID Monte Carlo; not query-equivalent or hardware comparison"}
