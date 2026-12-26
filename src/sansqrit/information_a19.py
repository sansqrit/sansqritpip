"""Finite-shot quantum information experiments using Born-rule measurements.

All intervals are explicitly labelled: Wilson marginals, conservative
Hoeffding, or empirical repeat spread (not confidence for nonlinear metrics).
The input density is a simulated preparation, never a hardware experiment.
"""
from itertools import product
import math,time
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .quantum.information import density,entropy,mutual_information,negativity,povm_probabilities
from .quantum.info_a7 import (renyi_entropy,relative_entropy,holevo,conditional_entropy,
    logarithmic_negativity,helstrom,chsh,quantum_fisher_unitary)
from .quantum.matrices import pauli_string_matrix
from .qec_a9 import wilson
from .quantum.observables import PauliSum
from .quantum.simulator import StatevectorSimulator
from .science_a9 import observable_groups

def _settings(shots,seed):
    if type(shots)!=int or not 2<=shots<=200000 or type(seed)!=int or seed<0:raise ValidationError("invalid measurement shots or seed")

def _rho(state,max_qubits=5):
    a=np.asarray(state)
    if a.ndim not in (1,2) or not 2<=a.shape[0]<=1<<max_qubits or a.shape[0]&(a.shape[0]-1):raise ResourceLimitExceeded("measurement density dimension")
    return density(a)

def povm_sample(state,effects,*,shots=4096,seed=0):
    _settings(shots,seed);rho=_rho(state)
    effects=list(effects)
    if not 1<=len(effects)<=256:raise ResourceLimitExceeded("POVM outcomes")
    p=povm_probabilities(rho,effects);counts=np.random.default_rng(seed).multinomial(shots,p)
    return {"counts":counts.tolist(),"probabilities":(counts/shots).tolist(),"exact":p.tolist(),
        "wilson95_marginal":[wilson(int(k),shots) for k in counts],"shots":shots,"seed":seed}

def _pauli_sample(mean,shots,rng):
    return 2*rng.binomial(shots,np.clip((1+mean)/2,0,1))/shots-1

def density_tomography(state,*,shots=2048,seed=0):
    """Complete independent Pauli settings, PSD projection; report actual data
    and simultaneous Hoeffding radius for linear expectations."""
    _settings(shots,seed);rho=_rho(state,max_qubits=3);n=len(rho).bit_length()-1
    rng=np.random.default_rng(seed);raw=np.zeros_like(rho,dtype=complex);data={};settings=4**n-1
    for label in map("".join,product("IXYZ",repeat=n)):
        p=pauli_string_matrix(label);exact=float(np.trace(rho@p).real)
        value=1. if label=="I"*n else float(_pauli_sample(exact,shots,rng))
        data[label]=value;raw+=value*p
    raw/=len(rho)
    v,U=np.linalg.eigh(raw);v=np.maximum(0,v);psd=(U*(v/v.sum()))@U.conj().T
    return {"density":psd,"raw":raw,"paulis":data,"shots":shots*settings,"seed":seed,
        "projection_norm":float(np.linalg.norm(raw-psd)),"frobenius_error":float(np.linalg.norm(rho-psd)),
        "simultaneous_pauli_95_radius":min(2.,math.sqrt(2*math.log(40*settings)/shots))}

def information_experiment(state,other,*,ensemble_weights=(.5,.5),shots=4096,seeds=(0,1,2,3,4),alpha=2.,ridge=1e-4):
    """Repeated finite-shot two-qubit tomography, then nonlinear measures.
    Ridge applied consistently to both reference and estimates for relative
    entropy only. Nonlinear spread is descriptive, not a coverage theorem."""
    r=_rho(state,2);s=_rho(other,2)
    if r.shape!=(4,4) or s.shape!=r.shape or not 0<ridge<.01 or not 2<=len(seeds)<=32 or len(set(seeds))!=len(seeds):raise ValidationError("two-qubit repeated information experiment")
    start=time.perf_counter()
    def metrics(a,b):
        I=np.eye(4)/4;x=(1-ridge)*a+ridge*I;y=(1-ridge)*b+ridge*I
        return {"renyi":renyi_entropy(a,alpha),"relative_entropy_regularized":relative_entropy(x,y),
            "holevo":holevo([a,b],ensemble_weights),"conditional_entropy":conditional_entropy(a,[0]),
            "mutual_information":mutual_information(a,[0],[1]),"negativity":negativity(a,[0]),
            "logarithmic_negativity":logarithmic_negativity(a,[0])}
    exact=metrics(r,s);runs=[]
    for seed in seeds:
        a=density_tomography(r,shots=shots,seed=2*seed);b=density_tomography(s,shots=shots,seed=2*seed+1)
        runs.append({"seed":seed,"shots":a["shots"]+b["shots"],"projection_norm":[a["projection_norm"],b["projection_norm"]],
                     "frobenius_error":[a["frobenius_error"],b["frobenius_error"]],"metrics":metrics(a["density"],b["density"])})
    summaries={}
    for k,v in exact.items():
        xs=np.array([x["metrics"][k] for x in runs])
        summaries[k]={"exact":v,"mean":float(xs.mean()),"mean_absolute_error":float(np.mean(abs(xs-v))),
                      "empirical_std":float(xs.std(ddof=1)),"empirical_min_max":[float(xs.min()),float(xs.max())]}
    return {"metrics":summaries,"runs":runs,"total_shots":sum(x["shots"] for x in runs),"ridge":ridge,
            "renyi_order":alpha,"seconds":time.perf_counter()-start,"uncertainty":"empirical repeated-seed spread; nonlinear plug-in bias and ridge disclosed"}

def discrimination_experiment(a,b,*,prior=.5,shots=4096,seed=0):
    _settings(shots,seed);x=_rho(a);y=_rho(b);r=helstrom(x,y,prior)
    rng=np.random.default_rng(seed);labels=rng.binomial(shots,prior)
    p=float(povm_probabilities(x,[r["effect_a"],r["effect_b"]])[0])
    q=float(povm_probabilities(y,[r["effect_a"],r["effect_b"]])[1])
    correct=int(rng.binomial(labels,p)+rng.binomial(shots-labels,q))
    return {"correct":correct,"shots":shots,"observed":correct/shots,"exact":r["success_probability"],"wilson95":wilson(correct,shots),"seed":seed}

def chsh_experiment(state,observables,*,shots=4096,seed=0):
    _settings(shots,seed);rho=_rho(state,2);obs=list(observables);exact=chsh(rho,obs)
    a,b,c,d=map(np.asarray,obs);rng=np.random.default_rng(seed)
    means=[float(np.trace(rho@np.kron(x,y)).real) for x,y in ((a,c),(a,d),(b,c),(b,d))]
    measured=[float(_pauli_sample(m,shots,rng)) for m in means];value=sum(measured[:3])-measured[3]
    rad=4*math.sqrt(2*math.log(160)/shots)
    return {"exact":exact["value"],"value":value,"correlations":measured,"shots":4*shots,"seed":seed,
            "conservative_95_interval":[value-rad,value+rad],"violation_certified":abs(value)-rad>2}

def pure_qfi_pauli(state,word,*,shots=4096,seed=0):
    """Pure-state QFI for generator P/2: 1-<P>², with transformed
    Wilson interval and explicit finite-shot bias."""
    _settings(shots,seed);v=np.asarray(state,complex);rho=_rho(v)
    if v.ndim!=1 or len(word)!=len(v).bit_length()-1 or set(word)-set("IXYZ"):raise ValidationError("pure-state Pauli generator required")
    p=pauli_string_matrix(word);m=float(np.trace(rho@p).real);k=int(np.random.default_rng(seed).binomial(shots,np.clip((1+m)/2,0,1)))
    mean=2*k/shots-1;lo,hi=wilson(k,shots);lo=2*lo-1;hi=2*hi-1
    return {"exact":quantum_fisher_unitary(rho,p/2),"estimate":1-mean**2,"shots":shots,"seed":seed,
            "wilson_transformed95":[max(0,1-max(lo*lo,hi*hi)),1-(0 if lo<=0<=hi else min(lo*lo,hi*hi))]}

def grouped_expectation(c,observable,*,shots=2048,seed=0):
    """Shared measurements per qubit-wise commuting group; per-shot weighted
    sum variance retains correlations rather than summing independent term SEs."""
    _settings(shots,seed)
    if not isinstance(observable,PauliSum) or c.n_qubits!=observable.n_qubits or c.n_qubits>8 or len(observable.terms)>256:raise ValidationError("bounded matching observable")
    from .quantum.advanced import _check_measure
    _check_measure(c,shots,8)
    if not np.isfinite(list(observable.terms.values())).all():raise ValidationError("nonfinite coefficients")
    rng=np.random.default_rng(seed);groups=observable_groups(list(observable.terms));total=var=0.;rows=[]
    for group in groups:
        basis=["I"]*c.n_qubits
        for word in group:
            for i,p in enumerate(word):
                if p!="I":basis[i]=p
        read=c.copy()
        for q,p in enumerate(reversed(basis)):
            if p=="X":read.h(q)
            elif p=="Y":read.sdg(q);read.h(q)
        counts=StatevectorSimulator(seed=int(rng.integers(2**31))).run(read,shots)
        first=second=0.
        for bits,k in counts.items():
            value=sum(observable.terms[w]*(-1)**sum(bit=="1" and p!="I" for bit,p in zip(bits,w)) for w in group)
            first+=k*value;second+=k*value**2
        mean=first/shots;se2=max(0.,second/shots-mean**2)/(shots-1);total+=mean;var+=se2
        rows.append({"words":list(group),"basis":"".join(basis),"mean":mean,"standard_error":math.sqrt(se2)})
    ref=observable.expectation(StatevectorSimulator(max_qubits=8).statevector(c))
    return {"value":total,"exact":ref,"standard_error":math.sqrt(var),"groups":rows,
        "shots":shots*len(groups),"ungrouped_shots":shots*len(observable.terms),"seed":seed}

def shadow_experiment(c,labels,*,shots=4096,seeds=(1,2,3)):
    from .quantum.advanced import classical_shadows,_check_measure
    labels=tuple(labels)
    if not 1<=len(labels)<=256 or len(set(labels))!=len(labels):raise ValidationError("shadow labels")
    _check_measure(c,shots,6)
    if not 2<=len(seeds)<=16 or len(set(seeds))!=len(seeds):raise ValidationError("repeated shadow seeds")
    state=StatevectorSimulator(max_qubits=6).statevector(c);ref={w:PauliSum(c.n_qubits,{w:1}).expectation(state) for w in labels}
    runs=[]
    for seed in seeds:
        r=classical_shadows(c,labels,shots=shots,seed=seed)
        rows={w:{**r[w],"exact":ref[w],"absolute_error":abs(r[w]["mean"]-ref[w]),
                 "hoeffding95_radius":3**sum(p!="I" for p in w)*math.sqrt(2*math.log(40*len(labels))/shots)} for w in labels}
        runs.append({"seed":seed,"measurements":rows})
    return {"runs":runs,"shots_per_run":shots,"total_shots":shots*len(seeds),"scope":"local randomized Pauli shadow estimators; interval simultaneous across labels within each run"}
