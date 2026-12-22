"""Small, reproducible mitigation, symmetry, and custom FT resource studies."""
from __future__ import annotations
import math
import numpy as np
from .errors import ValidationError,ResourceLimitExceeded
from .compiler import _copy_validated,_blank,_append
from .quantum.circuit_ir import CircuitIR
from .quantum.observables import PauliSum
from .quantum.simulator import StatevectorSimulator
from .quantum.advanced import noisy_density
from .qec_research import distance_estimate

def fold_global(c,scale):
    c=_copy_validated(c)
    if type(scale)!=int or scale<1 or scale%2==0 or scale>9 or not c.is_bound() or any(not i.is_gate or i.condition for i in c):raise ValidationError("odd scale 1..9 and static circuit required")
    if len(c)*scale>2048:raise ResourceLimitExceeded("fold limit")
    out=c.copy();inv=c.inverse()
    for _ in range((scale-1)//2):
        for i in inv:_append(out,i)
        for i in c:_append(out,i)
        out.global_phase+=inv.global_phase+c.global_phase
    return out

def zne_experiment(c,observable,*,p=.02,scales=(1,3,5),shots=4096,seed=0):
    """Global folding under a declared synthetic local depolarizing channel.
    Independently sample each Pauli term; linear intercept uncertainty from
    independent variances. No extrapolation guarantee or hardware claim.
    """
    c=_copy_validated(c)
    if not isinstance(observable,PauliSum) or observable.n_qubits!=c.n_qubits or not 1<=c.n_qubits<=5 or not 1<=len(observable.terms)<=64 or not 0<=p<=.2 or type(shots)!=int or not 32<=shots<=100000 or not 2<=len(scales)<=5 or scales[0]!=1 or len(set(scales))!=len(scales):raise ValidationError("ZNE settings")
    rng=np.random.default_rng(seed);values=[];vars_=[];exact_noisy=[]
    for s in scales:
        cf=fold_global(c,s);rho=noisy_density(cf,depolarizing=p,max_qubits=5)["density"]
        y=var=ex=0.
        for word,w in observable.terms.items():
            m=PauliSum(c.n_qubits,{word:1.}).to_matrix();mu=float(np.clip(np.trace(m@rho).real,-1,1));ex+=w*mu
            a=2*rng.binomial(shots,(1+mu)/2)/shots-1;y+=w*a;var+=w*w*max(0,1-a*a)/(shots-1)
        values.append(float(y));vars_.append(float(var));exact_noisy.append(ex)
    x=np.column_stack([np.ones(len(scales)),scales]);weights=np.linalg.pinv(x)[0];mit=float(weights@values);std=math.sqrt(float((weights**2)@vars_))
    ideal=observable.expectation(StatevectorSimulator(max_qubits=5).statevector(c))
    return {"scales":list(scales),"means":values,"exact_noisy":exact_noisy,"unmitigated":values[0],"mitigated":mit,"exact_linear_intercept":float(weights@exact_noisy),"standard_error":std,"ideal":ideal,"raw_error":abs(values[0]-ideal),"mitigated_error":abs(mit-ideal),"total_shots":shots*len(scales)*len(observable.terms),"baseline_shots":shots*len(observable.terms),"model":"synthetic depolarizing after each touched wire; no real device gain claimed"}

def symmetry_energy(rho,hamiltonian,*,particles,shots=20000,seed=0):
    """Number projection plus ideal joint spectral measurement of a
    particle-number commuting Hamiltonian; not a Pauli measurement implementation.
    """
    from .quantum.observables import PauliSum
    if not isinstance(hamiltonian,PauliSum) or not 1<=hamiltonian.n_qubits<=6 or type(particles)!=int or not 0<=particles<=hamiltonian.n_qubits or type(shots)!=int or not 1<=shots<=100000:raise ValidationError("symmetry settings")
    n=hamiltonian.n_qubits;rho=np.asarray(rho,complex);d=1<<n;H=hamiltonian.to_matrix()
    if rho.shape!=(d,d) or not np.isfinite(rho).all() or not np.allclose(rho,rho.conj().T) or abs(np.trace(rho)-1)>1e-8 or np.linalg.eigvalsh(rho).min()<-1e-9:raise ValidationError("density invalid")
    number=np.array([k.bit_count() for k in range(d)])
    if np.linalg.norm(H*(number[:,None]-number[None,:]))>1e-8:raise ValidationError("Hamiltonian not number-conserving")
    energies=[];prob=[];sectors=[]
    for k in range(n+1):
        ix=np.flatnonzero(number==k);h=H[np.ix_(ix,ix)];v,U=np.linalg.eigh(h)
        diag=np.diag(U.conj().T@rho[np.ix_(ix,ix)]@U).real
        energies.extend(v);prob.extend(np.maximum(diag,0));sectors.extend([k]*len(v))
    energies=np.asarray(energies);prob=np.asarray(prob);prob/=prob.sum();sectors=np.asarray(sectors)
    keep=sectors==particles;mass=float(prob[keep].sum())
    if mass<1e-12:raise ValidationError("empty symmetry sector")
    counts=np.random.default_rng(seed).multinomial(shots,prob);accepted=int(counts[keep].sum())
    if not accepted:raise ValidationError("no sampled accepted shots")
    return {"raw_energy":float(counts@energies/shots),"postselected_energy":float(counts[keep]@energies[keep]/accepted),"exact_raw":float(prob@energies),"exact_postselected":float(prob[keep]@energies[keep]/mass),"acceptance_probability":mass,"accepted":accepted,"shots":shots,"discarded_fraction":1-accepted/shots,"method":"ideal joint number/energy spectral sampling"}

def ft_estimate(logical,architecture):
    """Language-neutral JSON data model; explicit synthetic surface-code scaling,
    resource budgets and architecture constants; no factory scheduling.
    """
    if not isinstance(logical,dict) or set(logical)!={"logical_qubits","logical_operations","logical_depth","t_count"} or any(type(v)!=int or v<0 or v>10**15 for v in logical.values()) or min(logical["logical_qubits"],logical["logical_operations"],logical["logical_depth"])<1 or logical["t_count"]>logical["logical_operations"]:raise ValidationError("logical resource schema")
    fields={"physical_error","threshold","target_failure","prefactor","cycle_seconds","patch_factor","cycles_per_logical_layer","factory_physical_qubits","factory_t_per_cycle","factories"}
    if not isinstance(architecture,dict) or set(architecture)!=fields or any(type(v) not in (int,float) or not math.isfinite(v) for v in architecture.values()):raise ValidationError("architecture schema")
    a=architecture
    if min(a["cycle_seconds"],a["patch_factor"],a["cycles_per_logical_layer"],a["factory_t_per_cycle"])<=0 or type(a["factories"])!=int or a["factories"]<0 or type(a["factory_physical_qubits"])!=int or a["factory_physical_qubits"]<0 or logical["t_count"] and not a["factories"]:raise ValidationError("invalid architecture assumptions")
    d=distance_estimate(a["physical_error"],a["threshold"],logical["logical_operations"],a["target_failure"],prefactor=a["prefactor"])
    dist=d["distance"];physical=math.ceil(logical["logical_qubits"]*a["patch_factor"]*dist**2)+a["factory_physical_qubits"]*a["factories"]
    data_cycles=math.ceil(logical["logical_depth"]*a["cycles_per_logical_layer"]*dist)
    t_cycles=math.ceil(logical["t_count"]/(a["factory_t_per_cycle"]*a["factories"])) if logical["t_count"] else 0
    return {"distance":dist,"physical_qubits":physical,"data_cycles":data_cycles,"factory_cycles":t_cycles,"seconds_lower_model":max(data_cycles,t_cycles)*a["cycle_seconds"],"seconds_serial_model":(data_cycles+t_cycles)*a["cycle_seconds"],"union_bound":d["union_bound"],"logical":logical.copy(),"architecture":a.copy(),"scope":"phenomenological caller assumptions; excludes routing, distillation fidelity and real schedules"}

def ft_sensitivity(logical,architecture,physical_errors):
    return [ft_estimate(logical,{**architecture,"physical_error":p}) for p in physical_errors]
