"""Shot-based QML provider interface and bounded diagnostic metrics."""
from dataclasses import dataclass
import numpy as np
from .errors import ValidationError,FeatureNotAvailableError,ResourceLimitExceeded
from .quantum.circuit_ir import CircuitIR
from .quantum.simulator import StatevectorSimulator
from .provider_contracts import ProviderCapability

class ShotExecutor:
    """Caller owns provider client, authorization, billing and submission policy."""
    def __init__(self,capability,submit):
        if not isinstance(capability,ProviderCapability) or not callable(submit):raise ValidationError("capability and callable required")
        self.capability=capability;self.submit=submit
    def run(self,c,shots=1024,seed=None):
        self.capability.validate(c,shots=shots)
        if any(i.name in {'measure','reset'} or i.condition is not None for i in c):raise ValidationError("QML executor expects gate-only circuit and all-wire measurement")
        counts=self.submit(c,shots,seed)
        if not isinstance(counts,dict) or any(not isinstance(k,str) or len(k)!=c.n_qubits or set(k)-{'0','1'} or type(v)!=int or v<0 for k,v in counts.items()) or sum(counts.values())!=shots:raise ValidationError("provider returned malformed counts")
        return counts

def local_executor():
    from .provider_contracts import local_capabilities
    return ShotExecutor(local_capabilities()[0],lambda c,s,seed:StatevectorSimulator(seed=seed).run(c,s))

def z_expectation(executor,c,qubits,shots=1024,seed=None):
    qs=tuple(qubits)
    if len(set(qs))!=len(qs) or any(type(q)!=int or not 0<=q<c.n_qubits for q in qs):raise ValidationError("invalid Z support")
    counts=executor.run(c,shots,seed);v=sum(((-1)**sum(int(k[-q-1]) for q in qs))*n for k,n in counts.items())/shots
    return {'expectation':v,'standard_error':float(np.sqrt(max(0,1-v*v)/(shots-1))) if shots>1 else None,'shots':shots}

def parameter_shift(executor,builder,angles,*,qubits,shots=1024,seed=0):
    """Assumes each input appears once as a Pauli rotation angle with unit coefficient."""
    p=np.asarray(angles,float)
    if p.ndim!=1 or len(p)>128 or not np.isfinite(p).all():raise ValidationError("invalid parameter array")
    grads=[];errors=[]
    for j in range(len(p)):
        a=p.copy();b=p.copy();a[j]+=np.pi/2;b[j]-=np.pi/2
        x=z_expectation(executor,builder(a),qubits,shots,seed+2*j);y=z_expectation(executor,builder(b),qubits,shots,seed+2*j+1)
        grads.append((x['expectation']-y['expectation'])/2);errors.append(None if shots==1 else np.hypot(x['standard_error'],y['standard_error'])/2)
    return {'gradient':np.array(grads),'standard_errors':errors,'circuits':2*len(p),'shots':2*len(p)*shots}

def gradient_statistics(gradients):
    g=np.asarray(gradients,float)
    if g.ndim!=2 or len(g)<2 or not np.isfinite(g).all():raise ValidationError("multiple gradient samples required")
    return {'mean':g.mean(0),'variance':g.var(0,ddof=1),'mean_squared_norm':float(np.mean(np.sum(g*g,axis=1)))}
def quantum_geometry(builder,angles,step=1e-5):
    p=np.asarray(angles,float)
    if p.ndim!=1 or not 1<=len(p)<=64 or not np.isfinite(p).all() or not np.isfinite(step) or step<=0:raise ValidationError("invalid geometry parameters")
    sim=StatevectorSimulator(max_qubits=12);v=sim.statevector(builder(p));d=[]
    for j in range(len(p)):
        a=p.copy();b=p.copy();a[j]+=step;b[j]-=step
        d.append((sim.statevector(builder(a))-sim.statevector(builder(b)))/(2*step))
    d=np.array(d).T;z=d.conj().T@v
    return d.conj().T@d-np.outer(z,z.conj())
def tangent_kernel(jacobian):
    j=np.asarray(jacobian,float)
    if j.ndim!=2 or not np.isfinite(j).all():raise ValidationError("finite Jacobian required")
    return j@j.T
def entangling_capability(c):
    """Meyer-Wallach measure on the pure zero-input state."""
    psi=StatevectorSimulator(max_qubits=16).statevector(c).reshape((2,)*c.n_qubits);pur=[]
    for i in range(c.n_qubits):
        a=np.moveaxis(psi,i,0).reshape(2,-1);rho=a@a.conj().T;pur.append(np.trace(rho@rho).real)
    return float(np.clip(2*(1-np.mean(pur)),0,1))
def born_distribution(c,shots=None,seed=0):
    sim=StatevectorSimulator(max_qubits=16,seed=seed)
    if shots is None:return abs(sim.statevector(c))**2
    counts=sim.run(c,shots);p=np.zeros(1<<c.n_qubits)
    for k,v in counts.items():p[int(k,2)]=v/shots
    return p
def distribution_loss(predicted,target):
    p=np.asarray(predicted,float);q=np.asarray(target,float)
    if p.shape!=q.shape or p.ndim!=1 or np.any(p<0) or np.any(q<0) or not np.isfinite(p).all() or not np.isfinite(q).all() or not np.isclose(p.sum(),1) or not np.isclose(q.sum(),1):raise ValidationError("normalized distributions required")
    return float(-np.sum(q*np.log(np.maximum(p,np.finfo(float).tiny))))
def drift_report(reference,current):
    a=np.asarray(reference,float);b=np.asarray(current,float)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or not len(a) or not len(b) or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValidationError("invalid feature arrays")
    return {'mean_shift':b.mean(0)-a.mean(0),'standardized_shift':(b.mean(0)-a.mean(0))/np.maximum(a.std(0),1e-12),'reference_rows':len(a),'current_rows':len(b)}

def distribution_metrics(predicted,target):
    loss=distribution_loss(predicted,target);p=np.asarray(predicted,float);q=np.asarray(target,float)
    mask=q>0
    kl=float('inf') if np.any(p[mask]==0) else float(np.sum(q[mask]*np.log(q[mask]/p[mask])))
    return {'cross_entropy':loss,'total_variation':float(abs(p-q).sum()/2),'kl_target_to_model':kl,'target_mode_coverage':float(np.mean(p[mask]>0))}

def barren_plateau_probe(builder,parameter_count,executor,*,qubits,draws=8,shots=256,seed=0):
    if not 1<=parameter_count<=128 or not 2<=draws<=100:raise ValidationError("invalid probe")
    rng=np.random.default_rng(seed);g=[]
    for i in range(draws):
        angles=rng.uniform(-np.pi,np.pi,parameter_count)
        g.append(parameter_shift(executor,builder,angles,qubits=qubits,shots=shots,seed=seed+2*i*parameter_count)['gradient'])
    return {**gradient_statistics(g),'draws':draws,'seed':seed,'shots':2*parameter_count*draws*shots,'gradients':np.array(g),'interpretation':'sample variance includes shot noise; no asymptotic plateau conclusion'}
