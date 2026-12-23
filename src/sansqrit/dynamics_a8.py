"""Bounded quantum trajectories and piecewise coherent evolution."""
import numpy as np
from scipy.linalg import expm
from .errors import ValidationError, ResourceLimitExceeded
from .quantum.simulator import StatevectorSimulator, apply_matrix, instruction_matrix
from .tensor_a8 import _unitary

def thermal_channel(gamma, ground_population=1.0):
    """Generalized amplitude damping; ground_population is equilibrium ground occupancy."""
    if not 0<=gamma<=1 or not 0<=ground_population<=1:raise ValidationError("probabilities outside [0,1]")
    a=np.sqrt(1-gamma);b=np.sqrt(gamma);p=np.sqrt(ground_population);q=np.sqrt(1-ground_population)
    return np.array([p*np.array([[1,0],[0,a]]),p*np.array([[0,b],[0,0]]),q*np.array([[a,0],[0,1]]),q*np.array([[0,0],[b,0]])],complex)

def dephasing_channel(p):
    if not 0<=p<=1:raise ValidationError("probability outside [0,1]")
    return np.array([np.sqrt(1-p)*np.eye(2),np.sqrt(p)*np.diag([1,-1])],complex)

def trajectories(circuit, channels, *, shots=1000, seed=0, observable=None, max_qubits=16):
    """Sample local post-gate channels; return probabilities and optional expectation standard error.
    channels maps qubit -> one-qubit Kraus operators, applied after each gate touching it.
    """
    _unitary(circuit); n=circuit.n_qubits
    if type(shots)!=int or not 1<=shots<=100000:raise ValidationError("invalid shot count")
    if n>max_qubits or n>24 or shots*(1<<n)*max(1,len(circuit.instructions))>100_000_000:raise ResourceLimitExceeded("trajectory work budget")
    from .planner_a31 import enter
    enter("noise",n)
    prepared={}
    for q,ks in channels.items():
        k=np.asarray(ks,complex)
        if type(q)!=int or not 0<=q<n or k.ndim!=3 or k.shape[1:]!=(2,2) or not 1<=len(k)<=16 or not np.isfinite(k).all() or not np.allclose(sum(x.conj().T@x for x in k),np.eye(2),atol=1e-10,rtol=0):raise ValidationError("invalid local CPTP channel")
        prepared[q]=k
    obs=None
    if observable is not None:
        obs=np.asarray(observable,complex)
        if n>10 or obs.shape!=(1<<n,1<<n) or not np.isfinite(obs).all() or not np.allclose(obs,obs.conj().T):raise ValidationError("bounded Hermitian observable required")
        if shots*obs.size>100_000_000:raise ResourceLimitExceeded("observable work budget")
    gates=[(i.qubits,instruction_matrix(i)) for i in circuit.instructions if i.name!='barrier']
    rng=np.random.default_rng(seed);sim=StatevectorSimulator(max_qubits=max_qubits)
    probs=np.zeros(1<<n);values=[]
    for _ in range(shots):
        psi=sim.initial_state(n)
        for qs,u in gates:
            psi=apply_matrix(psi,n,u,qs)
            for q in qs:
                if q not in prepared:continue
                branches=[apply_matrix(psi,n,k,(q,)) for k in prepared[q]]
                weights=np.array([np.vdot(b,b).real for b in branches]);j=rng.choice(len(weights),p=weights/weights.sum())
                psi=branches[j]/np.sqrt(weights[j])
        probs+=abs(psi)**2
        if obs is not None:values.append(float(np.vdot(psi,obs@psi).real))
    return {'probabilities':probs/shots,'shots':shots,'expectation':float(np.mean(values)) if values else None,'standard_error':float(np.std(values,ddof=1)/np.sqrt(shots)) if len(values)>1 else None}

def piecewise_evolution(segments, *, max_dimension=256):
    """Ordered exact matrix exponentials for piecewise constant Hermitian generators (hbar=1)."""
    result=None
    for duration,hamiltonian in segments:
        h=np.asarray(hamiltonian,complex)
        if h.ndim!=2 or h.shape[0]!=h.shape[1] or not h.shape[0] or not np.isfinite(h).all() or not np.allclose(h,h.conj().T) or not np.isfinite(duration) or duration<0:raise ValidationError("invalid Hamiltonian or duration")
        if h.shape[0]>max_dimension:raise ResourceLimitExceeded("Hamiltonian dimension budget")
        if result is None: result=np.eye(len(h),dtype=complex)
        if h.shape!=result.shape:raise ValidationError("inconsistent segment dimensions")
        result=expm(-1j*duration*h)@result
    if result is None:raise ValidationError("at least one segment required")
    return result

def spin_echo(detuning, duration):
    """Ideal instantaneous X pulses around equal free evolution intervals."""
    z=np.diag([1,-1]); x=np.array([[0,1],[1,0]],complex)
    u=piecewise_evolution([(duration/2,detuning*z/2)])
    return x@u@x@u
