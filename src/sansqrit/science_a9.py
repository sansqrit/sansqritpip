"""Bounded reference quantum experiment and analysis primitives."""
import numpy as np
from scipy.linalg import expm
from .errors import ValidationError,ResourceLimitExceeded
from .quantum.circuit_ir import CircuitIR
from .quantum.simulator import StatevectorSimulator

def hadamard_test(unitary,initial=None,*,imaginary=False,shots=None,seed=0):
    u=np.asarray(unitary,complex)
    if u.ndim!=2 or u.shape[0]!=u.shape[1] or not np.isfinite(u).all() or not np.allclose(u.conj().T@u,np.eye(len(u)),atol=1e-9):raise ValidationError("unitary required")
    n=len(u).bit_length()-1
    if n<1 or len(u)!=1<<n or n>7:raise ResourceLimitExceeded("Hadamard test width")
    c=CircuitIR(n+1);c.h(n)
    if imaginary:c.sdg(n)
    controlled=np.block([[np.eye(len(u)),np.zeros_like(u)],[np.zeros_like(u),u]])
    c.append('unitary',[n]+list(reversed(range(n))),matrix=controlled);c.h(n)
    v=StatevectorSimulator(max_qubits=8).initial_state(n,initial);psi=StatevectorSimulator(max_qubits=8).statevector(c,np.r_[v,np.zeros_like(v)])
    value=float(np.sum(abs(psi[:len(u)])**2)-np.sum(abs(psi[len(u):])**2))
    if shots is None:return {'expectation':value,'circuit':c,'standard_error':0.}
    if type(shots)!=int or shots<1:raise ValidationError("invalid shots")
    k=np.random.default_rng(seed).binomial(shots,np.clip((1+value)/2,0,1));v=2*k/shots-1
    return {'expectation':v,'standard_error':float(np.sqrt(max(0,1-v*v)/shots)),'circuit':c}

def anticommutator(a,b):
    a=np.asarray(a,complex);b=np.asarray(b,complex)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[0]!=a.shape[1]:raise ValidationError("square matrix pair required")
    return a@b+b@a

def fermionic_swap():
    return np.array([[1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,-1]],complex)

def jordan_wigner(n,mode):
    if type(n)!=int or not 1<=n<=10 or type(mode)!=int or not 0<=mode<n:raise ValidationError("invalid fermionic mode")
    a=np.array([[0,1],[0,0]],complex);z=np.diag([1,-1]);out=np.ones((1,1),complex)
    for q in reversed(range(n)):out=np.kron(out,z if q<mode else a if q==mode else np.eye(2))
    return out

def ising_energy(spins,fields,couplings):
    s=np.asarray(spins);h=np.asarray(fields,float);j=np.asarray(couplings,float)
    if s.ndim!=1 or not np.isin(s,[-1,1]).all() or h.shape!=s.shape or j.shape!=(len(s),len(s)) or not np.isfinite(h).all() or not np.isfinite(j).all() or not np.allclose(j,j.T) or np.any(np.diag(j)!=0):raise ValidationError("invalid Ising model")
    return float(h@s+s@j@s/2)
def qubo_to_ising(q):
    q=np.asarray(q,float)
    if q.ndim!=2 or q.shape[0]!=q.shape[1] or not np.isfinite(q).all():raise ValidationError("finite square QUBO")
    q=(q+q.T)/2;off=q.copy();np.fill_diagonal(off,0)
    return {'fields':-q.sum(1)/2,'couplings':off/2,'offset':float(np.trace(q)/2+off.sum()/4)}
def adiabatic_evolve(initial,start,end,duration,steps=100):
    a=np.asarray(start,complex);b=np.asarray(end,complex);v=np.asarray(initial,complex)
    if a.ndim!=2 or a.shape!=b.shape or a.shape!=(len(v),len(v)) or len(v)>128 or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.isfinite(v).all() or not np.allclose(a,a.conj().T) or not np.allclose(b,b.conj().T) or not np.isclose(np.linalg.norm(v),1) or not np.isfinite(duration) or duration<0 or not 1<=steps<=2000:raise ValidationError("invalid adiabatic reference")
    for k in range(steps):
        s=(k+.5)/steps;v=expm(-1j*duration/steps*((1-s)*a+s*b))@v
    return v
def observable_groups(words):
    """Greedy qubit-wise commuting Pauli grouping."""
    words=list(words)
    if not words:return []
    n=len(words[0])
    if any(len(w)!=n or set(w)-set('IXYZ') for w in words):raise ValidationError("invalid Pauli strings")
    groups=[]
    for w in words:
        for group in groups:
            if all(all(a==b or 'I' in (a,b) for a,b in zip(w,v)) for v in group):group.append(w);break
        else:groups.append([w])
    return groups
def entanglement_witness(rho):
    """Bell |Phi+> fidelity witness; negative proves entanglement."""
    rho=np.asarray(rho,complex);v=np.array([1,0,0,1])/np.sqrt(2)
    if rho.shape!=(4,4) or not np.isfinite(rho).all() or not np.allclose(rho,rho.conj().T) or not np.isclose(np.trace(rho),1) or np.min(np.linalg.eigvalsh(rho))<-1e-9:raise ValidationError("valid two-qubit density required")
    return float(.5-np.vdot(v,rho@v).real)
def teleportation_circuit(initial_gate=None):
    """Teleport arbitrary one-qubit preparation using dynamic feed-forward."""
    c=CircuitIR(3,2)
    if initial_gate is not None:c.append('unitary',[0],matrix=np.asarray(initial_gate,complex))
    c.h(1).cx(1,2).cx(0,1).h(0);c.measure(0,0).measure(1,1);c.append('X',[2],condition=(1,1));c.append('Z',[2],condition=(0,1));return c

def witness_shots(executor,c,*,shots=1024,seed=0):
    """Bell-fidelity witness estimated from three independent Pauli measurement batches."""
    from .qml_a9 import z_expectation
    if c.n_qubits!=2 or type(shots)!=int or shots<2:raise ValidationError("two wires and >=2 shots required")
    terms=[]
    for k,axis in enumerate(('X','Y','Z')):
        x=c.copy()
        for q in range(2):
            if axis=='Y':x.sdg(q)
            if axis!='Z':x.h(q)
        terms.append(z_expectation(executor,x,[0,1],shots,seed+k))
    value=(1-terms[0]['expectation']+terms[1]['expectation']-terms[2]['expectation'])/4
    error=np.sqrt(sum(z['standard_error']**2 for z in terms))/4
    return {'witness':float(value),'standard_error':float(error),'shots':3*shots,'terms':terms}
