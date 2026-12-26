"""Bounded Hamiltonian simulation, measurement and noise mitigation research tools."""
from __future__ import annotations
from itertools import product
import math
import numpy as np
from ..errors import ValidationError, ResourceLimitExceeded
from .circuit_ir import CircuitIR
from .observables import PauliSum
from .simulator import StatevectorSimulator
from .matrices import pauli_string_matrix

def pauli_evolution(label,angle):
    """Circuit implementing exp(-i angle P) exactly, for a single Pauli word."""
    if not label or set(label)-set("IXYZ") or not math.isfinite(angle):raise ValidationError("invalid Pauli evolution")
    c=CircuitIR(len(label));active=[]
    for q,p in enumerate(reversed(label)):
        if p=="I":continue
        active.append(q)
        if p=="X":c.h(q)
        elif p=="Y":c.sdg(q);c.h(q)
    if not active:c.global_phase=-angle;return c
    for q in active[:-1]:c.cx(q,active[-1])
    c.rz(2*angle,active[-1])
    for q in reversed(active[:-1]):c.cx(q,active[-1])
    for q,p in enumerate(reversed(label)):
        if p=="X":c.h(q)
        elif p=="Y":c.h(q);c.s(q)
    return c

def trotter_evolution(hamiltonian,time,*,steps=1,order=1):
    """First or symmetric second-order product formula; convergence not guaranteed at fixed steps."""
    if not isinstance(hamiltonian,PauliSum) or not math.isfinite(time) or not isinstance(steps,int) or steps<1 or order not in {1,2}:raise ValidationError("invalid evolution parameters")
    if steps*len(hamiltonian.terms)*max(1,hamiltonian.n_qubits)*12>1000000:raise ResourceLimitExceeded("evolution gate budget exceeded")
    c=CircuitIR(hamiltonian.n_qubits)
    terms=list(hamiltonian.terms.items())
    for _ in range(steps):
        seq=terms if order==1 else terms+list(reversed(terms))
        scale=time/steps/(2 if order==2 else 1)
        for label,v in seq:
            p=pauli_evolution(label,v*scale)
            c.instructions.extend(p.instructions);c.global_phase+=p.global_phase
    return c

def _rotated(c,basis):
    out=c.copy()
    for q,p in enumerate(reversed(basis)):
        if p=="X":out.h(q)
        elif p=="Y":out.sdg(q);out.h(q)
    return out

def _check_measure(c,shots,max_qubits):
    if c.n_qubits>max_qubits or not isinstance(shots,int) or not 1<=shots<=100000:raise ResourceLimitExceeded("measurement budget exceeded")
    if not c.is_bound() or any(not i.is_gate or i.condition is not None for i in c):raise ValidationError("expected bound gate-only preparation")

def state_tomography(c,*,shots=1024,seed=0,max_qubits=4):
    """All Pauli words via independently sampled basis measurements; PSD projection."""
    _check_measure(c,shots,min(max_qubits,5));n=c.n_qubits;rng=np.random.default_rng(seed)
    rho=np.zeros((1<<n,1<<n),complex);expectations={}
    for basis in product("IXYZ",repeat=n):
        label="".join(basis)
        if set(label)=={"I"}:v=1.
        else:
            counts=StatevectorSimulator(seed=int(rng.integers(2**31))).run(_rotated(c,label),shots)
            v=sum(count*((-1)**sum(bit=="1" and p!="I" for bit,p in zip(key,label))) for key,count in counts.items())/shots
        expectations[label]=float(v);rho+=v*pauli_string_matrix(label)
    rho/=1<<n
    eigen,vec=np.linalg.eigh(rho);clipped=np.maximum(eigen,0);psd=(vec*(clipped/clipped.sum()))@vec.conj().T
    return {"density":psd,"raw_density":rho,"expectations":expectations,"shots":shots*(4**n-1),"seed":seed,"projection_norm":float(np.linalg.norm(psd-rho))}

def classical_shadows(c,labels,*,shots=3000,seed=0):
    """Random local Pauli measurements; unbiased linear shadow estimates and estimated SE."""
    _check_measure(c,shots,8);n=c.n_qubits;labels=tuple(labels)
    if len(labels)>256 or any(len(p)!=n or set(p)-set("IXYZ") for p in labels):raise ValidationError("invalid Pauli labels")
    rng=np.random.default_rng(seed);bases=rng.choice(list("XYZ"),size=(shots,n))
    grouped={}
    for row in bases:
        key="".join(row);grouped[key]=grouped.get(key,0)+1
    if len(grouped)*(1<<n)>2_000_000:raise ResourceLimitExceeded("shadow circuit budget exceeded")
    sums=dict.fromkeys(labels,0.);squares=dict.fromkeys(labels,0.)
    for basis,m in grouped.items():
        counts=StatevectorSimulator(seed=int(rng.integers(2**31))).run(_rotated(c,basis),m)
        active={p:[i for i,v in enumerate(p) if v!="I"] for p in labels}
        for p,inds in active.items():
            if any(p[i]!=basis[i] for i in inds):continue
            factor=3**len(inds)
            sums[p]+=factor*sum(v*(-1)**sum(key[i]=="1" for i in inds) for key,v in counts.items())
            squares[p]+=factor*factor*m
    return {p:{"mean":sums[p]/shots,"standard_error":math.sqrt(max(0,squares[p]-sums[p]**2/shots)/max(1,shots-1)/shots),"shots":shots} for p in labels}

def mitigate_readout(observed,assignment,*,condition_limit=1e6):
    """Invert a calibrated column-stochastic assignment matrix with simplex projection."""
    a=np.asarray(assignment,float);p=np.asarray(observed,float)
    if p.ndim!=1 or a.shape!=(len(p),len(p)) or len(p)>1024 or not np.isfinite(a).all() or not np.isfinite(p).all() or (a<0).any() or (p<0).any() or p.sum()<=0 or not np.allclose(a.sum(0),1):raise ValidationError("invalid calibration or observations")
    cond=float(np.linalg.cond(a))
    if not math.isfinite(cond) or cond>condition_limit:raise ValidationError("ill-conditioned readout calibration")
    raw=np.linalg.solve(a,p/p.sum())
    sorted_v=np.sort(raw)[::-1];css=np.cumsum(sorted_v)-1;idx=np.nonzero(sorted_v-css/np.arange(1,len(raw)+1)>0)[0][-1]
    projected=np.maximum(raw-css[idx]/(idx+1),0.)
    return {"probabilities":projected,"raw":raw,"condition_number":cond,"residual":float(np.linalg.norm(a@projected-p/p.sum()))}

def zero_noise_extrapolation(scales,expectations,*,degree=1):
    """Fit caller-provided expectation measurements to a polynomial, evaluate at zero noise."""
    x=np.asarray(scales,float);y=np.asarray(expectations,float)
    if x.ndim!=1 or y.shape!=x.shape or not 1<=degree<=3 or len(x)<=degree or len(set(x))!=len(x) or (x<=0).any() or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValidationError("invalid extrapolation measurements")
    design=np.vander(x,degree+1,increasing=True)
    cond=np.linalg.cond(design)
    if cond>1e8:raise ValidationError("ill-conditioned extrapolation")
    coeff=np.linalg.lstsq(design,y,rcond=None)[0]
    return {"estimate":float(coeff[0]),"residual":float(np.linalg.norm(design@coeff-y)),"condition_number":float(cond),"coefficients":coeff.tolist(),"degree":degree}

def continuous_quantum_walk(adjacency,time,*,start=0):
    """Exact bounded continuous-time walk on a Hermitian adjacency Hamiltonian."""
    from scipy.linalg import expm
    a=np.asarray(adjacency,complex)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or a.shape[0]>256 or not 0<=start<len(a) or not math.isfinite(time) or not np.isfinite(a).all() or not np.allclose(a,a.conj().T):raise ValidationError("invalid walk Hamiltonian")
    state=expm(-1j*time*a)[:,start]
    return {"state":state,"probabilities":np.abs(state)**2,"method":"exact classical matrix exponential"}

def adjoint_gradient(circuit,observable,values,*,max_qubits=12):
    """Analytic reverse-statevector differentiation of supported single-angle gates.
    Uses two reverse states, not a tape of all forward states. Returns GradientResult.
    """
    from .gradients import GradientResult,_values_map
    from .parameters import ParameterExpression
    from .circuit_ir import Instruction
    from .simulator import apply_matrix,instruction_matrix
    from .matrices import SHIFT_RULE_GATES
    if circuit.n_qubits>min(max_qubits,12):raise ResourceLimitExceeded("adjoint qubit limit")
    if observable.n_qubits!=circuit.n_qubits or any(not i.is_gate or i.condition is not None for i in circuit):raise ValidationError("expect bound-compatible gate-only circuit and matching observable")
    n=circuit.n_qubits;params=circuit.parameters;vmap=_values_map(circuit,values)
    if set(vmap)!=set(params) or not np.isfinite(list(vmap.values())).all():raise ValidationError("invalid parameter bindings")
    numeric=circuit.bind(vmap,strict=True)
    psi=StatevectorSimulator(max_qubits=max_qubits).statevector(numeric)
    # remove global phase; it cancels in expectations
    psi*=np.exp(-1j*numeric.global_phase)
    lam=np.zeros_like(psi)
    # Pauli apply without full observable materialization
    single={"X":np.array([[0,1],[1,0]]),"Y":np.array([[0,-1j],[1j,0]]),"Z":np.diag([1,-1])}
    for label,coef in observable.terms.items():
        term=psi.copy()
        for q,p in enumerate(reversed(label)):
            if p!="I":term=apply_matrix(term,n,single[p],(q,))
        lam+=coef*term
    grad=np.zeros(len(params))
    for symbolic,gate in zip(reversed(circuit.instructions),reversed(numeric.instructions)):
        u=instruction_matrix(gate);before=apply_matrix(psi,n,u.conj().T,gate.qubits)
        if symbolic.parameters:
            if gate.name not in SHIFT_RULE_GATES or len(gate.params)!=1:raise ValidationError(f"adjoint derivative unsupported: {gate.name}")
            prm=symbolic.params[0];angle=gate.params[0]
            plus=Instruction(gate.name,gate.qubits,(angle+math.pi/2,))
            minus=Instruction(gate.name,gate.qubits,(angle-math.pi/2,))
            divisor=2 if gate.name in {"Phase","U1"} else 2*math.sqrt(2)
            du=(instruction_matrix(plus)-instruction_matrix(minus))/divisor
            d=float(2*np.real(np.vdot(lam,apply_matrix(before,n,du,gate.qubits))))
            for j,p in enumerate(params):
                if isinstance(prm,ParameterExpression) and p in prm.parameters:grad[j]+=d*prm.diff(p).evaluate(vmap)
        psi=before;lam=apply_matrix(lam,n,u.conj().T,gate.qubits)
    return GradientResult(grad,params,"adjoint",1)

def noisy_density(c,*,depolarizing=0.,amplitude_damping=0.,max_qubits=6):
    """Exact small density-matrix channel model after each touched wire.
    Depolarizing convention: (1-p)rho + p/3*(XrhoX+YrhoY+ZrhoZ).
    """
    from .simulator import apply_matrix,instruction_matrix
    _check_measure(c,1,min(max_qubits,6))
    if not np.isfinite([depolarizing,amplitude_damping]).all() or not 0<=depolarizing<=1 or not 0<=amplitude_damping<=1:raise ValidationError("invalid noise probability")
    n=c.n_qubits;d=1<<n;rho=np.zeros((d,d),complex);rho[0,0]=1
    def transform(r,m,qs):
        l=np.column_stack([apply_matrix(r[:,j],n,m,qs) for j in range(d)])
        return np.column_stack([apply_matrix(l.conj().T[:,j],n,m,qs) for j in range(d)]).conj().T
    if len(c)*d*d>2_000_000:raise ResourceLimitExceeded("density work budget exceeded")
    dep=[np.sqrt(1-depolarizing)*np.eye(2)]+[np.sqrt(depolarizing/3)*a for a in [np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]]
    g=amplitude_damping;damp=[np.diag([1,np.sqrt(1-g)]),np.array([[0,np.sqrt(g)],[0,0]])]
    for gate in c:
        rho=transform(rho,instruction_matrix(gate),gate.qubits)
        for q in gate.qubits:
            if depolarizing:rho=sum(transform(rho,a,(q,)) for a in dep)
            if g:rho=sum(transform(rho,a,(q,)) for a in damp)
    return {"density":rho,"probabilities":np.real(np.diag(rho)),"trace":float(np.trace(rho).real),"model":"local synthetic gate noise"}
