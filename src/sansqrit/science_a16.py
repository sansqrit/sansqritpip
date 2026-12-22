"""Independent small-system numerical references, explicit resource limits."""
from __future__ import annotations
from itertools import combinations,islice
from math import comb
import time
import numpy as np
from scipy.linalg import expm
from .errors import ValidationError, ResourceLimitExceeded
from .quantum.circuit_ir import CircuitIR
from .quantum.parameters import Parameter
from .quantum.observables import PauliSum
from .quantum.advanced import adjoint_gradient,trotter_evolution
from .quantum.gradients import parameter_shift_gradient,finite_difference_gradient,_values_map
from .quantum.matrices import SHIFT_RULE_GATES

def lindblad_piecewise(initial,segments,*,max_dimension=16,max_segments=128):
    """Piecewise-constant GKSL evolution, exact matrix exponential per segment.
    Column-major vec; jump operators include sqrt(rate). No continuous-time
    interpolation, large-system, or hardware prediction claim.
    """
    rho=np.asarray(initial,complex)
    if rho.ndim!=2 or rho.shape[0]!=rho.shape[1] or not 1<=len(rho)<=min(max_dimension,16):raise ResourceLimitExceeded("density dimension")
    d=len(rho);identity=np.eye(d)
    def validate(r):
        if not np.isfinite(r).all() or not np.allclose(r,r.conj().T,atol=1e-10,rtol=0) or abs(np.trace(r)-1)>1e-9 or np.linalg.eigvalsh(r).min() < -1e-9:raise ValidationError("invalid density")
    validate(rho)
    times=[0.];reports=[]
    for index,seg in enumerate(islice(iter(segments),max_segments+1)):
        if index>=max_segments or index>=128:raise ResourceLimitExceeded("segment budget")
        dt,H,jumps=seg;H=np.asarray(H,complex)
        if not np.isfinite(dt) or dt<0 or H.shape!=(d,d) or not np.isfinite(H).all() or not np.allclose(H,H.conj().T,atol=1e-10,rtol=0):raise ValidationError("invalid Hamiltonian/time")
        L=-1j*(np.kron(identity,H)-np.kron(H.T,identity))
        for j,A in enumerate(islice(iter(jumps),33)):
            if j>=32:raise ResourceLimitExceeded("jump count")
            A=np.asarray(A,complex)
            if A.shape!=(d,d) or not np.isfinite(A).all():raise ValidationError("invalid jump operator")
            D=A.conj().T@A
            L+=np.kron(A.conj(),A)-.5*(np.kron(identity,D)+np.kron(D.T,identity))
        rho=(expm(dt*L)@rho.flatten(order="F")).reshape((d,d),order="F")
        validate(rho);times.append(times[-1]+dt)
        reports.append({"time":times[-1],"trace_error":float(abs(np.trace(rho)-1)),"min_eigenvalue":float(np.linalg.eigvalsh(rho).min()),"purity":float(np.trace(rho@rho).real)})
    return {"density":rho,"segments":reports,"liouvillian_dimension":d*d,"scope":"piecewise-constant dense GKSL reference"}

def verified_trotter(h,t,*,tolerance=1e-3,max_steps=512,order=2):
    if not isinstance(h,PauliSum) or not 1<=h.n_qubits<=6 or len(h.terms)>64 or not np.isfinite(t) or not 0<tolerance<1 or type(max_steps)!=int or not 1<=max_steps<=512 or order not in (1,2):raise ValidationError("bounded Trotter parameters")
    H=h.to_matrix()
    if not np.isfinite(H).all():raise ValidationError("Hamiltonian not finite")
    exact=expm(-1j*t*H);steps=1;history=[]
    while steps<=max_steps:
        start=time.perf_counter();c=trotter_evolution(h,t,steps=steps,order=order)
        if len(c)>100000:raise ResourceLimitExceeded("Trotter operation budget")
        u=c.unitary_matrix(max_qubits=6);err=float(np.linalg.norm(exact-u,2))
        history.append({"steps":steps,"error_operator_norm":err,"gates":len(c),"seconds":time.perf_counter()-start})
        if err<=tolerance:return {"circuit":c,"steps":steps,"error_operator_norm":err,"history":history,"tolerance":tolerance}
        steps*=2
    raise ResourceLimitExceeded("Trotter approximation tolerance not achieved within step budget")

def gradient_report(c,observable,values,*,method="auto",verify=True):
    """Explicit analytic eligibility, finite-difference opt-in and cost accounting."""
    if not isinstance(c,CircuitIR) or not isinstance(observable,PauliSum) or c.n_qubits!=observable.n_qubits or not 1<=c.n_qubits<=10 or len(c)>2048 or len(c.parameters)>64 or len(observable.terms)>256 or any(not i.is_gate or i.condition for i in c):raise ValidationError("gradient workload")
    if method not in ("auto","adjoint","parameter_shift","finite_difference"):raise ValidationError("gradient method")
    vals=_values_map(c,values)
    if set(vals)!=set(c.parameters) or not np.isfinite(list(vals.values())).all():raise ValidationError("gradient bindings")
    if type(verify)!=bool:raise ValidationError("verify flag")
    unsupported=sorted({i.name for i in c if i.parameters and (i.name not in SHIFT_RULE_GATES or len(i.params)!=1)})
    occurrences=sum(sum(isinstance(p,Parameter) or hasattr(p,"parameters") and bool(p.parameters) for p in i.params) for i in c)
    if method=="auto" and unsupported:raise ValidationError("analytic method unsupported; explicitly choose finite_difference")
    if method in ("adjoint","parameter_shift") and unsupported:raise ValidationError("analytic derivative unsupported for "+", ".join(unsupported))
    chosen="adjoint" if method=="auto" else method
    f={"adjoint":adjoint_gradient,"parameter_shift":lambda *a:parameter_shift_gradient(*a,method="parameter_shift"),"finite_difference":finite_difference_gradient}[chosen]
    start=time.perf_counter();result=f(c,observable,vals);elapsed=time.perf_counter()-start
    comparison=None
    if verify:
        other=finite_difference_gradient(c,observable,vals) if chosen=="parameter_shift" or unsupported else parameter_shift_gradient(c,observable,vals,method="parameter_shift")
        comparison={"method":other.method,"max_error":float(np.max(np.abs(result.gradient-other.gradient),initial=0)),"evaluations":other.evaluations}
        if comparison["max_error"]>1e-5:raise ValidationError("gradient mismatch")
    return {"gradient":result.gradient,"method":chosen,"reason":"eligible single-angle analytic reverse pass" if method=="auto" else "explicit caller selection","evaluations":result.evaluations,"angle_occurrences":occurrences,"seconds":elapsed,"comparison":comparison,"statevector_bytes":16*(1<<c.n_qubits),"tape_statevector_bytes_estimate":16*(1<<c.n_qubits)*(len(c)+1),"scope":"exact dense expectation derivatives or explicitly selected finite difference; allocation estimates exclude scratch"}

def plateau_experiment(widths=(2,4,6),*,samples=32,depth=3,seed=0):
    """Seeded gradient variance diagnostic. Percentile bootstrap intervals for
    finite sample variance; not a universal barren plateau proof.
    """
    widths=list(islice(iter(widths),9))
    if not 1<=len(widths)<=8 or any(type(n)!=int or not 1<=n<=8 for n in widths) or type(samples)!=int or not 8<=samples<=256 or type(depth)!=int or not 1<=depth<=8:raise ValidationError("diagnostic bounds")
    rng=np.random.default_rng(seed);outputs=[]
    for n in widths:
        p=Parameter("theta");c=CircuitIR(n);c.ry(p,0)
        # Symbolic parameters on every layer make ensemble reproducible.
        for l in range(depth):
            for q in range(n):
                c.ry(Parameter(f"ry_{l}_{q}"),q);c.rz(Parameter(f"rz_{l}_{q}"),q)
            for q in range(n-1):c.cx(q,q+1)
        o=PauliSum(n,{"Z"+"I"*(n-1):1.})
        gradients=[];k=c.parameters.index(p);t=time.perf_counter()
        for _ in range(samples):
            x=rng.uniform(-np.pi,np.pi,len(c.parameters))
            gradients.append(float(adjoint_gradient(c,o,x).gradient[k]))
        g=np.array(gradients);v=float(np.var(g,ddof=1));boot=rng.choice(g,size=(400,samples),replace=True).var(axis=1,ddof=1)
        outputs.append({"width":n,"circuit":c.to_dict(),"gradients":gradients,"mean":float(g.mean()),"variance":v,"variance_95_bootstrap_interval":np.quantile(boot,[.025,.975]).tolist(),"seconds":time.perf_counter()-t})
    return {"samples":samples,"depth":depth,"seed":seed,"results":outputs}

def gaussian_number_conserving(unitary,occupied,*,max_amplitudes=100000):
    """Number-conserving fermionic Gaussian / Slater determinant reference.
    U acts on single-particle creation operators. Occupation basis uses mode q
    as bit q; antisymmetric amplitudes are determinants of minors.
    """
    U=np.asarray(unitary,complex)
    if U.ndim!=2 or U.shape[0]!=U.shape[1] or not 1<=len(U)<=64 or not np.isfinite(U).all():raise ValidationError("orbital unitary shape")
    n=len(U);occ=tuple(occupied)
    if any(type(k)!=int or not 0<=k<n for k in occ) or tuple(sorted(set(occ)))!=occ:raise ValidationError("sorted unique occupations required")
    if not np.allclose(U.conj().T@U,np.eye(n),atol=1e-10,rtol=0):raise ValidationError("not unitary")
    if comb(n,len(occ))>max_amplitudes or comb(n,len(occ))>100000:raise ResourceLimitExceeded("Fock support budget")
    A=U[:,occ];amplitudes={sum(1<<q for q in rows):complex(np.linalg.det(A[list(rows),:])) for rows in combinations(range(n),len(occ))}
    norm=sum(abs(v)**2 for v in amplitudes.values())
    if not np.isclose(norm,1,atol=1e-9,rtol=0):raise ValidationError("Slater norm mismatch")
    return {"amplitudes":amplitudes,"occupation":np.sum(abs(A)**2,axis=1),"correlation":A@A.conj().T,"norm":norm,"representation_bytes":A.nbytes,"scope":"number-conserving Gaussian states; no general interacting fermion simulator"}
