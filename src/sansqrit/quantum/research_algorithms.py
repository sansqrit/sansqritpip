"""Bounded algorithm/reference primitives with explicit classical baselines."""
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from ..errors import ValidationError,ResourceLimitExceeded
from .simulator import StatevectorSimulator
from .observables import PauliSum

def vqd(hamiltonian,ansatz,*,states=2,penalty=10.,restarts=3,seed=0,maxiter=200):
    """Variational deflation: minimize energy plus overlap penalties sequentially."""
    if ansatz.n_qubits>8 or len(ansatz.parameters)>32 or not 1<=states<=min(4,1<<ansatz.n_qubits) or not 1<=restarts<=8 or not 1<=maxiter<=1000:raise ResourceLimitExceeded("VQD budget")
    if not isinstance(hamiltonian,PauliSum) or hamiltonian.n_qubits!=ansatz.n_qubits or not np.isfinite(penalty) or penalty<=0 or any(not i.is_gate or i.condition for i in ansatz):raise ValidationError("invalid VQD inputs")
    if not ansatz.parameters:raise ValidationError("VQD requires parameterized ansatz")
    h=hamiltonian.to_matrix(max_qubits=8);rng=np.random.default_rng(seed);sim=StatevectorSimulator(max_qubits=8)
    prior=[];records=[];p=ansatz.parameters;evals=0
    def state(x):return sim.statevector(ansatz.bind(dict(zip(p,x)),strict=True))
    for j in range(states):
        def objective(x):
            nonlocal evals
            evals+=1;v=state(x)
            return float(np.vdot(v,h@v).real+penalty*sum(abs(np.vdot(w,v))**2 for w in prior))
        candidates=[minimize(objective,rng.uniform(-np.pi,np.pi,len(p)),method="BFGS",options={"maxiter":maxiter}) for _ in range(restarts)]
        opt=min(candidates,key=lambda o:o.fun);v=state(opt.x);overlaps=[float(abs(np.vdot(w,v))**2) for w in prior]
        records.append({"energy":float(np.vdot(v,h@v).real),"parameters":opt.x,"overlaps":overlaps,"objective":float(opt.fun),"optimizer_success":bool(opt.success)})
        prior.append(v)
    return {"states":records,"evaluations":evals,"exact_reference":np.linalg.eigvalsh(h)[:states],"penalty":penalty,"method":"statevector variational deflation; no convergence guarantee"}

def imaginary_time_reference(hamiltonian,state,t):
    h=np.asarray(hamiltonian,complex);v=np.asarray(state,complex)
    if h.ndim!=2 or h.shape[0]!=h.shape[1] or len(h)>256 or v.shape!=(len(h),) or not np.isfinite(h).all() or not np.isfinite(v).all() or not np.allclose(h,h.conj().T) or not np.isfinite(t) or t<0 or not np.isclose(np.linalg.norm(v),1):raise ValidationError("invalid imaginary-time inputs")
    # shift spectrum for stable exponentiation; normalization removes shift
    w,q=np.linalg.eigh(h);a=q.conj().T@v;nonzero=np.abs(a)>0
    log=np.full(len(a),-np.inf);log[nonzero]=np.log(abs(a[nonzero]))-t*(w[nonzero]-w.min())
    peak=log.max()
    if not np.isfinite(peak):raise ValidationError("imaginary-time underflow")
    coeff=np.zeros_like(a);coeff[nonzero]=a[nonzero]/abs(a[nonzero])*np.exp(log[nonzero]-peak)
    out=q@coeff;out/=np.linalg.norm(out)
    return {"state":out,"energy":float(np.vdot(out,h@out).real),"method":"classical spectral imaginary-time reference"}

def block_encoding(matrix,*,scale=None):
    """Hermitian dilation U=[[A/s,sqrt(I-A²/s²)],[sqrt(...),-A/s]]."""
    a=np.asarray(matrix,complex)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or not 1<=len(a)<=32 or not np.isfinite(a).all() or not np.allclose(a,a.conj().T):raise ValidationError("bounded Hermitian matrix required")
    w,q=np.linalg.eigh(a);norm=float(max(abs(w)));s=float(scale if scale is not None else max(norm,1.))
    if not np.isfinite(s) or s<=0 or s<norm-1e-12:raise ValidationError("scale below spectral norm")
    b=a/s;r=(q*np.sqrt(np.maximum(0,1-(w/s)**2)))@q.conj().T;u=np.block([[b,r],[r,-b]])
    if not np.allclose(u.conj().T@u,np.eye(len(u)),atol=1e-9):raise ValidationError("block encoding unitarity failed")
    return {"unitary":u,"scale":s,"block_dimension":len(a),"method":"dense Hermitian dilation"}

def symmetry_postselection(counts,checks):
    """Filter computational-basis counts using parity checks (mask,value)."""
    if not counts or not all(type(v)==int and v>=0 for v in counts.values()):raise ValidationError("invalid counts")
    widths={len(k) for k in counts}
    if len(widths)!=1 or any(not k or set(k)-{"0","1"} for k in counts):raise ValidationError("invalid bitstrings")
    n=next(iter(widths));checks=list(checks)
    if any(type(m)!=int or not 0<=m<1<<n or v not in (0,1) for m,v in checks):raise ValidationError("invalid parity checks")
    kept={k:v for k,v in counts.items() if all(((int(k,2)&m).bit_count()&1)==p for m,p in checks)}
    total=sum(counts.values());accepted=sum(kept.values())
    if not total:raise ValidationError("zero total shots")
    return {"counts":kept,"accepted":accepted,"total":total,"acceptance":accepted/total}

def maximum_likelihood_amplitude(state_prep,marked,*,powers=(0,1,2,4,8),shots=200,seed=0,grid_size=4097):
    """Sample Grover-powered states, then maximize binomial likelihood over theta.

    Classical statevector circuit emulation; dense prepared-state reflection
    is used instead of a decomposed hardware gate implementation.
    """
    from scipy.optimize import minimize_scalar
    if not 1<=state_prep.n_qubits<=12 or not state_prep.is_bound() or any(not i.is_gate or i.condition for i in state_prep):raise ValidationError("bounded gate-only preparation required")
    d=1<<state_prep.n_qubits;marked=set(marked);powers=tuple(powers)
    if not marked or any(type(i)!=int or not 0<=i<d for i in marked) or not powers or 0 not in powers or len(set(powers))!=len(powers) or any(type(k)!=int or not 0<=k<=256 for k in powers) or type(shots)!=int or not 1<=shots<=100000 or not 1025<=grid_size<=32769:raise ValidationError("invalid amplitude estimation settings")
    a=StatevectorSimulator(max_qubits=12).statevector(state_prep);mask=np.zeros(d,bool);mask[list(marked)]=True;sign=np.where(mask,-1.,1.)
    rng=np.random.default_rng(seed);v=a.copy();counts={};last=0
    for k in sorted(powers):
        for _ in range(k-last):
            w=sign*v;v=2*a*np.vdot(a,w)-w
        last=k;p=float(np.clip(np.sum(abs(v[mask])**2),0,1));counts[k]=int(rng.binomial(shots,p))
    ks=np.array(sorted(powers));success=np.array([counts[k] for k in ks]);freq=2*ks+1
    def loss(theta):
        p=np.clip(np.sin(np.asarray(theta)[...,None]*freq)**2,1e-15,1-1e-15)
        return -np.sum(success*np.log(p)+(shots-success)*np.log1p(-p),axis=-1)
    grid=np.linspace(0,np.pi/2,grid_size);vals=loss(grid);idx=int(np.argmin(vals))
    l=max(0,idx-1);r=min(grid_size-1,idx+1);opt=minimize_scalar(loss,bounds=(grid[l],grid[r]),method="bounded",options={"xatol":1e-12})
    theta=min([grid[idx],float(opt.x)],key=loss)
    return {"probability":float(np.sin(theta)**2),"exact_preparation_probability":float(np.sum(abs(a[mask])**2)),"counts":counts,"shots_per_power":shots,"grover_queries":int(sum(powers)*shots),"seed":seed,"method":"Grover-powered statevector sampling and grid-refined maximum likelihood; possible aliasing/finite-shot error"}
