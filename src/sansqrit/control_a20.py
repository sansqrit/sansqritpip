"""Bounded pulse and adiabatic experiments with independent numerical checks."""
import math,time
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize_scalar
from .errors import ValidationError,ResourceLimitExceeded
from .dynamics_a19 import verified_evolution
from .control_a9 import grape,pulse_gradient,drag_envelope
from .dynamics_a8 import piecewise_evolution
X=np.array([[0,1],[1,0]],complex);Y=np.array([[0,-1j],[1j,0]],complex);Z=np.diag([1.,-1.])

def echo_experiment(detuning,wait,pulse_seconds):
    """Finite resonant square X pulses include continuous detuning.
    Sequence free half, finite X, free half, finite X, vs equal elapsed idle.
    Numerical GKSL vs exact piecewise exponential. Pulses not instantaneous."""
    if not np.isfinite([detuning,wait,pulse_seconds]).all() or wait<=0 or pulse_seconds<=0 or not 0<wait+pulse_seconds<=100:raise ValidationError("echo durations")
    rho=np.array([[.5,.5],[.5,.5]],complex);free=detuning*Z/2;drive=free+np.pi/pulse_seconds*X/2
    seq=[(wait/2,free),(pulse_seconds,drive),(wait/2,free),(pulse_seconds,drive)]
    state=rho.copy();work=0;err=0.
    for dt,h in seq:
        r=verified_evolution(state,[0,dt],[h,h]);state=r["density"];work+=r["evaluations"];err=max(err,r["refinement_error"])
    u=piecewise_evolution(seq);ref=u@rho@u.conj().T;idle=expm(-1j*free*(wait+2*pulse_seconds));idle=idle@rho@idle.conj().T
    return {"echo_fidelity":float(np.trace(rho@state).real),"idle_fidelity":float(np.trace(rho@idle).real),
            "reference_error":float(np.linalg.norm(state-ref)),"refinement_error":err,"trace_error":float(abs(np.trace(state)-1)),
            "minimum_eigenvalue":float(np.linalg.eigvalsh(state).min()),"evaluations":work,"seconds":wait+2*pulse_seconds,
            "pulse_seconds":pulse_seconds,"detuning_rad_per_second":detuning,"scope":"finite square pulse echo in ideal one-qubit detuning model"}

def grape_benchmark(*,seed=1,steps=8,dt=.25):
    """Two-axis control with drift; Frechet gradient compared to central
    differences and optimizer target fidelity checked by independent product."""
    if type(steps)!=int or not 2<=steps<=32 or not np.isfinite(dt) or dt<=0:raise ValidationError("GRAPE fixture")
    rng=np.random.default_rng(seed);drift=.22*Z;controls=[X/2,Y/2];target=expm(-1j*(X+Y)*.55);initial=rng.normal(0,.3,(steps,2));t=time.perf_counter()
    cost,g,_=pulse_gradient(drift,controls,initial,dt,target);fd=np.zeros_like(g);eps=1e-6
    for i,j in np.ndindex(g.shape):
        a=initial.copy();b=initial.copy();a[i,j]+=eps;b[i,j]-=eps
        fd[i,j]=(pulse_gradient(drift,controls,a,dt,target)[0]-pulse_gradient(drift,controls,b,dt,target)[0])/(2*eps)
    r=grape(drift,controls,initial,dt,target,bound=5,maxiter=100)
    u=piecewise_evolution([(dt,drift+sum(x*h for x,h in zip(row,controls))) for row in r["amplitudes"]])
    return {"initial_fidelity":1-cost,"optimized_fidelity":r["fidelity"],"independent_fidelity":float(abs(np.trace(target.conj().T@u)/2)**2),"max_gradient_error":float(np.max(abs(g-fd))),"unitary_error":float(np.linalg.norm(u.conj().T@u-np.eye(2))),"propagator_error":float(np.linalg.norm(u-r["unitary"])),"iterations":r["iterations"],"converged":r["converged"],"steps":steps,"dt":dt,"seed":seed,"seconds":time.perf_counter()-t,"scope":"synthetic bounded two-axis unitary control, no hardware or calibrated physics"}

def drag_experiment(*,anharmonicity=-8.,duration=2.,steps=160):
    """Three-level anharmonic oscillator, Gaussian plus derivative quadrature.
    Search beta against excitation target and leakage; refine midpoint product.
    Arbitrary time units (hbar=1), no device calibration."""
    from scipy.special import erf
    if not np.isfinite([anharmonicity,duration]).all() or not -100<=anharmonicity<0 or not .2<=duration<=10 or type(steps)!=int or not 40<=steps<=512:raise ValidationError("DRAG fixture bounds")
    sig=duration/6;area=sig*np.sqrt(2*np.pi)*erf(duration/(2*np.sqrt(2)*sig));amp=np.pi/area
    a=np.diag(np.sqrt([1.,2.]),1);drift=np.diag([0.,0.,anharmonicity]);target=np.array([0,1,0])
    def run(beta,n):
        dt=duration/n;t=(np.arange(n)+.5)*dt;envelope=drag_envelope(t,amp,sig,duration/2,beta)
        v=np.array([1,0,0],complex)
        for z in envelope:
            h=drift+(z*a.conj().T+z.conjugate()*a)/2;v=expm(-1j*dt*h)@v
        return v
    baseline=run(0.,steps);res=minimize_scalar(lambda beta:1-abs(run(beta,steps)[1])**2,bounds=(-2/abs(anharmonicity),2/abs(anharmonicity)),method="bounded",options={"xatol":1e-5,"maxiter":60})
    opt=run(res.x,steps);fine=run(res.x,2*steps)
    return {"beta":float(res.x),"baseline_leakage":float(abs(baseline[2])**2),"optimized_leakage":float(abs(fine[2])**2),"baseline_excited_probability":float(abs(baseline[1])**2),"optimized_excited_probability":float(abs(fine[1])**2),"refinement_l2":float(np.linalg.norm(fine-opt)),"norm_error":float(abs(np.vdot(fine,fine)-1)),"converged":bool(res.success),"steps":steps,"refined_steps":2*steps,"scope":"synthetic 3-level Gaussian/derivative model; not a device DRAG calibration"}

def adiabatic_experiment(start,end,duration,*,knots=32,tolerance=1e-7):
    """Linear schedule from nondegenerate initial ground state. Sampled gap
    minimum (not a continuous certified lower bound) and convergence reference."""
    a=np.asarray(start,complex);b=np.asarray(end,complex)
    if a.ndim!=2 or a.shape!=b.shape or a.shape[0]!=a.shape[1] or not 2<=len(a)<=16 or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.allclose(a,a.conj().T) or not np.allclose(b,b.conj().T) or not np.isfinite(duration) or duration<=0 or type(knots)!=int or not 2<=knots<=128:raise ValidationError("adiabatic settings")
    ea,V=np.linalg.eigh(a);eb,W=np.linalg.eigh(b)
    if ea[1]-ea[0]<1e-10:raise ValidationError("nondegenerate initial ground state required")
    ts=np.linspace(0,duration,knots);hs=np.array([a+(b-a)*(t/duration) for t in ts]);r=verified_evolution(V[:,0],ts,hs,tolerance=tolerance)
    energies=np.linalg.eigvalsh(hs);gap=float(np.min(energies[:,1]-energies[:,0]));rho=r["density"];ground=W[:,np.isclose(eb,eb[0],atol=1e-10,rtol=0)];p=float(np.trace(ground.conj().T@rho@ground).real)
    return {"ground_probability":p,"final_energy":float(np.trace(b@rho).real),"exact_ground_energy":float(eb[0]),"sampled_minimum_gap":gap,"gap_samples":knots,"duration":duration,"evaluations":r["evaluations"],"refinement_error":r["refinement_error"],"trace_error":r["max_trace_error"],"minimum_eigenvalue":r["min_eigenvalue"],"density_bytes":rho.nbytes,"scope":"dense finite linear adiabatic reference; sampled gap and refinement, not an adiabatic theorem certificate"}
