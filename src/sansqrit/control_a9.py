"""Analytic Frechet GRAPE, bounded pulse models and noise analysis."""
import numpy as np
from scipy.linalg import expm,expm_frechet
from scipy.optimize import minimize
from .errors import ValidationError,ResourceLimitExceeded

def _hermitian(h):
    h=np.asarray(h,complex)
    if h.ndim!=2 or h.shape[0]!=h.shape[1] or not np.isfinite(h).all() or not np.allclose(h,h.conj().T):raise ValidationError("Hermitian matrix required")
    return h

def pulse_gradient(drift,controls,amplitudes,dt,target):
    drift=_hermitian(drift);controls=[_hermitian(h) for h in controls];a=np.asarray(amplitudes,float);n=len(drift);target=np.asarray(target,complex)
    if n>16 or a.size>4096:raise ResourceLimitExceeded("pulse reference budget")
    if a.ndim!=2 or a.shape[1]!=len(controls) or not len(a) or not controls or any(h.shape!=drift.shape for h in controls) or target.shape!=drift.shape or not np.allclose(target.conj().T@target,np.eye(n)) or not np.isfinite(a).all() or not np.isfinite(dt) or dt<=0:raise ValidationError("invalid pulse controls")
    matrices=[-1j*dt*(drift+sum(v*h for v,h in zip(row,controls))) for row in a]
    steps=[expm(m) for m in matrices];prefix=[np.eye(n,dtype=complex)]
    for u in steps:prefix.append(u@prefix[-1])
    suffix=[None]*(len(a)+1);suffix[-1]=np.eye(n,dtype=complex)
    for j in range(len(a)-1,-1,-1):suffix[j]=suffix[j+1]@steps[j]
    overlap=np.trace(target.conj().T@prefix[-1])/n
    g=np.zeros_like(a)
    for j,m in enumerate(matrices):
        for k,h in enumerate(controls):
            du=expm_frechet(m,-1j*dt*h,compute_expm=False)
            dz=np.trace(target.conj().T@suffix[j+1]@du@prefix[j])/n
            g[j,k]=-2*np.real(np.conj(overlap)*dz)
    return float(1-abs(overlap)**2),g,prefix[-1]

def grape(drift,controls,initial,dt,target,*,bound=5.,maxiter=100):
    a=np.asarray(initial,float)
    if not np.isfinite(bound) or bound<=0 or not 1<=maxiter<=500:raise ValidationError("invalid GRAPE limits")
    start,_,_=pulse_gradient(drift,controls,a,dt,target)
    def f(x):
        cost,g,_=pulse_gradient(drift,controls,x.reshape(a.shape),dt,target);return cost,g.ravel()
    r=minimize(f,np.clip(a,-bound,bound).ravel(),jac=True,method='L-BFGS-B',bounds=[(-bound,bound)]*a.size,options={'maxiter':maxiter})
    cost,g,u=pulse_gradient(drift,controls,r.x.reshape(a.shape),dt,target)
    return {'amplitudes':r.x.reshape(a.shape),'initial_fidelity':1-start,'fidelity':1-cost,'unitary':u,'iterations':r.nit,'converged':bool(r.success),'message':str(r.message)}

def drag_envelope(times,amplitude,sigma,center,beta):
    t=np.asarray(times,float)
    if not np.isfinite(t).all() or not np.isfinite([amplitude,sigma,center,beta]).all() or sigma<=0:raise ValidationError("invalid pulse envelope")
    x=amplitude*np.exp(-.5*((t-center)/sigma)**2);return x+1j*beta*(-(t-center)/sigma**2*x)

def coherent_error(axis,angle):
    from .quantum.matrices import gate_matrix
    if axis not in 'XYZ' or len(axis)!=1 or not np.isfinite(angle):raise ValidationError("invalid rotation")
    return expm(-.5j*angle*gate_matrix(axis,(),1))

def telegraph_noise(samples,dt,rate,amplitude=1.,seed=0):
    if type(samples)!=int or not 1<=samples<=1000000 or not np.isfinite([dt,rate,amplitude]).all() or dt<=0 or rate<0:raise ValidationError("invalid telegraph settings")
    rng=np.random.default_rng(seed);flip=rng.random(samples-1)<-np.expm1(-2*rate*dt)/2
    return amplitude*np.r_[1,(-1.)**np.cumsum(flip)]*rng.choice([-1,1])

def noise_spectrum(samples,dt):
    x=np.asarray(samples,float)
    if x.ndim!=1 or len(x)<2 or not np.isfinite(x).all() or not np.isfinite(dt) or dt<=0:raise ValidationError("invalid time series")
    y=np.fft.rfft(x-x.mean());p=dt/len(x)*abs(y)**2
    if len(x)%2==0:p[1:-1]*=2
    else:p[1:]*=2
    return np.fft.rfftfreq(len(x),dt),p

def filter_function(toggles,dt,frequencies):
    y=np.asarray(toggles,float);f=np.asarray(frequencies,float)
    if y.ndim!=1 or f.ndim!=1 or not np.isfinite(y).all() or not np.isfinite(f).all() or dt<=0 or not np.isfinite(dt) or y.size*f.size>2_000_000:raise ValidationError("invalid filter inputs")
    # exact integral of piecewise-constant toggling sequence
    t=(np.arange(len(y))+.5)*dt
    response=(np.exp(2j*np.pi*f[:,None]*t)@y)*dt*np.sinc(f*dt)
    return abs(response)**2
