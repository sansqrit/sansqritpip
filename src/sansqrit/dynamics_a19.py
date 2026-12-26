"""Adaptive time-dependent GKSL solver and independent dynamics benchmarks."""
import math,time
import numpy as np
from scipy.integrate import solve_ivp,quad
from scipy.linalg import expm
from .errors import ValidationError,ResourceLimitExceeded
from .quantum.information import density,kraus_to_choi,choi_to_kraus,apply_channel,pauli_transfer
from .noise_a15 import idle_kraus
from .control_a9 import telegraph_noise,noise_spectrum,filter_function,coherent_error
X=np.array([[0,1],[1,0]],complex);Z=np.diag([1.,-1]);I=np.eye(2)

def evolve(initial,times,hamiltonians,*,jumps=(),rtol=1e-8,max_evaluations=200000):
    """Piecewise linear H(t) and constant Lindblad jumps, hbar=1.
    Integrate each knot interval separately; no hidden clipping/renormalization."""
    a=np.asarray(initial,complex);ts=np.asarray(times,float);hs=np.asarray(hamiltonians,complex)
    if a.ndim not in (1,2) or not 2<=a.shape[0]<=16:raise ResourceLimitExceeded("density size")
    if a.ndim==1:
        if not np.isfinite(a).all() or not np.isclose(np.vdot(a,a),1):raise ValidationError("initial vector")
        a=np.outer(a,a.conj())
    d=len(a)
    if a.shape!=(d,d) or not np.isfinite(a).all() or not np.allclose(a,a.conj().T) or abs(np.trace(a)-1)>1e-9 or np.linalg.eigvalsh(a).min() < -1e-9:raise ValidationError("initial density")
    if ts.ndim!=1 or not 2<=len(ts)<=256 or not np.isfinite(ts).all() or np.any(np.diff(ts)<=0) or hs.shape!=(len(ts),d,d) or not np.isfinite(hs).all() or not np.allclose(hs,hs.conj().transpose(0,2,1)):raise ValidationError("times and Hermitian knot Hamiltonians")
    if not 1e-12<=rtol<=1e-4 or type(max_evaluations)!=int or not 100<=max_evaluations<=2000000:raise ValidationError("integration limits")
    js=[]
    for j in jumps:
        j=np.asarray(j,complex)
        if len(js)>=32 or j.shape!=(d,d) or not np.isfinite(j).all():raise ValidationError("jump operator")
        js.append((j,j.conj().T@j))
    result=[a.copy()];calls=0;start=time.perf_counter()
    for k in range(len(ts)-1):
        left,right=ts[k:k+2];h0,h1=hs[k:k+2]
        def rhs(t,v):
            nonlocal calls
            calls+=1
            if calls>max_evaluations:raise ResourceLimitExceeded("ODE evaluation limit")
            r=v.reshape(d,d);h=h0+(h1-h0)*(t-left)/(right-left)
            dr=-1j*(h@r-r@h)
            for j,c in js:dr+=j@r@j.conj().T-.5*(c@r+r@c)
            return dr.ravel()
        sol=solve_ivp(rhs,(left,right),result[-1].ravel(),rtol=rtol,atol=rtol/100,method="DOP853",t_eval=[right])
        if not sol.success:raise ValidationError("ODE solver: "+sol.message)
        r=sol.y[:,-1].reshape(d,d)
        if not np.isfinite(r).all() or abs(np.trace(r)-1)>max(1e-9,20*rtol) or not np.allclose(r,r.conj().T,atol=max(1e-9,20*rtol)) or np.linalg.eigvalsh((r+r.conj().T)/2).min()<-max(1e-9,20*rtol):raise ValidationError("integrator violated physical tolerance")
        result.append(r)
    return {"density":result[-1],"states":np.array(result),"times":ts,"evaluations":calls,"rtol":rtol,"seconds":time.perf_counter()-start,
            "max_trace_error":max(float(abs(np.trace(r)-1)) for r in result),"min_eigenvalue":min(float(np.linalg.eigvalsh((r+r.conj().T)/2).min()) for r in result),"scope":"dense adaptive GKSL, linear H interpolation, constant jump operators"}

def verified_evolution(initial,times,hamiltonians,*,jumps=(),tolerance=1e-7):
    if not 1e-10<=tolerance<=1e-3:raise ValidationError("convergence tolerance")
    jumps=tuple(jumps);lo=evolve(initial,times,hamiltonians,jumps=jumps,rtol=max(1e-12,tolerance/10));hi=evolve(initial,times,hamiltonians,jumps=jumps,rtol=max(1e-12,tolerance/100))
    error=float(np.max(np.linalg.norm(lo["states"]-hi["states"],axis=(1,2))))
    if error>tolerance:raise ValidationError("ODE refinement did not meet convergence tolerance")
    return {**hi,"refinement_error":error,"coarse_evaluations":lo["evaluations"],"tolerance":tolerance}

def dynamics_reference(*,duration=1.7,t1=2.1,t2=2.8,ground=.8):
    """Independent Bloch solution, exact coherent integral, and channel roundtrip."""
    if not 0<duration<=100 or not 0<t1 or not 0<t2<=2*t1 or not 0<=ground<=1:raise ValidationError("physical reference parameters")
    initial=np.array([[.3,.2j],[-.2j,.7]],complex)
    lower=np.array([[0,1],[0,0]],complex)
    jumps=[np.sqrt(ground/t1)*lower,np.sqrt((1-ground)/t1)*lower.T,np.sqrt(max(0,1/t2-1/(2*t1))/2)*Z]
    ts=np.linspace(0,duration,8);det=.32
    r=verified_evolution(initial,ts,[det*Z/2]*len(ts),jumps=jumps)
    G=ground+(initial[0,0].real-ground)*np.exp(-duration/t1);off=initial[0,1]*np.exp(-duration/t2-1j*det*duration);exact=np.array([[G,off],[off.conj(),1-G]])
    ks=idle_kraus(duration,t1,t2,ground);j=kraus_to_choi(ks);back=choi_to_kraus(j)
    u=expm(-1j*det*duration*Z/2)
    r_k=u@apply_channel(initial,ks)@u.conj().T
    r_back=u@apply_channel(initial,back)@u.conj().T
    _,pt=pauli_transfer(ks)
    expected=np.diag([1,np.exp(-duration/t2),np.exp(-duration/t2),np.exp(-duration/t1)])
    expected[3,0]=(2*ground-1)*(1-np.exp(-duration/t1))
    # Linear-drive nonconstant H with analytically integrated commuting generator.
    amps=.4+.6*ts/duration
    drive=verified_evolution([1,0],ts,[x*X/2 for x in amps])
    angle=.7*duration;v=np.array([np.cos(angle/2),-1j*np.sin(angle/2)])
    coh=coherent_error("X",angle);coh_expected=math.cos(angle/2)*I-1j*math.sin(angle/2)*X
    return {"thermal_lindblad_error":float(np.linalg.norm(r["density"]-exact)),
        "kraus_error":float(np.linalg.norm(r_k-exact)),"choi_roundtrip_error":float(np.linalg.norm(r_back-exact)),
        "choi_min_eigenvalue":float(np.linalg.eigvalsh(j).min()),"pauli_transfer_error":float(np.linalg.norm(pt-expected)),
        "linear_drive_error":float(np.linalg.norm(drive["density"]-np.outer(v,v.conj()))),
        "coherent_error":float(np.linalg.norm(coh-coh_expected)),"trace_error":r["max_trace_error"],
        "min_eigenvalue":r["min_eigenvalue"],"refinement_error":r["refinement_error"],"drive_refinement_error":drive["refinement_error"],
        "evaluations":r["evaluations"]+drive["evaluations"],"duration":duration,"t1":t1,"t2":t2,"ground":ground}

def spectroscopy_benchmark(*,samples=4096,dt=.025,rate=.7,seeds=tuple(range(24))):
    """Stationary symmetric telegraph noise: exact lag correlations and
    discrete sampled Lorentzian PSD; empirical repeat spread, not calibration."""
    if type(samples)!=int or not 256<=samples<=131072 or not 2<=len(seeds)<=64 or len(set(seeds))!=len(seeds) or not 0<rate*dt<1:raise ValidationError("spectroscopy limits")
    lags=np.array([1,4,16,32]);cor=[];ps=[]
    for seed in seeds:
        x=telegraph_noise(samples,dt,rate,seed=seed)
        cor.append([float(np.mean(x[:-k]*x[k:])) for k in lags]);f,p=noise_spectrum(x,dt);ps.append(p)
    r=np.exp(-2*rate*dt);exact_corr=r**lags
    exact_ps=2*dt*(1-r*r)/(1+r*r-2*r*np.cos(2*np.pi*f*dt));exact_ps[0]/=2
    if samples%2==0:exact_ps[-1]/=2
    measured=np.mean(ps,axis=0);bins=np.array_split(np.arange(1,len(f)),16)
    bands=[{"f_min":float(f[b[0]]),"f_max":float(f[b[-1]]),"estimate":float(measured[b].mean()),"exact":float(exact_ps[b].mean()),"empirical_std":float(np.std(np.asarray(ps)[:,b].mean(axis=1),ddof=1))} for b in bins]
    toggles=np.r_[np.ones(8),-np.ones(8)];freqs=np.array([0.,.13,.7,1.3])
    response=filter_function(toggles,dt,freqs)
    def quadrature(f):
        a=sum(toggles[k]*quad(lambda t:np.cos(2*np.pi*f*t),k*dt,(k+1)*dt)[0] for k in range(len(toggles)))
        b=sum(toggles[k]*quad(lambda t:np.sin(2*np.pi*f*t),k*dt,(k+1)*dt)[0] for k in range(len(toggles)))
        return a*a+b*b
    return {"lag_reference":exact_corr.tolist(),"lag_estimate":np.mean(cor,axis=0).tolist(),"lag_empirical_std":np.std(cor,axis=0,ddof=1).tolist(),
        "spectral_bands":bands,"mean_psd_integral":float(measured.sum()*(f[1]-f[0])),"filter_quadrature_error":float(np.max(abs(response-[quadrature(f) for f in freqs]))),
        "echo_dc":float(response[0]),"samples_per_seed":samples,"seeds":list(seeds),"scope":"synthetic stationary sampled telegraph process; periodogram finite-record bias and repeat spread"}

def rabi_ramsey(durations,*,drive_rad_per_second,detuning_rad_per_second,pulse_seconds):
    """Physical units; square pi/2 pulses resonant, detuning during free wait only.
    Each returned probability independently evaluated by adaptive evolution."""
    ts=list(durations)
    if not 1<=len(ts)<=64 or any(not np.isfinite(t) or t<0 for t in ts) or not np.isfinite([drive_rad_per_second,detuning_rad_per_second,pulse_seconds]).all() or drive_rad_per_second<=0 or pulse_seconds<=0:raise ValidationError("pulse parameters")
    a=drive_rad_per_second;p=pulse_seconds;delta=detuning_rad_per_second
    rows=[]
    prep=verified_evolution([1,0],[0,p],[a*X/2]*2)
    for t in ts:
        rabi=verified_evolution([1,0],[0,t],[a*X/2]*2)["density"] if t else np.diag([1.,0.])
        free=verified_evolution(prep["density"],[0,t],[delta*Z/2]*2)["density"] if t else prep["density"]
        ramsey=verified_evolution(free,[0,p],[a*X/2]*2)["density"]
        r=float(rabi[1,1].real);s=float(ramsey[1,1].real)
        ref_r=math.sin(a*t/2)**2;ref_s=math.sin(a*p)**2*math.cos(delta*t/2)**2
        rows.append({"wait_seconds":t,"rabi_probability":r,"rabi_exact":ref_r,"ramsey_probability":s,"ramsey_exact":ref_s,"max_error":max(abs(r-ref_r),abs(s-ref_s))})
    return {"rows":rows,"pulse_seconds":p,"drive_rad_per_second":a,"detuning_rad_per_second":delta,"scope":"ideal resonant square pulses; specified free detuning; no device calibration"}
