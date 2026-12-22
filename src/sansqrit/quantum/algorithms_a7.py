"""Bounded research algorithms with explicit mathematical references."""
from __future__ import annotations
import math
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from ..errors import ValidationError,ResourceLimitExceeded
from .circuit_ir import CircuitIR,qft_circuit
from .simulator import StatevectorSimulator
from .observables import PauliSum
from .textbook import state_preparation_unitary
from .matrices import pauli_string_matrix

def qsp_response(x,phases):
    """SU(2) signal convention W(x)=exp(i arccos(x) X), interleaved Z phases."""
    a=np.asarray(x,float);p=np.asarray(phases,float)
    if a.size>10000 or p.ndim!=1 or not 1<=len(p)<=128 or not np.isfinite(a).all() or not np.isfinite(p).all() or np.any(np.abs(a)>1):raise ValidationError("bounded QSP inputs")
    w=np.zeros(a.shape+(2,2),complex);w[...,0,0]=a;w[...,1,1]=a;w[...,0,1]=1j*np.sqrt(1-a*a);w[...,1,0]=w[...,0,1]
    def z(phi):return np.diag([np.exp(1j*phi),np.exp(-1j*phi)])
    u=np.broadcast_to(z(p[0]),w.shape).copy()
    for phi in p[1:]:u=u@w@z(phi)
    return {"unitaries":u,"response":u[...,0,0],"degree":len(p)-1,"convention":"W(x), Z phases; no phase synthesis or general QSVT"}

def lcu_block(unitaries,coefficients):
    """Explicit PREP† SELECT PREP construction for a small linear combination of unitaries."""
    u=np.asarray(unitaries,complex);c=np.asarray(coefficients,complex)
    if u.ndim!=3 or u.shape[0]!=len(c) or not 1<=len(c)<=16 or u.shape[1]!=u.shape[2] or not 1<=u.shape[1]<=16 or not np.isfinite(u).all() or not np.isfinite(c).all():raise ValidationError("bounded LCU inputs")
    n=len(c);d=u.shape[1];k=1<<(n-1).bit_length();alpha=float(np.abs(c).sum())
    if alpha<=0 or k*d>128 or d&(d-1):raise ResourceLimitExceeded("LCU block dimensions")
    if not np.allclose(u.conj().transpose(0,2,1)@u,np.eye(d),atol=1e-9):raise ValidationError("LCU components must be unitary")
    probs=np.zeros(k);probs[:n]=np.abs(c)/alpha
    prep=state_preparation_unitary(np.sqrt(probs)) if k>1 else np.eye(1)
    select=np.eye(k*d,dtype=complex)
    for j in range(n):
        if c[j]!=0:select[j*d:(j+1)*d,j*d:(j+1)*d]=c[j]/abs(c[j])*u[j]
    p=np.kron(prep,np.eye(d));out=p.conj().T@select@p
    expected=np.einsum("i,ijk->jk",c,u)/alpha
    if not np.allclose(out[:d,:d],expected,atol=1e-9):raise ValidationError("LCU projection mismatch")
    return {"unitary":out,"normalization":alpha,"block":out[:d,:d],"ancilla_qubits":int(math.log2(k))}

def krylov_ritz(matrix,state,*,steps=8,tolerance=1e-10):
    h=np.asarray(matrix,complex);v=np.asarray(state,complex)
    if h.ndim!=2 or h.shape[0]!=h.shape[1] or len(h)>512 or v.shape!=(len(h),) or not np.isfinite(h).all() or not np.isfinite(v).all() or not np.allclose(h,h.conj().T) or not 1<=steps<=64 or np.linalg.norm(v)==0 or not 0<tolerance<1:raise ValidationError("bounded Hermitian Krylov inputs")
    q=[];v=v/np.linalg.norm(v)
    for _ in range(min(steps,len(h))):
        for __ in range(2):
            for w in q:v=v-w*np.vdot(w,v)
        norm=np.linalg.norm(v)
        if norm<tolerance:break
        v=v/norm;q.append(v);v=h@v
    basis=np.column_stack(q);small=basis.conj().T@h@basis;e,a=np.linalg.eigh(small);ritz=basis@a
    return {"eigenvalues":e,"ritz_vectors":ritz,"residual_norms":np.linalg.norm(h@ritz-ritz*e,axis=0),"dimension":len(q),"method":"classical orthogonal Krylov/Ritz reference"}

def subspace_eigensystem(states,hamiltonian,*,tolerance=1e-9):
    v=np.asarray(states,complex);h=np.asarray(hamiltonian,complex)
    if v.ndim!=2 or h.shape!=(v.shape[0],v.shape[0]) or max(v.shape)>512 or not np.isfinite(v).all() or not np.isfinite(h).all() or not np.allclose(h,h.conj().T) or not 0<tolerance<1:raise ValidationError("invalid subspace")
    s=v.conj().T@v;vals,vec=np.linalg.eigh(s);good=vals>tolerance
    if not good.any():raise ValidationError("empty subspace")
    q=v@(vec[:,good]/np.sqrt(vals[good]));e,a=np.linalg.eigh(q.conj().T@h@q);w=q@a
    return {"eigenvalues":e,"states":w,"rank":int(sum(good)),"residual_norms":np.linalg.norm(h@w-w*e,axis=0),"method":"generalized overlap matrix subspace reference"}

def hhl_demo(matrix,rhs,*,phase_bits=3,scale=1.,rotation_scale=None):
    """Small circuit HHL, exact phase grid only. Explicit controlled powers and flag rotation.
    Returns normalized postselected solution, success probability and residual direction."""
    a=np.asarray(matrix,complex);b=np.asarray(rhs,complex)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or len(a) not in (2,4) or b.shape!=(len(a),) or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.allclose(a,a.conj().T) or np.linalg.norm(b)==0 or type(phase_bits)!=int or not 2<=phase_bits<=4 or not np.isfinite(scale) or scale<=0:raise ValidationError("bounded Hermitian positive HHL inputs")
    e=np.linalg.eigvalsh(a);K=1<<phase_bits;bins=e*scale*K
    if np.any(e<=0) or not np.allclose(bins,np.round(bins),atol=1e-9) or bins.min()<1-1e-9 or bins.max()>K-1+1e-9:raise ValidationError("eigenvalues must map exactly to nonzero phase bins; choose scale")
    C=float(rotation_scale if rotation_scale is not None else e.min()/2)
    if not 0<C<=e.min()+1e-12 or not np.isfinite(C):raise ValidationError("rotation scale outside eigenvalue bound")
    n=len(a).bit_length()-1;flag=phase_bits+n;target=list(range(phase_bits,flag));c=CircuitIR(flag+1)
    c.unitary(state_preparation_unitary(b/np.linalg.norm(b)),list(reversed(target)))
    pe=CircuitIR(flag+1)
    for j in range(phase_bits):
        pe.h(j);u=expm(2j*np.pi*scale*a*(1<<j));cu=np.eye(2*len(a),dtype=complex);cu[len(a):,len(a):]=u;pe.unitary(cu,[j,*reversed(target)])
    pe=pe.compose(qft_circuit(phase_bits,inverse=True),list(range(phase_bits)))
    c=c.compose(pe,list(range(flag+1)))
    # Multiplexed Ry based on phase register with flag as matrix least significant bit.
    m=np.eye(2*K,dtype=complex)
    for k in range(1,K):
        r=min(1.,C/(k/(scale*K)));g=np.sqrt(max(0.,1-r*r));m[2*k:2*k+2,2*k:2*k+2]=[[g,-r],[r,g]]
    c.unitary(m,list(reversed(range(phase_bits)))+[flag]);c=c.compose(pe.inverse(),list(range(flag+1)))
    v=StatevectorSimulator(max_qubits=7).statevector(c)
    select=np.array([v[(1<<flag)|(j<<phase_bits)] for j in range(len(a))]);prob=float(np.sum(abs(select)**2))
    if prob<1e-14:raise ValidationError("zero postselection probability")
    sol=select/np.sqrt(prob);exact=np.linalg.solve(a,b);exact/=np.linalg.norm(exact)
    phase_leakage=float(np.sum(abs(v[(1<<flag):])**2)-prob)
    return {"circuit":c,"solution":sol,"reference":exact,"fidelity":float(abs(np.vdot(exact,sol))**2),"success_probability":prob,"postselected_phase_leakage":max(0.,phase_leakage),"method":"bounded explicit HHL circuit with exact eigenphase grid; no scalable Hamiltonian simulation"}

def adapt_vqe(hamiltonian,pool,*,max_steps=8,maxiter=80,tolerance=1e-7):
    if not isinstance(hamiltonian,PauliSum) or not 1<=hamiltonian.n_qubits<=5 or not 1<=len(pool)<=64 or not 1<=max_steps<=24 or not 1<=maxiter<=200 or not 0<tolerance<1:raise ValidationError("ADAPT budget")
    n=hamiltonian.n_qubits;d=1<<n;h=hamiltonian.to_matrix(max_qubits=5)
    if any(not isinstance(p,str) or len(p)!=n or set(p)-set("IXYZ") for p in pool):raise ValidationError("invalid Pauli pool")
    operators=[pauli_string_matrix(p) for p in pool];state0=np.eye(d,dtype=complex)[:,0];chosen=[];theta=[];history=[]
    def state(x):
        v=state0.copy()
        for i,t in zip(chosen,x):v=np.cos(t/2)*v-1j*np.sin(t/2)*(operators[i]@v)
        return v
    for _ in range(max_steps):
        v=state(theta);grad=[float(np.vdot(v,1j/2*(g@h-h@g)@v).real) for g in operators];index=int(np.argmax(np.abs(grad)))
        norm=float(np.linalg.norm(grad))
        if norm<tolerance:break
        chosen.append(index);theta=np.r_[theta,0.]
        def cost(x):
            w=state(x);return float(np.vdot(w,h@w).real)
        opt=minimize(cost,theta,method="BFGS",options={"maxiter":maxiter,"gtol":tolerance});theta=opt.x
        history.append({"operator":pool[index],"gradient_norm":norm,"energy":float(opt.fun),"optimizer_success":bool(opt.success)})
    v=state(theta);energy=float(np.vdot(v,h@v).real);exact=float(np.linalg.eigvalsh(h)[0])
    return {"energy":energy,"reference":exact,"error":abs(energy-exact),"operators":[pool[i] for i in chosen],"parameters":list(theta),"history":history,"method":"statevector ADAPT with exact commutator gradient; not guaranteed convergence"}

def shor_order_demo(number,base,*,shots=512,seed=0):
    """Small modular-order circuit; no direct classical factoring fallback."""
    from fractions import Fraction
    from .textbook import phase_estimation
    if type(number)!=int or not 3<=number<=21 or type(base)!=int or not 1<base<number or math.gcd(base,number)!=1 or type(shots)!=int or not 32<=shots<=4096:raise ValidationError("small coprime order-finding demo requires 3<=N<=21")
    n=(number-1).bit_length();D=1<<n;u=np.zeros((D,D),complex)
    for j in range(D):u[(base*j)%number if j<number else j,j]=1
    initial=np.eye(D,dtype=complex)[:,1];m=2*n
    r=phase_estimation(u,initial,n_counting=m,shots=shots,seed=seed)
    for s,count in sorted(r.counts.items(),key=lambda kv:-kv[1]):
        k=int(s,2)
        if k==0:continue
        frac=Fraction(k,1<<m).limit_denominator(number)
        q=frac.denominator
        # A denominator can divide the order; bounded multiples checked, no trial factoring.
        for order in range(q,number+1,q):
            if pow(base,order,number)!=1 or order%2:continue
            x=pow(base,order//2,number)
            a,b=math.gcd(x-1,number),math.gcd(x+1,number)
            if 1<a<number and number%a==0:return {"factors":(a,number//a),"order_candidate":order,"counts":r.counts,"circuit":r.circuit,"method":"modular permutation QPE, continued fraction and gcd"}
            if 1<b<number and number%b==0:return {"factors":(b,number//b),"order_candidate":order,"counts":r.counts,"circuit":r.circuit,"method":"modular permutation QPE, continued fraction and gcd"}
    return {"factors":None,"counts":r.counts,"circuit":r.circuit,"method":"no nontrivial factor inferred; no classical factoring fallback"}
