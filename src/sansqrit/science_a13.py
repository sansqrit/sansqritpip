"""Bounded deterministic state preparation and schedule-independent shot budgeting."""
from __future__ import annotations
import math
import numpy as np
from .quantum.circuit_ir import CircuitIR
from .errors import ValidationError,ResourceLimitExceeded
def product_prepare(vectors):
    """Prepare unentangled arbitrary complex single-qubit states in O(n) gates."""
    from itertools import islice
    vecs=list(islice(iter(vectors),501))
    if not 1<=len(vecs)<=500:raise ResourceLimitExceeded("product state width limit")
    c=CircuitIR(len(vecs))
    for i,v in enumerate(vecs):
        a=np.asarray(v,dtype=complex)
        if a.shape!=(2,) or not np.isfinite(a).all() or not np.isclose(np.linalg.norm(a),1,atol=1e-10,rtol=0):raise ValidationError("normalized qubit pair required")
        theta=2*math.atan2(abs(a[1]),abs(a[0]));phase=float(np.angle(a[0])) if abs(a[0])>0 else float(np.angle(a[1]))
        rel=float(np.angle(a[1]))-phase if abs(a[1])>0 else 0.
        c.ry(theta,i);c.p(rel,i);c.global_phase+=phase
    return c

def householder_prepare(vector,*,max_qubits=6):
    """Deterministic dense reference state prep, one explicit custom unitary.
    O(4^n) storage, not scalable state synthesis or hardware decomposition.
    """
    v=np.asarray(vector,dtype=complex)
    if v.ndim!=1 or len(v)<2 or len(v)&(len(v)-1) or not np.isfinite(v).all():raise ValidationError("finite power-of-two vector")
    n=len(v).bit_length()-1
    if n>max_qubits or n>8:raise ResourceLimitExceeded("dense preparation budget")
    if not np.isclose(np.linalg.norm(v),1,atol=1e-10,rtol=0):raise ValidationError("normalized state required")
    phase=np.exp(1j*np.angle(v[0])) if v[0]!=0 else 1.
    u=v/phase;e=np.zeros_like(v);e[0]=1;w=e-u
    norm=np.linalg.norm(w)
    H=np.eye(len(v),dtype=complex) if norm<1e-14 else np.eye(len(v),dtype=complex)-2*np.outer(w/norm,(w/norm).conj())
    c=CircuitIR(n);c.unitary(phase*H,list(reversed(range(n))),label="householder_prepare")
    return c

def shot_allocation(weights,variances,total,*,minimum=1):
    """Integer Neyman allocation for independent sample-mean components.
    Variances are caller-supplied pilot estimates, no adaptive hardware claim.
    """
    w=np.asarray(weights,float);v=np.asarray(variances,float)
    if w.ndim!=1 or w.shape!=v.shape or not 1<=len(w)<=100000 or not np.isfinite(w).all() or not np.isfinite(v).all() or (v<0).any() or type(total)!=int or type(minimum)!=int or minimum<1 or total<minimum*len(w) or total>10**9:raise ValidationError("invalid shot budget")
    mass=np.abs(w)*np.sqrt(v)
    if mass.sum()==0:mass=np.ones_like(mass)
    rem=total-minimum*len(w);shares=mass/mass.sum()*rem;floor=np.floor(shares).astype(np.int64)
    shots=floor+minimum
    for i in np.argsort(-(shares-floor),kind="stable")[:total-int(shots.sum())]:shots[i]+=1
    return {"shots":shots.tolist(),"total":int(shots.sum()),"estimated_variance":float(np.sum(w*w*v/shots)),"scope":"independent means, fixed pilot variances"}
