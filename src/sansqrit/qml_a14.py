"""Analytic tangent propagation and quantum geometry for bounded pure PQCs."""
from dataclasses import replace
import numpy as np
from .compiler import _copy_validated
from .quantum.gradients import _values_map
from .quantum.simulator import apply_matrix,instruction_matrix
from .quantum.parameters import ParameterExpression
from .errors import ValidationError,ResourceLimitExceeded

def state_jacobian(c,values,*,max_work=20_000_000):
    """Exact rotation derivatives (floating point), including repeated nonlinear expressions."""
    c=_copy_validated(c);p=c.parameters;v=_values_map(c,values)
    if set(v)!=set(p) or not np.isfinite(list(v.values())).all():raise ValidationError("invalid bindings")
    n=c.n_qubits
    if n>14 or len(p)>128 or len(c)*(1<<n)*(len(p)+2)>max_work:raise ResourceLimitExceeded("tangent budget")
    if any(not i.is_gate or i.condition or len(i.qubits)>6 for i in c):raise ValidationError("bounded static PQC required")
    bound=c.bind(v,strict=True);state=np.zeros(1<<n,complex);state[0]=1
    jac=np.zeros((len(p),len(state)),complex)
    for i,b in zip(c,bound):
        u=instruction_matrix(b);old=state;state=apply_matrix(old,n,u,b.qubits)
        for j in range(len(p)):jac[j]=apply_matrix(jac[j],n,u,b.qubits)
        if not i.parameters:continue
        if len(i.params)!=1:raise ValidationError("unsupported symbolic gate in analytic tangent")
        # Rotation eigenfrequency 1/2; phase eigenfrequency 1.
        if i.name in {"Rx","Ry","Rz","RXX","RYY","RZZ","RZX"}:shift=np.pi;scale=.25
        elif i.name in {"Phase","U1","CP"}:shift=np.pi/2;scale=.5
        else:raise ValidationError("unsupported symbolic gate in analytic tangent")
        a=b.params[0]
        du=scale*(instruction_matrix(replace(b,params=(a+shift,)))-instruction_matrix(replace(b,params=(a-shift,))))
        tangent=apply_matrix(old,n,du,b.qubits);expr=i.params[0]
        chain=np.array([expr.diff(x).evaluate(v) for x in p]) if isinstance(expr,ParameterExpression) else np.zeros(len(p))
        jac+=chain[:,None]*tangent
    phase=np.exp(1j*c.global_phase);state*=phase;jac*=phase
    if not np.isfinite(jac).all():raise ValidationError("nonfinite derivative")
    return {"state":state,"jacobian":jac.T,"parameters":p,"method":"analytic forward tangent","shots":0}

def geometry(c,values):
    r=state_jacobian(c,values);s=r["state"];d=r["jacobian"];overlap=s.conj()@d
    q=d.conj().T@d-np.outer(overlap.conj(),overlap)
    return {**r,"tensor":q,"metric":q.real,"fisher":4*q.real}

def expectation_gradient(c,values,observable):
    r=state_jacobian(c,values);s=r["state"];o=np.asarray(observable,complex)
    if o.shape!=(len(s),len(s)) or o.size>1<<20 or not np.isfinite(o).all() or not np.allclose(o,o.conj().T):raise ValidationError("bounded Hermitian observable required")
    os=o@s
    return {"expectation":float(np.vdot(s,os).real),"gradient":2*(r["jacobian"].conj().T@os).real,"shots":0}

def natural_direction(c,values,observable,*,regularization=1e-4):
    if not np.isfinite(regularization) or regularization<=0:raise ValidationError("positive regularization required")
    g=geometry(c,values);e=expectation_gradient(c,values,observable)
    return {"direction":np.linalg.solve(g["metric"]+regularization*np.eye(len(e["gradient"])),e["gradient"]),"metric":g["metric"],**e}

def tangent_kernel(circuits,values,observable):
    """Exact neural tangent kernel for scalar expectation models with shared parameters."""
    circuits=list(circuits)
    if not circuits or len(circuits)>64:raise ResourceLimitExceeded("kernel sample limit")
    if any(c.parameters!=circuits[0].parameters for c in circuits):raise ValidationError("parameter order mismatch")
    jac=np.array([expectation_gradient(c,values,observable)["gradient"] for c in circuits])
    return {"kernel":jac@jac.T,"jacobian":jac,"shots":0,"samples":len(circuits)}
