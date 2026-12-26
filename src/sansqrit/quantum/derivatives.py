"""Small-system derivative dispatcher, Hessians and pure-state metric."""
import numpy as np
from ..errors import ValidationError, ResourceLimitExceeded
from .gradients import parameter_shift_gradient,_values_map
from .advanced import adjoint_gradient
from .simulator import StatevectorSimulator

def _inputs(c,values):
    if c.n_qubits>12 or len(c.parameters)>64:raise ResourceLimitExceeded("derivative budget")
    if any(not i.is_gate or i.condition for i in c):raise ValidationError("gate-only circuit required")
    p=c.parameters;v=_values_map(c,values)
    if set(p)!=set(v) or not np.isfinite(list(v.values())).all():raise ValidationError("invalid bindings")
    return p,np.array([v[k] for k in p])

def gradient(c,observable,values,*,method="auto"):
    p,x=_inputs(c,values)
    if method not in {"auto","adjoint","parameter_shift"}:raise ValidationError("unknown gradient method")
    if method in {"auto","adjoint"}:
        try:return adjoint_gradient(c,observable,x)
        except ValidationError:
            if method=="adjoint":raise
    return parameter_shift_gradient(c,observable,x,method="parameter_shift" if method=="parameter_shift" else "auto")

def jacobian(c,observables,values):
    p,x=_inputs(c,values);rows=[gradient(c,o,x) for o in observables]
    return {"jacobian":np.array([r.gradient for r in rows]).reshape(len(rows),len(p)),"evaluations":sum(r.evaluations for r in rows),"methods":[r.method for r in rows]}

def hessian(c,observable,values,*,step=1e-4):
    p,x=_inputs(c,values)
    if not np.isfinite(step) or step<=0:raise ValidationError("positive step required")
    cols=[];evals=0
    for i in range(len(p)):
        e=np.zeros_like(x);e[i]=step
        a,b=gradient(c,observable,x+e),gradient(c,observable,x-e);evals+=a.evaluations+b.evaluations
        cols.append((a.gradient-b.gradient)/(2*step))
    h=np.array(cols).reshape(len(p),len(p)).T
    return {"hessian":(h+h.T)/2,"asymmetry":float(np.linalg.norm(h-h.T)),"evaluations":evals,"method":"central difference of gradients"}

def quantum_metric(c,values,*,step=1e-5):
    p,x=_inputs(c,values)
    if not np.isfinite(step) or step<=0:raise ValidationError("positive step required")
    sim=StatevectorSimulator(max_qubits=12)
    def f(y):return sim.statevector(c.bind(dict(zip(p,y)),strict=True))
    psi=f(x);der=[]
    for i in range(len(p)):
        e=np.zeros_like(x);e[i]=step;der.append((f(x+e)-f(x-e))/(2*step))
    D=np.asarray(der,complex).reshape(len(p),len(psi)).T
    overlap=psi.conj()@D;g=(D.conj().T@D-np.outer(overlap.conj(),overlap)).real
    return {"metric":(g+g.T)/2,"evaluations":1+2*len(p),"method":"finite-difference Fubini-Study metric"}

def natural_gradient(c,observable,values,*,regularization=1e-4):
    if not np.isfinite(regularization) or regularization<=0:raise ValidationError("regularization must be positive")
    g=gradient(c,observable,values);m=quantum_metric(c,values);matrix=m["metric"]
    return {"direction":np.linalg.solve(matrix+regularization*np.eye(len(g.gradient)),g.gradient),"metric":matrix,"evaluations":g.evaluations+m["evaluations"],"regularization":regularization}
