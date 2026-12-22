"""Pauli propagation for supported bound Clifford circuits without state expansion."""
from itertools import product
import numpy as np
from ..errors import ValidationError,FeatureNotAvailableError,ResourceLimitExceeded
from .simulator import instruction_matrix
from .matrices import pauli_string_matrix

def propagate(c,label,*,max_ops=100000):
    if not isinstance(label,str) or len(label)!=c.n_qubits or set(label)-set("IXYZ") or not c.is_bound() or len(c)>max_ops:raise ValidationError("invalid Pauli propagation input")
    if any(not i.is_gate or i.condition for i in c):raise ValidationError("gate-only Clifford circuit required")
    p=list(reversed(label));coef=1.;cache={}
    for i in reversed(c.instructions):
        if len(i.qubits)>3:raise ResourceLimitExceeded("local Pauli propagation limit")
        u=instruction_matrix(i);local="".join(p[q] for q in i.qubits);key=(u.tobytes(),local)
        if key not in cache:
            a=u.conj().T@pauli_string_matrix(local)@u;d=len(u);hit=None
            for letters in product("IXYZ",repeat=len(i.qubits)):
                s="".join(letters);v=np.trace(pauli_string_matrix(s)@a)/d
                if abs(abs(v)-1)<1e-9 and abs(v.imag)<1e-9:
                    hit=(s,1. if v.real>0 else -1.);break
            if hit is None:raise FeatureNotAvailableError("observable leaves single-Pauli space; non-Clifford expansion not implemented")
            if len(cache)<4096:cache[key]=hit
        else:hit=cache[key]
        s,sign=hit;coef*=sign
        for q,x in zip(i.qubits,s):p[q]=x
    return {"label":"".join(reversed(p)),"coefficient":coef}

def expectation_zero(c,observable):
    total=0.
    for label,v in observable.terms.items():
        r=propagate(c,label)
        if set(r["label"])<={"I","Z"}:total+=v*r["coefficient"]
    return float(total)
