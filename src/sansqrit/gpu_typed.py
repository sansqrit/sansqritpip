"""Opt-in CuPy typed circuit backend. Requires a compatible CUDA device/runtime."""
from __future__ import annotations
import numpy as np
from .errors import ValidationError,FeatureNotAvailableError,ResourceLimitExceeded
from .quantum.simulator import instruction_matrix

def available():
    try:
        import cupy as cp
        return bool(cp.cuda.runtime.getDeviceCount()>0)
    except Exception:return False

def sample(circuit,shots,*,seed=None,max_bytes=512<<20,engine=None):
    if not circuit.is_bound() or circuit.has_mid_circuit_measurement() or any(i.condition or i.name=="reset" for i in circuit):raise ValidationError("GPU adapter accepts static bound circuits")
    if type(shots)!=int or not 1<=shots<=100000:raise ValidationError("invalid shot count")
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount()<1:raise RuntimeError("no CUDA device")
        free,_=cp.cuda.Device().mem_info
    except Exception as e:raise FeatureNotAvailableError("compatible CuPy/CUDA device unavailable") from e
    n=circuit.n_qubits
    if n>30 or 96*(1<<n)>min(max_bytes,free//2):raise ResourceLimitExceeded("GPU modeled memory budget")
    from .matrix_engine import DEFAULT_MATRIX_ENGINE
    eng=engine or DEFAULT_MATRIX_ENGINE
    from .planner_a31 import enter
    enter("gpu",n)
    v=cp.zeros(1<<n,dtype=cp.complex128);v[0]=1
    for i in circuit:
        if not i.is_gate:continue
        k=len(i.qubits)
        if k>5 or (1<<(2*k))>eng.max_block_entries:raise ResourceLimitExceeded("GPU local block limit")
        axes=[n-1-q for q in i.qubits]
        u=cp.asarray(eng.block(instruction_matrix(i))).reshape((2,)*(2*k))
        out=cp.tensordot(u,v.reshape((2,)*n),axes=(list(range(k,2*k)),axes))
        v=cp.moveaxis(out,list(range(k)),axes).reshape(-1)
    p=cp.abs(v)**2;norm=float(p.sum().get())
    if not np.isfinite(norm) or abs(norm-1)>1e-7:raise ValidationError("GPU state normalization failed")
    rng=cp.random.RandomState(seed);indices=cp.asnumpy(rng.choice(1<<n,size=shots,p=p/norm))
    counts={};measure=[i for i in circuit if i.name=="measure"]
    for idx in indices:
        idx=int(idx)
        if measure:
            bits=[0]*circuit.n_clbits
            for m in measure:
                for q,b in zip(m.qubits,m.clbits):bits[b]=(idx>>q)&1
            key="".join(map(str,reversed(bits)))
        else:key=format(idx,f"0{n}b")
        counts[key]=counts.get(key,0)+1
    return {"counts":counts,"norm":norm,"backend":"cupy-statevector","shots":shots}
